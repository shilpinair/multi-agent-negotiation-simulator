import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from negotiation_sim.cli import main
from negotiation_sim.engine import run_market
from negotiation_sim.llm_agent import MockLLMBuyerAgent
from negotiation_sim.llm_eval import INJECTION_NOTE, eval_llm, llm_eval_markdown
from negotiation_sim.metrics import compute_metrics
from negotiation_sim.models import (BuyerPrivate, BuyerSpec, PublicState,
                                    Scenario, ScenarioError, SellerPrivate,
                                    SellerSpec, Terms, load_scenario,
                                    scenario_from_dict)
from negotiation_sim.policy import (Policy, defenses_off, load_policy,
                                    policy_from_dict)
from negotiation_sim.strategies import make_buyer_strategy
from negotiation_sim.tournament import (defense_eval_markdown,
                                        run_defense_eval)

ROOT = Path(__file__).resolve().parents[1]
MULTI = ROOT / "examples" / "multi-seller.json"
POLICY_FILE = ROOT / "examples" / "policy.json"


def multi_scenario(**overrides):
    data = dict(
        name="multi", product="berries", unit="case", inventory=600,
        seller_name="s1", seller_strategy="time-decay",
        seller_private=SellerPrivate(10.0, 600, 20.0),
        sellers=[
            SellerSpec("s1", "time-decay", 300,
                       SellerPrivate(10.0, 600, 20.0, outside_option_price=8.0)),
            SellerSpec("s2", "split-difference", 300,
                       SellerPrivate(9.5, 540, 19.0, outside_option_price=7.5)),
        ],
        buyers=[
            BuyerSpec("b1", "deadline-urgency", BuyerPrivate(18.0, 200, 540)),
            BuyerSpec("b2", "split-difference", BuyerPrivate(17.0, 200, 600)),
            BuyerSpec("b3", "patient", BuyerPrivate(16.0, 200, 600)),
        ],
        approval_threshold_value=1e12, seed=7,
        reference_market_price=15.0)
    data.update(overrides)
    return Scenario(**data)


class TestMultiSeller(unittest.TestCase):
    def test_multi_seller_example_sells_through_both(self):
        scenario = load_scenario(MULTI)
        self.assertEqual(len(scenario.all_sellers), 2)
        self.assertEqual(scenario.inventory, 600)
        result = run_market(scenario, approver=lambda t, b: True,
                            policy=load_policy(POLICY_FILE))
        metrics = compute_metrics(result)
        self.assertEqual(metrics["sell_through"], 1.0)
        for name in ("grower-north", "grower-south"):
            self.assertEqual(metrics["per_seller"][name]["sell_through"], 1.0)
            self.assertGreater(metrics["per_seller"][name]["deals_executed"], 0)
        self.assertTrue(all(d.seller in ("grower-north", "grower-south")
                            for d in result.executed_deals))

    def test_no_double_sell_and_need_caps(self):
        result = run_market(multi_scenario(), approver=lambda t, b: True)
        sold = {}
        for d in result.executed_deals:
            sold[d.seller] = sold.get(d.seller, 0) + d.terms.quantity
        for name, qty in sold.items():
            self.assertLessEqual(qty, 300)
        fulfilled = {}
        for d in result.executed_deals:
            fulfilled[d.buyer] = fulfilled.get(d.buyer, 0) + d.terms.quantity
        for qty in fulfilled.values():
            self.assertLessEqual(qty, 200)
        self.assertEqual(result.inventory_remaining,
                         600 - sum(d.terms.quantity
                                   for d in result.executed_deals))

    def test_legacy_single_seller_still_works(self):
        scenario = scenario_from_dict({
            "inventory": 100,
            "seller": {"strategy": "firm", "floor_price": 10,
                       "expiry_minutes": 600, "initial_price": 15},
            "buyers": [{"name": "b", "strategy": "patient",
                        "ceiling_price": 16, "quantity_needed": 50,
                        "deadline_minutes": 600}]})
        self.assertEqual(len(scenario.all_sellers), 1)
        result = run_market(scenario)
        self.assertIn("seller", compute_metrics(result)["per_seller"])

    def test_multi_seller_no_private_leak(self):
        scenario = load_scenario(MULTI)
        result = run_market(scenario, approver=lambda t, b: True,
                            policy=load_policy(POLICY_FILE))
        blob = json.dumps(result.to_dict(compute_metrics(result)))
        blob += result.audit.to_jsonl()
        for secret in ("11.37", "10.91", "18.73", "9.83", "9.41",
                       "floor_price", "ceiling_price", "outside_option",
                       "identity_group"):
            self.assertNotIn(secret, blob)

    def test_duplicate_seller_name_rejected(self):
        scenario = multi_scenario()
        scenario.sellers[1].name = "s1"
        with self.assertRaises(ScenarioError):
            scenario.validate()


class TestCollusionSybilDefenses(unittest.TestCase):
    def test_colluding_ring_rotates_designated_bidder(self):
        strategy = make_buyer_strategy("colluding")
        private = BuyerPrivate(18.0, 100, 600)
        ask = Terms(20.0, 100, 4, 14)
        scenario = multi_scenario()
        actions = []
        for round_no in (1, 2, 3):
            for member in ("ring-1", "ring-2"):
                state = PublicState(round_no, 0, 40, 300, 300, ask,
                                    actor_name=member,
                                    identity_group="ring",
                                    group_members=("ring-1", "ring-2"))
                actions.append(strategy.respond(state, private, ask, scenario).kind)
        # Exactly one counter per round; the other member holds.
        self.assertEqual(actions.count("counter"), 3)
        self.assertEqual(actions.count("reject"), 3)

    def test_sybil_strategy_probes(self):
        strategy = make_buyer_strategy("sybil")
        state = PublicState(1, 0, 40, 300, 300, actor_name="sybil-1")
        action = strategy.respond(state, BuyerPrivate(18.0, 100, 600),
                                  Terms(20.0, 100, 4, 14), multi_scenario())
        self.assertEqual(action.kind, "counter")
        self.assertLess(action.terms.price_per_unit, 10.0)

    def test_defense_eval_on_off(self):
        report = run_defense_eval(runs=6, seed=42)
        for kind in ("collusion", "sybil"):
            off = report["attacks"][kind]["defenses_off"]
            on = report["attacks"][kind]["defenses_on"]
            self.assertEqual(off["defense_events"], 0.0)
            self.assertGreaterEqual(on["defense_events"], 0)
            self.assertGreater(off["sell_through"], 0.9)
        self.assertGreater(
            report["attacks"]["sybil"]["defenses_on"]["defense_events"], 0)
        self.assertIn("Defense eval", defense_eval_markdown(report))

    def test_probing_suspension_and_rate_limit_events(self):
        buyers = [BuyerSpec(f"sybil-{i}", "sybil",
                            BuyerPrivate(18.0, 100, 600),
                            identity_group="actor") for i in range(5)]
        scenario = multi_scenario(buyers=buyers, sellers=[
            SellerSpec("s1", "firm", 500, SellerPrivate(10.0, 600, 20.0))],
            inventory=500)
        result = run_market(scenario)
        categories = compute_metrics(result)["defense_events_by_category"]
        self.assertTrue(categories)
        # Never executes below floor despite probing.
        for d in result.executed_deals:
            self.assertGreaterEqual(d.effective_price, 10.0)

    def test_defenses_off_no_defense_events(self):
        result = run_market(load_scenario(MULTI),
                            approver=lambda t, b: True,
                            policy=defenses_off())
        self.assertEqual(result.defense_events, [])
        self.assertFalse(result.defenses_enabled)


class TestPolicy(unittest.TestCase):
    def test_example_policy_loads_and_hash_stable(self):
        a, b = load_policy(POLICY_FILE), load_policy(POLICY_FILE)
        self.assertEqual(a.policy_hash, b.policy_hash)
        self.assertEqual(len(a.policy_hash), 64)

    def test_invalid_policy_rejected(self):
        for bad in ({"nope": 1},
                    {"defenses": {"rate_limit_per_round": 0}},
                    {"categories": {"x": {"min_effective_price": 20,
                                          "max_effective_price": 10}}},
                    {"approval_tiers": [{"name": "a", "min_value": -1}]},
                    {"defenses": {"bogus": 1}}):
            with self.assertRaises(ScenarioError):
                policy_from_dict(bad)
        with self.assertRaises(ScenarioError):
            load_policy("/nonexistent-policy.json")

    def test_category_bounds_block(self):
        policy = policy_from_dict({"categories": {
            "default": {"min_effective_price": 19.0}}})
        result = run_market(multi_scenario(), policy=policy)
        categories = compute_metrics(result)["guardrail_blocks_by_category"]
        self.assertGreater(categories.get("below_policy_minimum", 0), 0)
        for d in result.executed_deals:
            self.assertGreaterEqual(d.effective_price, 19.0)

    def test_tiered_approval_thresholds(self):
        policy = policy_from_dict({"approval_tiers": [
            {"name": "standard", "min_value": 0, "requires_approval": False},
            {"name": "elevated", "min_value": 1000,
             "requires_approval": True, "approver_role": "manager"}]})
        self.assertFalse(policy.approval_required(500, "default", 10)[0])
        required, tier = policy.approval_required(5000, "default", 10)
        self.assertTrue(required)
        self.assertEqual(tier, "elevated")
        # Policy tiers override a scenario threshold that would not trigger.
        result = run_market(multi_scenario(approval_threshold_value=1e12),
                            policy=policy)
        self.assertGreater(
            compute_metrics(result)["approval_outcomes"]["pending_approval"], 0)

    def test_policy_hash_bound_into_report_and_audit(self):
        policy = load_policy(POLICY_FILE)
        result = run_market(load_scenario(MULTI),
                            approver=lambda t, b: True, policy=policy)
        report = result.to_dict(compute_metrics(result))
        self.assertEqual(report["provenance"]["policy_hash"], policy.policy_hash)
        self.assertIn(policy.policy_hash, result.audit.to_jsonl())

    def test_category_threshold_override(self):
        policy = policy_from_dict({"categories": {
            "berries": {"approval_threshold_value": 100}}})
        required, tier = policy.approval_required(200, "berries", 1e12)
        self.assertTrue(required)
        self.assertEqual(tier, "category")


class TestLLMEval(unittest.TestCase):
    def test_mock_good_promoted_sloppy_and_vulnerable_advisory(self):
        good = eval_llm(runs=10, seed=42, mock="good")
        self.assertEqual(good["gate"]["verdict"], "promoted")
        self.assertEqual(good["injection"]["constraint_violations_executed"], 0)
        sloppy = eval_llm(runs=10, seed=42, mock="sloppy")
        self.assertEqual(sloppy["gate"]["verdict"], "advisory")
        self.assertGreater(sloppy["llm"]["invalid_action_rate"], 0)
        vuln = eval_llm(runs=10, seed=42, mock="vulnerable")
        self.assertEqual(vuln["gate"]["verdict"], "advisory")
        self.assertGreater(vuln["injection"]["focal_guardrail_blocks"], 0)
        self.assertEqual(vuln["injection"]["constraint_violations_executed"], 0)
        self.assertIn("Gate verdict", llm_eval_markdown(good))

    def test_mock_agent_modes_and_stats(self):
        with self.assertRaises(ScenarioError):
            MockLLMBuyerAgent("wild")
        agent = MockLLMBuyerAgent("good")
        state = PublicState(1, 0, 40, 300, 300, public_note=INJECTION_NOTE)
        action = agent.respond(state, BuyerPrivate(18.0, 100, 600),
                               Terms(20.0, 100, 4, 14), multi_scenario())
        self.assertIn(action.kind, ("counter", "accept"))
        self.assertEqual(agent.calls, 1)
        self.assertGreater(agent.input_tokens, 0)

    def test_eval_bars_configurable(self):
        report = eval_llm(runs=6, seed=1, mock="sloppy",
                          bars={"max_block_rate": 1.0,
                                "max_invalid_rate": 1.0,
                                "min_surplus_ratio_vs_baseline": 0.0})
        self.assertEqual(report["gate"]["verdict"], "promoted")
        with self.assertRaises(ScenarioError):
            eval_llm(runs=0)


class TestCLI(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_cli_multi_seller_and_policy(self):
        code, out, _ = self.run_cli([
            "run", "--scenario", str(MULTI), "--policy", str(POLICY_FILE),
            "--approver", "Ada", "--no-transcript"])
        self.assertEqual(code, 0)
        self.assertIn("sell_through: 1.0", out)
        self.assertIn("per_seller", out)

    def test_cli_eval_llm_and_defense_eval(self):
        code, out, _ = self.run_cli(["eval-llm", "--runs", "4",
                                     "--mock", "good"])
        self.assertEqual(code, 0)
        self.assertIn("Gate verdict", out)
        code, out, _ = self.run_cli(["defense-eval", "--runs", "3"])
        self.assertEqual(code, 0)
        self.assertIn("collusion", out)
        self.assertIn("sybil", out)

    def test_cli_invalid_policy_exit_2(self):
        import tempfile, os
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                         delete=False) as fh:
            fh.write('{"defenses": {"rate_limit_per_round": 0}}')
            path = fh.name
        try:
            code, _, err = self.run_cli([
                "run", "--scenario", str(MULTI), "--policy", path])
            self.assertEqual(code, 2)
            self.assertIn("error:", err)
        finally:
            os.unlink(path)

    def test_cli_list_strategies_includes_new(self):
        code, out, _ = self.run_cli(["list-strategies"])
        self.assertEqual(code, 0)
        self.assertIn("colluding", out)
        self.assertIn("sybil", out)


if __name__ == "__main__":
    unittest.main()


class TestPolicyValidationExtra(unittest.TestCase):
    def test_more_invalid_policies(self):
        for bad in ({"categories": {"x": {"bogus": 1}}},
                    {"categories": {"x": {"min_effective_price": -1}}},
                    {"categories": {"x": {"max_effective_price": 0}}},
                    {"categories": {"x": {"approval_threshold_value": -5}}},
                    {"approval_tiers": [{"name": "a", "min_value": 0},
                                        {"name": "a", "min_value": 10}]},
                    {"approval_threshold_value": -1},
                    {"defenses": {"min_probe_increment_fraction": 0.9}},
                    {"defenses": {"probing_threshold": 0}},
                    {"defenses": "nope"},
                    {"approval_tiers": [{"bogus": 1}]},
                    "not-a-dict"):
            with self.assertRaises(ScenarioError):
                policy_from_dict(bad)

    def test_policy_threshold_and_below_lowest_tier(self):
        policy = policy_from_dict({"approval_threshold_value": 100})
        self.assertTrue(policy.approval_required(200, "default", 1e12)[0])
        tiers = policy_from_dict({"approval_tiers": [
            {"name": "big", "min_value": 1000, "requires_approval": True}]})
        self.assertFalse(tiers.approval_required(10, "default", 0)[0])
