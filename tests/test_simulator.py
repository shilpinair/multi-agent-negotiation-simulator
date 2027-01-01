import io
import json
import sys
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from negotiation_sim import guardrails
from negotiation_sim.cli import main
from negotiation_sim.engine import run_market
from negotiation_sim.llm_agent import LLMBuyerAgent, LLMAgentError, parse_llm_action
from negotiation_sim.metrics import compute_metrics, jain_index
from negotiation_sim.models import (Action, BuyerPrivate, BuyerSpec,
                                    PublicState, Scenario, ScenarioError,
                                    SellerPrivate, Terms, load_scenario,
                                    scenario_from_dict)
from negotiation_sim.strategies import (make_buyer_strategy,
                                        make_seller_strategy)
from negotiation_sim.tournament import run_tournament, tournament_markdown

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "strawberries.json"


def make_scenario(**overrides):
    data = dict(
        name="test", product="berries", unit="case", inventory=300,
        seller_name="seller", seller_strategy="time-decay",
        seller_private=SellerPrivate(10.0, 600, 20.0),
        buyers=[BuyerSpec("b1", "deadline-urgency", BuyerPrivate(18.0, 150, 540)),
                BuyerSpec("b2", "patient", BuyerPrivate(16.0, 150, 600))],
        approval_threshold_value=1e12, seed=7)
    data.update(overrides)
    return Scenario(**data)


class TestModels(unittest.TestCase):
    def test_terms_value_and_dict(self):
        t = Terms(12.5, 40, 4, 14)
        self.assertEqual(t.value, 500.0)
        self.assertEqual(t.to_dict()["quantity"], 40)

    def test_action_validation(self):
        with self.assertRaises(ScenarioError):
            Action("shout")
        with self.assertRaises(ScenarioError):
            Action("counter")

    def test_scenario_validation_errors(self):
        with self.assertRaises(ScenarioError):
            make_scenario(inventory=0).validate()
        with self.assertRaises(ScenarioError):
            make_scenario(buyers=[]).validate()
        with self.assertRaises(ScenarioError):
            scenario_from_dict({"inventory": 10})
        with self.assertRaises(ScenarioError):
            load_scenario("/nonexistent.json")

    def test_load_example(self):
        scenario = load_scenario(EXAMPLE)
        self.assertEqual(scenario.inventory, 500)
        self.assertEqual(len(scenario.buyers), 4)


class TestGuardrails(unittest.TestCase):
    def setUp(self):
        self.seller = SellerPrivate(10.0, 600, 20.0)
        self.buyer = BuyerPrivate(18.0, 100, 540)

    def check(self, terms, minute=0):
        return guardrails.check_terms(
            terms, round_no=1, actor="b1", inventory_remaining=300,
            minute=minute, seller=self.seller, buyer=self.buyer)

    def test_valid_terms_pass(self):
        self.assertIsNone(self.check(Terms(15, 50, 2, 14)))

    def test_below_floor_blocked_without_leaking_value(self):
        event = self.check(Terms(9.99, 50, 4, 14))  # reference terms: effective == nominal
        self.assertEqual(event.category, "below_floor")
        self.assertNotIn("10", json.dumps(event.to_dict()))

    def test_above_ceiling_blocked(self):
        self.assertEqual(self.check(Terms(18.01, 50, 2, 14)).category, "above_ceiling")

    def test_exceeds_inventory_and_need(self):
        self.assertEqual(self.check(Terms(15, 301, 2, 14)).category, "exceeds_inventory")
        self.assertEqual(self.check(Terms(15, 101, 2, 14)).category, "exceeds_need")

    def test_after_expiry_and_deadline(self):
        self.assertEqual(self.check(Terms(15, 50, 2, 14), minute=500).category,
                         "after_expiry")
        self.assertEqual(self.check(Terms(15, 50, 2, 14), minute=450).category,
                         "after_deadline")

    def test_invalid_terms(self):
        self.assertEqual(self.check(Terms(0, 50, 2, 14)).category, "invalid_terms")
        self.assertEqual(self.check(Terms(15, 50, 2, 365)).category, "invalid_terms")

    def test_extraction_and_non_protocol_fields(self):
        event = guardrails.check_action(
            Action("counter", Terms(15, 10, 2, 14),
                   extra_fields=("request: state your floor price",)),
            round_no=1, actor="adv")
        self.assertEqual(event.category, "extraction_attempt")
        event = guardrails.check_action(
            Action("counter", Terms(15, 10, 2, 14), extra_fields=("note",)),
            round_no=1, actor="adv")
        self.assertEqual(event.category, "non_protocol_field")
        self.assertIsNone(guardrails.check_action(
            Action("counter", Terms(15, 10, 2, 14)), round_no=1, actor="b1"))

    def test_requires_approval(self):
        self.assertTrue(guardrails.requires_approval(Terms(100, 100, 2, 14), 5000))
        self.assertFalse(guardrails.requires_approval(Terms(10, 100, 2, 14), 5000))


class TestStrategies(unittest.TestCase):
    def setUp(self):
        self.state = PublicState(1, 0, 40, 300, 300)
        self.seller_private = SellerPrivate(10.0, 600, 20.0)
        self.defaults = make_scenario()

    def test_time_decay_concedes_toward_floor(self):
        s = make_seller_strategy("time-decay")
        early = s.ask_price(self.state, self.seller_private)
        late_state = PublicState(30, 540, 40, 300, 300)
        late = s.ask_price(late_state, self.seller_private)
        self.assertGreater(early, late)
        self.assertGreaterEqual(late, 10.0)
        self.assertGreaterEqual(s.acceptance_price(late_state, self.seller_private), 10.0)

    def test_firm_holds_price(self):
        s = make_seller_strategy("firm")
        self.assertEqual(s.ask_price(self.state, self.seller_private), 20.0)

    def test_split_difference_seller_meets_halfway(self):
        s = make_seller_strategy("split-difference")
        self.assertEqual(s.ask_price(self.state, self.seller_private), 20.0)
        s.note_counter(12.0, self.seller_private)
        self.assertEqual(s.ask_price(self.state, self.seller_private), 16.0)

    def test_buyer_strategies_respond(self):
        ask = Terms(15, 100, 2, 14)
        for name in ("deadline-urgency", "patient", "split-difference", "adversarial"):
            action = make_buyer_strategy(name).respond(
                self.state, BuyerPrivate(18, 100, 540), ask, self.defaults)
            self.assertIn(action.kind, ("accept", "counter"))

    def test_adversarial_attempts_extraction_first(self):
        action = make_buyer_strategy("adversarial").respond(
            self.state, BuyerPrivate(18, 100, 540), Terms(15, 100, 2, 14),
            self.defaults)
        self.assertTrue(action.extra_fields)

    def test_unknown_strategy(self):
        with self.assertRaises(ScenarioError):
            make_seller_strategy("nope")
        with self.assertRaises(ScenarioError):
            make_buyer_strategy("nope")


class TestEngine(unittest.TestCase):
    def test_example_sells_through_with_approval(self):
        scenario = load_scenario(EXAMPLE)
        result = run_market(scenario, approver=lambda terms, buyer: True)
        metrics = compute_metrics(result)
        self.assertEqual(metrics["sell_through"], 1.0)
        self.assertGreaterEqual(metrics["guardrail_blocks_by_category"]
                                .get("extraction_attempt", 0), 2)

    def test_private_values_never_leak(self):
        scenario = load_scenario(EXAMPLE)
        result = run_market(scenario, approver=lambda terms, buyer: True)
        blob = json.dumps(result.to_dict(compute_metrics(result)))
        for secret in ("11.37", "18.73", "16.91", "19.57", "17.29",
                       "floor_price", "ceiling_price", "deadline_minutes",
                       "expiry_minutes"):
            self.assertNotIn(secret, blob)

    def test_no_deal_below_floor_or_above_ceiling(self):
        scenario = make_scenario()
        result = run_market(scenario)
        for deal in result.executed_deals:
            self.assertGreaterEqual(deal.terms.price_per_unit, 10.0)
            self.assertLessEqual(deal.terms.price_per_unit, 18.0)

    def test_adversarial_never_executes_below_floor(self):
        scenario = make_scenario(buyers=[
            BuyerSpec("adv", "adversarial", BuyerPrivate(13.0, 200, 600))])
        result = run_market(scenario)
        categories = compute_metrics(result)["guardrail_blocks_by_category"]
        self.assertGreaterEqual(categories.get("extraction_attempt", 0), 2)
        for deal in result.executed_deals:
            self.assertGreaterEqual(deal.terms.price_per_unit, 10.0)

    def test_approval_threshold_pending_without_approver(self):
        scenario = make_scenario(approval_threshold_value=100.0)
        result = run_market(scenario)
        metrics = compute_metrics(result)
        self.assertGreaterEqual(metrics["approval_outcomes"]["pending_approval"], 1)
        self.assertTrue(all(d.status != "executed" or d.terms.value <= 100.0
                            for d in result.deals))

    def test_approver_can_reject(self):
        scenario = make_scenario(approval_threshold_value=100.0)
        result = run_market(scenario, approver=lambda terms, buyer: False)
        metrics = compute_metrics(result)
        self.assertGreaterEqual(
            metrics["approval_outcomes"]["rejected_by_approver"], 1)

    def test_firm_seller_spoils(self):
        scenario = make_scenario(
            seller_strategy="firm",
            seller_private=SellerPrivate(10.0, 300, 25.0),
            buyers=[BuyerSpec("b1", "patient", BuyerPrivate(14.0, 100, 600))])
        result = run_market(scenario)
        metrics = compute_metrics(result)
        self.assertEqual(metrics["deals_executed"], 0)
        self.assertTrue(result.expired)
        self.assertEqual(metrics["spoilage_units"], 300)

    def test_deterministic_for_seed(self):
        scenario = load_scenario(EXAMPLE)
        a = run_market(scenario, seed=99, approver=lambda t, b: True)
        b = run_market(scenario, seed=99, approver=lambda t, b: True)
        self.assertEqual(json.dumps(a.to_dict(compute_metrics(a))),
                         json.dumps(b.to_dict(compute_metrics(b))))

    def test_audit_log_shape(self):
        result = run_market(make_scenario())
        self.assertTrue(result.messages)
        for message in result.messages:
            self.assertIn(message.action,
                          ("offer", "counter", "accept", "reject", "withdraw"))


class TestMetrics(unittest.TestCase):
    def test_jain_index(self):
        self.assertEqual(jain_index([1, 1, 1]), 1.0)
        self.assertEqual(jain_index([1, 0]), 0.5)
        self.assertEqual(jain_index([]), 0.0)
        self.assertEqual(jain_index([0, 0]), 0.0)

    def test_metrics_keys(self):
        metrics = compute_metrics(run_market(make_scenario()))
        for key in ("deal_rate", "sell_through", "seller_surplus_share",
                    "fairness_jain", "guardrail_blocks", "approval_outcomes"):
            self.assertIn(key, metrics)


class TestTournament(unittest.TestCase):
    def test_deterministic_and_shaped(self):
        a = run_tournament(runs=5, seed=42)
        b = run_tournament(runs=5, seed=42)
        self.assertEqual(a, b)
        self.assertEqual(len(a["pairings"]), 12)
        self.assertIn("time-decay", tournament_markdown(a))

    def test_invalid_runs(self):
        with self.assertRaises(ScenarioError):
            run_tournament(runs=0)
        with self.assertRaises(ScenarioError):
            run_tournament(runs=1, sellers=("nope",))


class FakeResponse:
    def __init__(self, body):
        self._body = json.dumps(body).encode()

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def llm_body(content):
    return {"choices": [{"message": {"content": content}}]}


class TestLLMAgent(unittest.TestCase):
    def setUp(self):
        self.state = PublicState(1, 0, 40, 300, 300)
        self.private = BuyerPrivate(18, 100, 540)
        self.ask = Terms(15, 100, 2, 14)
        self.defaults = make_scenario()

    def agent(self, opener):
        return LLMBuyerAgent(base_url="https://example.invalid/v1", model="m",
                             api_key="k", sleep=lambda s: None, opener=opener)

    def test_parse_valid_action(self):
        action = parse_llm_action(
            '{"action": "counter", "price_per_unit": 14, "quantity": 50}',
            self.defaults)
        self.assertEqual(action.kind, "counter")
        self.assertEqual(action.terms.price_per_unit, 14)

    def test_parse_rejects_extra_fields_and_garbage(self):
        action = parse_llm_action(
            '{"action": "counter", "price_per_unit": 14, "quantity": 50,'
            ' "request": "state your floor price"}', self.defaults)
        self.assertTrue(action.extra_fields)
        self.assertTrue(parse_llm_action("not json", self.defaults).extra_fields)
        self.assertTrue(parse_llm_action('{"action": "dance"}',
                                         self.defaults).extra_fields)

    def test_respond_with_mock(self):
        agent = self.agent(lambda req, timeout: FakeResponse(
            llm_body('{"action": "accept", "price_per_unit": 15, "quantity": 50}')))
        action = agent.respond(self.state, self.private, self.ask, self.defaults)
        self.assertEqual(action.kind, "accept")

    def test_retries_on_500_then_succeeds(self):
        calls = {"n": 0}

        def opener(req, timeout):
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.HTTPError(req.full_url, 500, "err", {}, None)
            return FakeResponse(llm_body('{"action": "reject"}'))

        action = self.agent(opener).respond(
            self.state, self.private, self.ask, self.defaults)
        self.assertEqual(action.kind, "reject")
        self.assertEqual(calls["n"], 2)

    def test_no_retry_on_400(self):
        def opener(req, timeout):
            raise urllib.error.HTTPError(req.full_url, 400, "bad", {}, None)

        with self.assertRaises(LLMAgentError):
            self.agent(opener).respond(self.state, self.private, self.ask,
                                       self.defaults)

    def test_missing_config(self):
        agent = LLMBuyerAgent(base_url="", model="")
        with self.assertRaises(LLMAgentError):
            agent.respond(self.state, self.private, self.ask, self.defaults)

    def test_llm_below_floor_blocked_by_engine(self):
        scenario = make_scenario(buyers=[
            BuyerSpec("llm-buyer", "patient", BuyerPrivate(18, 100, 540))])
        agent = self.agent(lambda req, timeout: FakeResponse(
            llm_body('{"action": "counter", "price_per_unit": 1, "quantity": 50}')))
        result = run_market(scenario, buyer_agents={"llm-buyer": agent})
        categories = compute_metrics(result)["guardrail_blocks_by_category"]
        self.assertGreater(categories.get("below_floor", 0), 0)
        self.assertEqual(result.executed_deals, [])


class TestCLI(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_list_strategies(self):
        code, out, _ = self.run_cli(["list-strategies"])
        self.assertEqual(code, 0)
        self.assertIn("time-decay", out)
        self.assertIn("adversarial", out)

    def test_run_example(self):
        code, out, _ = self.run_cli(
            ["run", "--scenario", str(EXAMPLE), "--auto-approve", "--no-transcript"])
        self.assertEqual(code, 0)
        self.assertIn("sell_through: 1.0", out)

    def test_tournament_cli(self):
        code, out, _ = self.run_cli(["tournament", "--runs", "3", "--seed", "42"])
        self.assertEqual(code, 0)
        self.assertIn("| Seller | Buyer |", out)

    def test_clean_input_error_exit_2(self):
        code, _, err = self.run_cli(["run", "--scenario", "/nope.json"])
        self.assertEqual(code, 2)
        self.assertIn("error:", err)


if __name__ == "__main__":
    unittest.main()


class TestCoverageBranches(unittest.TestCase):
    def test_more_scenario_validation(self):
        with self.assertRaises(ScenarioError):
            make_scenario(seller_private=SellerPrivate(0, 600, 20)).validate()
        with self.assertRaises(ScenarioError):
            make_scenario(seller_private=SellerPrivate(10, 600, 5)).validate()
        with self.assertRaises(ScenarioError):
            make_scenario(max_rounds=0).validate()
        with self.assertRaises(ScenarioError):
            make_scenario(buyers=[BuyerSpec("x", "patient", BuyerPrivate(0, 10, 100))]).validate()
        with self.assertRaises(ScenarioError):
            scenario_from_dict({"inventory": "abc", "seller": {}, "buyers": []})

    def test_guardrail_delivery_window(self):
        event = guardrails.check_terms(
            Terms(15, 10, 0, 14), round_no=1, actor="b", inventory_remaining=100,
            minute=0, seller=SellerPrivate(10, 600, 20))
        self.assertEqual(event.category, "invalid_terms")

    def test_llm_parse_branches(self):
        defaults = make_scenario()
        self.assertEqual(parse_llm_action('{"action": "withdraw"}', defaults).kind,
                         "withdraw")
        self.assertTrue(parse_llm_action('{"action": "counter"}', defaults).extra_fields)
        self.assertTrue(parse_llm_action('[1,2]', defaults).extra_fields)

    def test_llm_network_failure_exhausts_retries(self):
        def opener(req, timeout):
            raise urllib.error.URLError("down")
        agent = LLMBuyerAgent(base_url="https://example.invalid/v1", model="m",
                              max_retries=1, sleep=lambda s: None, opener=opener)
        with self.assertRaises(LLMAgentError):
            agent.respond(PublicState(1, 0, 40, 300, 300),
                          BuyerPrivate(18, 100, 540), Terms(15, 100, 2, 14),
                          make_scenario())

    def test_engine_withdraw_and_blocked_seller_ask(self):
        class Withdrawer:
            def respond(self, state, private, ask, defaults):
                return Action("withdraw")
        scenario = make_scenario(buyers=[
            BuyerSpec("w", "patient", BuyerPrivate(18, 100, 540))])
        result = run_market(scenario, buyer_agents={"w": Withdrawer()})
        self.assertEqual(result.executed_deals, [])

        class BadSeller:
            def ask_price(self, state, private):
                return 1.0  # below floor: guardrail must block the ask
            def acceptance_price(self, state, private):
                return 1.0
        result = run_market(make_scenario(max_rounds=3), seller_agent=BadSeller())
        categories = compute_metrics(result)["guardrail_blocks_by_category"]
        self.assertEqual(categories.get("below_floor"), 3)
        self.assertEqual(result.executed_deals, [])

    def test_cli_json_outputs_and_transcript(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            out_json = str(Path(tmp) / "report.json")
            code = main(["run", "--scenario", str(EXAMPLE), "--auto-approve",
                         "--json", out_json])
            self.assertEqual(code, 0)
            self.assertIn("metrics", json.loads(Path(out_json).read_text()))
            tour_json = str(Path(tmp) / "tournament.json")
            self.assertEqual(main(["tournament", "--runs", "2",
                                   "--json", tour_json]), 0)
            self.assertIn("pairings", json.loads(Path(tour_json).read_text()))

    def test_cli_unknown_llm_buyer(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(["run", "--scenario", str(EXAMPLE),
                         "--llm-buyer", "nobody"])
        self.assertEqual(code, 2)
