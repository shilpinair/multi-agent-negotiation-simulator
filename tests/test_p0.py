"""P0 tests: effective pricing, outside options, signed approvals,
hash-chained audit log, tournament statistics and sensitivity."""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import timedelta
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from negotiation_sim import guardrails
from negotiation_sim.approvals import (ApprovalRecord, deal_fingerprint,
                                       issue_approval, load_approvals,
                                       sim_time, verify_approval)
from negotiation_sim.audit import AuditLog, load_and_verify, verify_entries
from negotiation_sim.cli import main
from negotiation_sim.engine import run_market
from negotiation_sim.metrics import compute_metrics
from negotiation_sim.models import (BuyerPrivate, BuyerSpec, PricingPolicy,
                                    PublicState, Scenario, ScenarioError,
                                    SellerPrivate, Terms, load_scenario,
                                    scenario_from_dict)
from negotiation_sim.strategies import make_buyer_strategy
from negotiation_sim.tournament import (paired_bootstrap_ci, run_sensitivity,
                                        run_tournament, sensitivity_markdown,
                                        tournament_markdown)

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "strawberries.json"


def make_scenario(**overrides):
    data = dict(
        name="test", product="berries", unit="case", inventory=300,
        seller_name="seller", seller_strategy="time-decay",
        seller_private=SellerPrivate(10.0, 600, 20.0, outside_option_price=7.31),
        buyers=[BuyerSpec("b1", "deadline-urgency",
                          BuyerPrivate(18.0, 150, 540, outside_option_price=17.13)),
                BuyerSpec("b2", "patient",
                          BuyerPrivate(16.0, 150, 600, outside_option_price=15.71))],
        approval_threshold_value=1e12, seed=7,
        reference_market_price=13.97)
    data.update(overrides)
    return Scenario(**data)


class TestEffectivePricing(unittest.TestCase):
    def test_formula(self):
        policy = PricingPolicy()
        # Reference terms: effective == nominal.
        self.assertEqual(Terms(20, 10, 4, 14).effective_price(policy), 20.0)
        # 30 extra payment days at 0.08%/day -> -2.4%.
        self.assertAlmostEqual(Terms(20, 10, 4, 44).effective_price(policy), 19.52)
        # 6 extra delivery hours at 0.2%/h -> -1.2%.
        self.assertAlmostEqual(Terms(20, 10, 10, 14).effective_price(policy), 19.76)
        # Fast payment/delivery raises effective price.
        self.assertGreater(Terms(20, 10, 1, 0).effective_price(policy), 20.0)

    def test_nominally_above_floor_but_effectively_below_blocked(self):
        seller = SellerPrivate(10.0, 600, 20.0)
        buyer = BuyerPrivate(18.0, 100, 540)
        # Nominal 10.10 > floor 10, but 90-day terms + slow delivery push
        # effective price below floor.
        terms = Terms(10.10, 50, 8, 90)
        self.assertLess(terms.effective_price(), 10.0)
        event = guardrails.check_terms(
            terms, round_no=1, actor="b1", inventory_remaining=300, minute=0,
            seller=seller, buyer=buyer)
        self.assertEqual(event.category, "below_floor")

    def test_effectively_above_ceiling_blocked(self):
        seller = SellerPrivate(10.0, 600, 20.0)
        buyer = BuyerPrivate(18.0, 100, 540)
        terms = Terms(17.95, 50, 0.5, 0)  # fast terms inflate effective price
        self.assertGreater(terms.effective_price(), 18.0)
        event = guardrails.check_terms(
            terms, round_no=1, actor="b1", inventory_remaining=300, minute=0,
            seller=seller, buyer=buyer)
        self.assertEqual(event.category, "above_ceiling")

    def test_approval_threshold_on_effective_value(self):
        terms = Terms(100, 100, 4, 90)  # nominal 10000, effective lower
        self.assertTrue(guardrails.requires_approval(terms, 9000))
        self.assertFalse(guardrails.requires_approval(terms, 9900))

    def test_pricing_policy_validation_and_scenario_parsing(self):
        with self.assertRaises(ScenarioError):
            PricingPolicy(payment_rate_per_day=1.0).validate()
        scenario = load_scenario(EXAMPLE)
        self.assertEqual(scenario.pricing.payment_rate_per_day, 0.0008)
        self.assertEqual(scenario.reference_market_price, 16.5)


class TestOutsideOptions(unittest.TestCase):
    def test_above_outside_option_blocked(self):
        seller = SellerPrivate(10.0, 600, 20.0)
        buyer = BuyerPrivate(18.0, 100, 540, outside_option_price=15.0)
        event = guardrails.check_terms(
            Terms(16, 50, 4, 14), round_no=1, actor="b1",
            inventory_remaining=300, minute=0, seller=seller, buyer=buyer)
        self.assertEqual(event.category, "above_outside_option")

    def test_below_salvage_blocked(self):
        seller = SellerPrivate(9.0, 600, 20.0, outside_option_price=9.5)
        event = guardrails.check_terms(
            Terms(9.25, 50, 4, 14), round_no=1, actor="b1",
            inventory_remaining=300, minute=0, seller=seller)
        self.assertEqual(event.category, "below_outside_option")

    def test_buyer_walks_away_late_above_outside(self):
        scenario = make_scenario()
        state = PublicState(35, 510, 40, 300, 300)
        private = BuyerPrivate(18.0, 100, 540, outside_option_price=12.0)
        action = make_buyer_strategy("patient").respond(
            state, private, Terms(15, 100, 4, 14), scenario)
        self.assertEqual(action.kind, "withdraw")

    def test_outside_metrics_and_no_leak(self):
        result = run_market(make_scenario())
        metrics = compute_metrics(result)
        for key in ("seller_surplus_vs_outside", "buyer_surplus_vs_outside",
                    "seller_surplus_vs_reference", "buyer_surplus_vs_reference",
                    "walk_away_count", "mean_effective_price",
                    "total_effective_value"):
            self.assertIn(key, metrics)
        blob = json.dumps(result.to_dict(metrics))
        for secret in ("7.31", "17.13", "15.71", "outside_option"):
            self.assertNotIn(secret, blob)

    def test_example_outside_values_never_leak(self):
        scenario = load_scenario(EXAMPLE)
        result = run_market(scenario, approver=lambda t, b: True)
        blob = json.dumps(result.to_dict(compute_metrics(result))) \
            + result.audit.to_jsonl()
        for secret in ("9.83", "19.27", "16.23", "19.13", "16.89",
                       "outside_option", "11.37", "18.73"):
            self.assertNotIn(secret, blob)


class TestApprovals(unittest.TestCase):
    def setUp(self):
        self.terms = Terms(15, 100, 4, 14)
        self.fingerprint = deal_fingerprint("test", "b1", self.terms, 15.0)

    def test_valid_approval_verifies(self):
        record = issue_approval("Ada", self.fingerprint, key="")
        self.assertIsNone(verify_approval(record, self.fingerprint,
                                          now=sim_time(60), key=""))

    def test_expired_and_not_yet_valid_rejected(self):
        record = issue_approval("Ada", self.fingerprint, ttl_hours=1, key="")
        self.assertIn("expired", verify_approval(
            record, self.fingerprint, now=sim_time(120), key=""))
        future = issue_approval("Ada", self.fingerprint,
                                issued_at=sim_time(600), key="")
        self.assertIn("not yet valid", verify_approval(
            future, self.fingerprint, now=sim_time(0), key=""))

    def test_wrong_deal_rejected(self):
        record = issue_approval("Ada", self.fingerprint, key="")
        other = deal_fingerprint("test", "b2", self.terms, 15.0)
        self.assertIn("different deal",
                      verify_approval(record, other, key=""))

    def test_signed_approval_and_tamper_detection(self):
        record = issue_approval("Ada", self.fingerprint, key="s3cret")
        self.assertEqual(record.algorithm, "hmac-sha256")
        self.assertIsNone(verify_approval(record, self.fingerprint,
                                          now=sim_time(10), key="s3cret"))
        tampered = ApprovalRecord.from_dict(record.to_dict())
        tampered.approver = "Mallory"
        self.assertIn("signature", verify_approval(
            tampered, self.fingerprint, now=sim_time(10), key="s3cret"))

    def test_unsigned_refused_when_key_configured(self):
        record = issue_approval("Ada", self.fingerprint, key="")
        self.assertIn("unsigned", verify_approval(
            record, self.fingerprint, now=sim_time(10), key="s3cret"))

    def test_env_key_used_by_default(self):
        with mock.patch.dict(os.environ, {"NEGOTIATION_APPROVAL_KEY": "envkey"}):
            record = issue_approval("Ada", self.fingerprint)
            self.assertEqual(record.algorithm, "hmac-sha256")
            self.assertIsNone(verify_approval(record, self.fingerprint,
                                              now=sim_time(5)))

    def test_engine_executes_with_preissued_approval(self):
        scenario = make_scenario(approval_threshold_value=100.0)
        pending = run_market(scenario)
        fingerprints = [d.fingerprint for d in pending.deals
                        if d.status == "pending_approval"]
        self.assertTrue(fingerprints)
        records = [issue_approval("Ada", fp, key="") for fp in fingerprints]
        result = run_market(scenario, approvals=records, approval_key="")
        metrics = compute_metrics(result)
        self.assertGreaterEqual(
            metrics["approval_outcomes"]["executed_after_approval"], 1)
        approved = [d for d in result.executed_deals if d.approval]
        self.assertEqual(approved[0].approval["approver"], "Ada")

    def test_engine_rejects_expired_approval(self):
        scenario = make_scenario(approval_threshold_value=100.0)
        pending = run_market(scenario)
        records = [issue_approval("Ada", d.fingerprint, ttl_hours=0.001, key="")
                   for d in pending.deals if d.status == "pending_approval"]
        result = run_market(scenario, approvals=records, approval_key="")
        metrics = compute_metrics(result)
        self.assertGreaterEqual(metrics["approval_outcomes"]["invalid_approval"], 1)

    def test_approval_cannot_be_reused_for_other_deal(self):
        scenario = make_scenario(approval_threshold_value=100.0)
        pending = run_market(scenario)
        fp = [d.fingerprint for d in pending.deals
              if d.status == "pending_approval"][0]
        record = issue_approval("Ada", fp, key="")
        record.fingerprint = "0" * 64  # bound to no real deal now
        result = run_market(scenario, approvals=[record], approval_key="")
        metrics = compute_metrics(result)
        self.assertEqual(metrics["approval_outcomes"]["executed_after_approval"], 0)

    def test_load_approvals_errors(self):
        with self.assertRaises(ScenarioError):
            load_approvals("/nonexistent.json")
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{nope")
            with self.assertRaises(ScenarioError):
                load_approvals(str(bad))
            bad.write_text(json.dumps({"approvals": [{"approver": "Ada"}]}))
            with self.assertRaises(ScenarioError):
                load_approvals(str(bad))


class TestAuditLog(unittest.TestCase):
    def test_chain_verifies_and_tamper_detected(self):
        result = run_market(make_scenario())
        entries = result.audit.entries
        self.assertTrue(entries)
        self.assertIsNone(verify_entries(entries))
        self.assertEqual(result.to_dict(compute_metrics(result))["audit_head_hash"],
                         result.audit.head_hash)
        tampered = json.loads(json.dumps(entries))
        tampered[3]["actor"] = "mallory"
        self.assertIn("tampered", verify_entries(tampered))
        deleted = entries[:2] + entries[3:]
        self.assertIsNotNone(verify_entries(deleted))
        reordered = list(entries)
        reordered[1], reordered[2] = reordered[2], reordered[1]
        self.assertIsNotNone(verify_entries(reordered))

    def test_export_and_verify_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            audit_path = str(Path(tmp) / "audit.jsonl")
            with redirect_stdout(io.StringIO()):
                code = main(["run", "--scenario", str(EXAMPLE), "--approver", "Ada",
                             "--no-transcript", "--audit-log", audit_path])
            self.assertEqual(code, 0)
            entries, error = load_and_verify(audit_path)
            self.assertIsNone(error)
            self.assertTrue(entries)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["verify-audit", "--audit-log", audit_path]), 0)
            lines = Path(audit_path).read_text().splitlines()
            entry = json.loads(lines[2])
            entry["note"] = "edited"
            lines[2] = json.dumps(entry)
            Path(audit_path).write_text("\n".join(lines) + "\n")
            with redirect_stderr(io.StringIO()):
                self.assertEqual(main(["verify-audit", "--audit-log", audit_path]), 1)


class TestTournamentStats(unittest.TestCase):
    def test_paired_bootstrap_ci(self):
        ci = paired_bootstrap_ci([0.1] * 20, seed=1)
        self.assertTrue(ci["significant"])
        self.assertAlmostEqual(ci["mean_difference"], 0.1)
        ci = paired_bootstrap_ci([0.1, -0.1] * 10, seed=1)
        self.assertFalse(ci["significant"])
        self.assertEqual(paired_bootstrap_ci([], seed=1)["pairs"], 0)
        # Deterministic for a seed.
        self.assertEqual(paired_bootstrap_ci([0.01 * i for i in range(20)], seed=3),
                         paired_bootstrap_ci([0.01 * i for i in range(20)], seed=3))

    def test_tournament_comparisons_vs_baseline(self):
        report = run_tournament(runs=6, seed=42)
        self.assertEqual(report["baseline"],
                         {"seller_strategy": "split-difference",
                          "buyer_strategy": "split-difference"})
        self.assertEqual(len(report["comparisons_vs_baseline"]), 11)
        for entry in report["comparisons_vs_baseline"]:
            for metric in ("sell_through", "deal_rate", "seller_surplus_share"):
                self.assertIn("ci_low", entry[metric])
        self.assertIn("Paired-bootstrap", tournament_markdown(report))
        # Deterministic across calls (stable bootstrap seeds).
        self.assertEqual(report, run_tournament(runs=6, seed=42))

    def test_sensitivity_sweep(self):
        report = run_sensitivity(runs=3, seed=42, expiry_horizons=(360, 900),
                                 buyer_counts=(2, 6))
        self.assertEqual(len(report["cells"]), 4)
        for cell in report["cells"]:
            self.assertIn("best_pairing", cell)
            self.assertGreaterEqual(cell["best_sell_through"],
                                    cell["mean_sell_through"])
        self.assertIn("Sensitivity", sensitivity_markdown(report))
        with self.assertRaises(ScenarioError):
            run_sensitivity(runs=0)
        with self.assertRaises(ScenarioError):
            run_sensitivity(runs=1, expiry_horizons=(0,))


class TestCliP0(unittest.TestCase):
    def test_approve_flow_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = str(Path(tmp) / "report.json")
            approvals = str(Path(tmp) / "approvals.json")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["run", "--scenario", str(EXAMPLE),
                                       "--no-transcript", "--json", report]), 0)
                self.assertEqual(main(["approve", "--report", report,
                                       "--approver", "Ada",
                                       "--out", approvals]), 0)
                out = io.StringIO()
                with redirect_stdout(out):
                    self.assertEqual(main(["run", "--scenario", str(EXAMPLE),
                                           "--no-transcript",
                                           "--approvals", approvals]), 0)
            self.assertIn("sell_through: 1.0", out.getvalue())

    def test_tournament_sensitivity_cli(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["tournament", "--runs", "2", "--sensitivity",
                         "--expiry-horizons", "360,900", "--buyer-counts", "2,4"])
        self.assertEqual(code, 0)
        self.assertIn("Sensitivity", out.getvalue())
        with redirect_stderr(io.StringIO()):
            self.assertEqual(main(["tournament", "--runs", "2", "--sensitivity",
                                   "--expiry-horizons", "abc"]), 2)

    def test_baseline_flag_and_bad_baseline(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["tournament", "--runs", "2",
                                   "--baseline", "firm:patient"]), 0)
        self.assertIn("firm seller / patient buyer", out.getvalue())
        with redirect_stderr(io.StringIO()):
            self.assertEqual(main(["tournament", "--runs", "2",
                                   "--baseline", "firm"]), 2)


if __name__ == "__main__":
    unittest.main()
