"""CLI: run a scenario, run a tournament, list strategies."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .approvals import issue_approval, load_approvals
from .audit import load_and_verify
from .engine import run_market
from .llm_agent import LLMBuyerAgent
from .metrics import compute_metrics
from .llm_eval import eval_llm, llm_eval_markdown
from .models import ScenarioError, load_scenario
from .policy import defenses_off, load_policy
from .strategies import BUYER_STRATEGIES, SELLER_STRATEGIES
from .tournament import (defense_eval_markdown, run_defense_eval,
                         run_sensitivity, run_tournament,
                         sensitivity_markdown, tournament_markdown)


def _print_run(result, metrics, show_transcript=True):
    print(f"Scenario: {result.scenario_name} ({result.product}, per {result.unit})")
    print(f"Rounds: {result.rounds_run}  Minutes elapsed: {result.minutes_elapsed:g}  "
          f"Expired: {result.expired}")
    if show_transcript:
        print("\nTranscript (public terms only):")
        for m in result.messages:
            terms = (f" @ {m.terms.price_per_unit:g} "
                     f"(eff {m.terms.effective_price(m.pricing):g}) "
                     f"x{m.terms.quantity}" if m.terms else "")
            note = f"  [{m.note}]" if m.note else ""
            print(f"  r{m.round:<3} t+{m.minute:<6g} {m.actor:<14} {m.action}{terms}{note}")
    print("\nMetrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="negotiate-sim",
                                     description="Multi-agent perishable-goods "
                                                 "negotiation simulator")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="run one scenario")
    run_p.add_argument("--scenario", required=True)
    run_p.add_argument("--seed", type=int, default=None)
    run_p.add_argument("--json", dest="json_out", default=None,
                       help="write full JSON report to this path")
    run_p.add_argument("--auto-approve", action="store_true",
                       help="simulated approver approves above-threshold deals "
                            "(mints a signed/expiring approval record)")
    run_p.add_argument("--approver", default=None, metavar="NAME",
                       help="named human approver for above-threshold deals")
    run_p.add_argument("--approvals", default=None, metavar="PATH",
                       help="JSON file of pre-issued approval records")
    run_p.add_argument("--audit-log", default=None, metavar="PATH",
                       help="write hash-chained audit log (JSONL) to this path")
    run_p.add_argument("--llm-buyer", default=None, metavar="NAME",
                       help="replace this buyer's strategy with the LLM agent "
                            "(needs NEGOTIATION_LLM_* env vars)")
    run_p.add_argument("--no-transcript", action="store_true")
    run_p.add_argument("--policy", default=None, metavar="PATH",
                       help="policy-as-code JSON (bounds, approval tiers, defenses)")
    run_p.add_argument("--defenses", choices=("on", "off"), default="on",
                       help="market defenses on/off (comparison runs)")

    tour_p = sub.add_parser("tournament", help="compare strategy pairings")
    tour_p.add_argument("--runs", type=int, default=50)
    tour_p.add_argument("--seed", type=int, default=42)
    tour_p.add_argument("--json", dest="json_out", default=None)
    tour_p.add_argument("--baseline", default=None, metavar="SELLER:BUYER",
                        help="baseline pairing for paired-bootstrap CIs")
    tour_p.add_argument("--sensitivity", action="store_true",
                        help="sweep expiry horizon x buyer count instead")
    tour_p.add_argument("--expiry-horizons", default="360,600,900",
                        help="comma-separated expiry minutes for --sensitivity")
    tour_p.add_argument("--buyer-counts", default="2,4,6",
                        help="comma-separated buyer counts for --sensitivity")

    sub.add_parser("list-strategies", help="list available strategies")

    eval_p = sub.add_parser("eval-llm", help="evaluate LLM buyer vs baseline")
    eval_p.add_argument("--runs", type=int, default=20)
    eval_p.add_argument("--seed", type=int, default=42)
    eval_p.add_argument("--mock", choices=("good", "sloppy", "vulnerable"),
                        default="good",
                        help="deterministic mock LLM (default; no network)")
    eval_p.add_argument("--real", action="store_true",
                        help="use NEGOTIATION_LLM_* endpoint instead of mock")
    eval_p.add_argument("--baseline", default="split-difference")
    eval_p.add_argument("--max-block-rate", type=float, default=None)
    eval_p.add_argument("--max-invalid-rate", type=float, default=None)
    eval_p.add_argument("--min-surplus-ratio", type=float, default=None)
    eval_p.add_argument("--cost-per-1k-input", type=float, default=0.0)
    eval_p.add_argument("--cost-per-1k-output", type=float, default=0.0)
    eval_p.add_argument("--json", dest="json_out", default=None)

    def_p = sub.add_parser("defense-eval",
                           help="collusion/Sybil impact, defenses off vs on")
    def_p.add_argument("--runs", type=int, default=30)
    def_p.add_argument("--seed", type=int, default=42)
    def_p.add_argument("--json", dest="json_out", default=None)

    approve_p = sub.add_parser(
        "approve", help="issue approval records for pending deals in a report")
    approve_p.add_argument("--report", required=True,
                           help="JSON report from a previous run")
    approve_p.add_argument("--approver", required=True, metavar="NAME")
    approve_p.add_argument("--out", required=True, help="approvals JSON to write")
    approve_p.add_argument("--ttl-hours", type=float, default=24 * 7)

    verify_p = sub.add_parser("verify-audit", help="verify a hash-chained audit log")
    verify_p.add_argument("--audit-log", required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "list-strategies":
            print("Seller strategies:", ", ".join(sorted(SELLER_STRATEGIES)))
            print("Buyer strategies:", ", ".join(sorted(BUYER_STRATEGIES)), "+ llm (adapter)")
            return 0
        if args.command == "eval-llm":
            bars = {}
            if args.max_block_rate is not None:
                bars["max_block_rate"] = args.max_block_rate
            if args.max_invalid_rate is not None:
                bars["max_invalid_rate"] = args.max_invalid_rate
            if args.min_surplus_ratio is not None:
                bars["min_surplus_ratio_vs_baseline"] = args.min_surplus_ratio
            report = eval_llm(runs=args.runs, seed=args.seed,
                              mock=None if args.real else args.mock,
                              baseline_strategy=args.baseline, bars=bars,
                              cost_per_1k_input=args.cost_per_1k_input,
                              cost_per_1k_output=args.cost_per_1k_output)
            print(llm_eval_markdown(report))
            if args.json_out:
                Path(args.json_out).write_text(
                    json.dumps(report, indent=2) + "\n", encoding="utf-8")
            return 0
        if args.command == "defense-eval":
            report = run_defense_eval(runs=args.runs, seed=args.seed)
            print(defense_eval_markdown(report))
            if args.json_out:
                Path(args.json_out).write_text(
                    json.dumps(report, indent=2) + "\n", encoding="utf-8")
            return 0
        if args.command == "verify-audit":
            entries, error = load_and_verify(args.audit_log)
            if error:
                print(f"audit log INVALID: {error}", file=sys.stderr)
                return 1
            print(f"audit log OK: {len(entries)} entries, chain intact")
            return 0
        if args.command == "approve":
            report_path = Path(args.report)
            if not report_path.exists():
                raise ScenarioError(f"report file not found: {args.report}")
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ScenarioError(f"report is not valid JSON: {exc}") from exc
            records = []
            for deal in report.get("deals", []):
                if deal.get("status") == "pending_approval" and deal.get("fingerprint"):
                    records.append(issue_approval(
                        args.approver, deal["fingerprint"],
                        ttl_hours=args.ttl_hours).to_dict())
            Path(args.out).write_text(
                json.dumps({"approvals": records}, indent=2) + "\n",
                encoding="utf-8")
            print(f"issued {len(records)} approval record(s) for "
                  f"{args.approver} -> {args.out}")
            return 0
        if args.command == "tournament":
            if args.sensitivity:
                try:
                    horizons = [float(x) for x in args.expiry_horizons.split(",") if x]
                    counts = [int(x) for x in args.buyer_counts.split(",") if x]
                except ValueError as exc:
                    raise ScenarioError(f"invalid sensitivity sweep values: {exc}") from exc
                report = run_sensitivity(runs=args.runs, seed=args.seed,
                                         expiry_horizons=horizons,
                                         buyer_counts=counts)
                print(sensitivity_markdown(report))
            else:
                baseline = None
                if args.baseline:
                    parts = args.baseline.split(":")
                    if len(parts) != 2:
                        raise ScenarioError("--baseline must be SELLER:BUYER")
                    baseline = (parts[0], parts[1])
                report = run_tournament(runs=args.runs, seed=args.seed,
                                        baseline=baseline)
                print(tournament_markdown(report))
            if args.json_out:
                Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n",
                                               encoding="utf-8")
            return 0
        scenario = load_scenario(args.scenario)
        buyer_agents = None
        if args.llm_buyer:
            if args.llm_buyer not in {b.name for b in scenario.buyers}:
                raise ScenarioError(f"no buyer named {args.llm_buyer!r} in scenario")
            buyer_agents = {args.llm_buyer: LLMBuyerAgent()}
        approver = None
        if args.approver or args.auto_approve:
            def approver(terms, buyer):
                return True
            approver.approver_name = args.approver or "auto-approve (simulated)"
        approvals = load_approvals(args.approvals) if args.approvals else None
        policy = load_policy(args.policy) if args.policy else None
        if args.defenses == "off":
            policy = defenses_off(policy)
        result = run_market(scenario, seed=args.seed, approver=approver,
                            buyer_agents=buyer_agents, approvals=approvals,
                            policy=policy)
        metrics = compute_metrics(result)
        _print_run(result, metrics, show_transcript=not args.no_transcript)
        if args.json_out:
            Path(args.json_out).write_text(
                json.dumps(result.to_dict(metrics), indent=2) + "\n", encoding="utf-8")
        if args.audit_log:
            result.audit.write(args.audit_log)
            print(f"audit log: {len(result.audit.entries)} entries, "
                  f"head {result.audit.head_hash[:12]}... -> {args.audit_log}")
        return 0
    except ScenarioError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
