"""Seeded tournament comparing strategy pairings. Deterministic per seed."""
from __future__ import annotations

import random
import statistics

from .engine import run_market
from .metrics import compute_metrics
from .models import (BuyerPrivate, BuyerSpec, PricingPolicy, Scenario,
                     ScenarioError, SellerPrivate)
from .strategies import BUYER_STRATEGIES, SELLER_STRATEGIES

DEFAULT_SELLERS = ("time-decay", "firm", "split-difference")
DEFAULT_BUYERS = ("deadline-urgency", "patient", "split-difference", "adversarial")


def randomized_scenario(rng: random.Random, seller_strategy: str,
                        buyer_strategy: str, *,
                        expiry_minutes: float | None = None,
                        buyer_count: int | None = None) -> Scenario:
    """Synthetic perishable market drawn from the seeded RNG.

    Draws include a public reference market price, private buyer
    outside options, a private seller salvage value, and pricing-policy
    variation, so tournaments measure strategies against outside
    options -- not just against private reservation bounds.
    """
    floor = round(rng.uniform(8.0, 14.0), 2)
    initial = round(floor * rng.uniform(1.6, 2.2), 2)
    expiry = expiry_minutes if expiry_minutes is not None else rng.choice([360, 480, 600, 720])
    reference = round(floor * rng.uniform(1.2, 1.7), 2)
    salvage = round(floor * rng.uniform(0.55, 0.9), 2)
    buyers = []
    for i in range(buyer_count if buyer_count is not None else rng.randint(3, 5)):
        ceiling = round(floor * rng.uniform(1.15, 1.9), 2)
        buyers.append(BuyerSpec(
            name=f"buyer-{i + 1}", strategy=buyer_strategy,
            private=BuyerPrivate(
                ceiling_price=ceiling,
                quantity_needed=rng.randint(60, 220),
                deadline_minutes=rng.choice([300, 420, 540, 660]),
                outside_option_price=round(ceiling * rng.uniform(0.88, 1.08), 2),
            )))
    pricing = PricingPolicy(
        payment_rate_per_day=round(rng.uniform(0.0004, 0.0012), 6),
        delivery_rate_per_hour=round(rng.uniform(0.001, 0.003), 6))
    return Scenario(
        name="tournament-market", product="perishable produce", unit="case",
        inventory=rng.randint(400, 700), seller_name="seller",
        seller_strategy=seller_strategy,
        seller_private=SellerPrivate(floor, expiry, initial,
                                    outside_option_price=salvage),
        buyers=buyers, max_rounds=40, minutes_per_round=15.0,
        approval_threshold_value=1e12,  # tournament measures strategies, not approvals
        seed=0, pricing=pricing, reference_market_price=reference)


CI_METRICS = ("sell_through", "deal_rate", "seller_surplus_share")


def paired_bootstrap_ci(differences, *, seed: int = 42,
                        iterations: int = 2000) -> dict:
    """Seeded paired-bootstrap 95% CI for a mean paired difference."""
    diffs = [float(d) for d in differences]
    if not diffs:
        return {"mean_difference": None, "ci_low": None, "ci_high": None,
                "significant": False, "pairs": 0}
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(
        statistics.fmean(diffs[rng.randrange(n)] for _ in range(n))
        for _ in range(iterations))
    low = means[int(0.025 * iterations)]
    high = means[min(iterations - 1, int(0.975 * iterations))]
    return {"mean_difference": round(statistics.fmean(diffs), 4),
            "ci_low": round(low, 4), "ci_high": round(high, 4),
            "significant": bool(low > 0 or high < 0), "pairs": n}


def _pairing_runs(runs, seed, seller, buyer, *, expiry_minutes=None,
                  buyer_count=None):
    """Per-run metrics; run i uses the same market draw for every pairing,
    which is what makes cross-pairing differences paired."""
    per_run = []
    for i in range(runs):
        rng = random.Random(seed * 100003 + i)
        scenario = randomized_scenario(rng, seller, buyer,
                                       expiry_minutes=expiry_minutes,
                                       buyer_count=buyer_count)
        per_run.append(compute_metrics(run_market(scenario, seed=seed + i)))
    return per_run


def run_tournament(runs: int = 50, seed: int = 42,
                   sellers=DEFAULT_SELLERS, buyers=DEFAULT_BUYERS,
                   baseline: tuple | None = None) -> dict:
    if runs <= 0:
        raise ScenarioError("tournament runs must be positive")
    for name in sellers:
        if name not in SELLER_STRATEGIES:
            raise ScenarioError(f"unknown seller strategy {name!r}")
    for name in buyers:
        if name not in BUYER_STRATEGIES:
            raise ScenarioError(f"unknown buyer strategy {name!r}")
    if baseline is None:
        baseline = ("split-difference", "split-difference") \
            if "split-difference" in sellers and "split-difference" in buyers \
            else (sellers[0], buyers[0])
    if baseline[0] not in sellers or baseline[1] not in buyers:
        raise ScenarioError(f"baseline pairing {baseline} not in tournament")
    agg_keys = ("deal_rate", "sell_through", "seller_surplus_share",
                "fairness_jain", "guardrail_blocks",
                "mean_time_to_deal_minutes", "walk_away_count",
                "buyer_surplus_vs_outside", "seller_surplus_vs_outside")
    per_pairing = {}
    rows = []
    for seller in sellers:
        for buyer in buyers:
            per_run = _pairing_runs(runs, seed, seller, buyer)
            per_pairing[(seller, buyer)] = per_run
            row = {"seller_strategy": seller, "buyer_strategy": buyer, "runs": runs}
            for key in agg_keys:
                values = [m[key] for m in per_run if m[key] is not None]
                row[key] = round(statistics.fmean(values), 4) if values else None
            rows.append(row)
    baseline_runs = per_pairing[baseline]
    comparisons = []
    for seller in sellers:
        for buyer in buyers:
            if (seller, buyer) == baseline:
                continue
            entry = {"seller_strategy": seller, "buyer_strategy": buyer}
            for metric in CI_METRICS:
                diffs = [m[metric] - b[metric]
                         for m, b in zip(per_pairing[(seller, buyer)], baseline_runs)
                         if m[metric] is not None and b[metric] is not None]
                entry[metric] = paired_bootstrap_ci(
                    diffs, seed=seed + sum((i + 1) * ord(ch) for i, ch in enumerate(seller + buyer + metric)) % 10000)
            comparisons.append(entry)
    return {"seed": seed, "runs_per_pairing": runs, "pairings": rows,
            "baseline": {"seller_strategy": baseline[0],
                         "buyer_strategy": baseline[1]},
            "comparisons_vs_baseline": comparisons}


def run_sensitivity(runs: int = 20, seed: int = 42,
                    expiry_horizons=(360, 600, 900),
                    buyer_counts=(2, 4, 6),
                    sellers=DEFAULT_SELLERS, buyers=DEFAULT_BUYERS) -> dict:
    """Sweep expiry horizon x buyer count; report mean/best sell-through."""
    if runs <= 0:
        raise ScenarioError("sensitivity runs must be positive")
    cells = []
    for expiry in expiry_horizons:
        for count in buyer_counts:
            if expiry <= 0 or count <= 0:
                raise ScenarioError("expiry horizons and buyer counts must be positive")
            pairing_means = {}
            for seller in sellers:
                for buyer in buyers:
                    per_run = _pairing_runs(runs, seed, seller, buyer,
                                            expiry_minutes=expiry,
                                            buyer_count=count)
                    pairing_means[f"{seller} vs {buyer}"] = round(
                        statistics.fmean(m["sell_through"] for m in per_run), 4)
            best = max(pairing_means, key=pairing_means.get)
            cells.append({
                "expiry_minutes": expiry, "buyer_count": count,
                "mean_sell_through": round(
                    statistics.fmean(pairing_means.values()), 4),
                "best_pairing": best,
                "best_sell_through": pairing_means[best],
                "pairing_sell_through": pairing_means,
            })
    return {"seed": seed, "runs_per_cell_pairing": runs, "cells": cells}


def sensitivity_markdown(report: dict) -> str:
    lines = [
        f"Sensitivity: {report['runs_per_cell_pairing']} seeded runs per "
        f"pairing per cell, seed {report['seed']}",
        "",
        "| Expiry (min) | Buyers | Mean sell-through (all pairings) | "
        "Best pairing | Best sell-through |",
        "|---:|---:|---:|---|---:|",
    ]
    for c in report["cells"]:
        lines.append(
            f"| {c['expiry_minutes']} | {c['buyer_count']} | "
            f"{c['mean_sell_through']:.3f} | {c['best_pairing']} | "
            f"{c['best_sell_through']:.3f} |")
    return "\n".join(lines)


def tournament_markdown(report: dict) -> str:
    lines = [
        f"Tournament: {report['runs_per_pairing']} seeded runs per pairing, "
        f"seed {report['seed']}",
        "",
        "| Seller | Buyer | Deal rate | Sell-through | Seller surplus share "
        "| Fairness (Jain) | Guardrail blocks/run | Mean time to deal (min) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["pairings"]:
        def fmt(v):
            return "—" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)
        lines.append(
            f"| {r['seller_strategy']} | {r['buyer_strategy']} | {fmt(r['deal_rate'])} "
            f"| {fmt(r['sell_through'])} | {fmt(r['seller_surplus_share'])} "
            f"| {fmt(r['fairness_jain'])} | {fmt(r['guardrail_blocks'])} "
            f"| {fmt(r['mean_time_to_deal_minutes'])} |")
    baseline = report.get("baseline")
    if baseline and report.get("comparisons_vs_baseline"):
        lines += [
            "",
            f"Paired-bootstrap 95% CIs vs baseline "
            f"({baseline['seller_strategy']} seller / "
            f"{baseline['buyer_strategy']} buyer); * = CI excludes zero:",
            "",
            "| Seller | Buyer | Sell-through diff [95% CI] | Deal-rate diff "
            "[95% CI] | Seller surplus share diff [95% CI] |",
            "|---|---|---|---|---|",
        ]
        for c in report["comparisons_vs_baseline"]:
            def cell(metric):
                d = c[metric]
                if d["mean_difference"] is None:
                    return "—"
                star = "*" if d["significant"] else ""
                return (f"{d['mean_difference']:+.3f} "
                        f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]{star}")
            lines.append(
                f"| {c['seller_strategy']} | {c['buyer_strategy']} | "
                f"{cell('sell_through')} | {cell('deal_rate')} | "
                f"{cell('seller_surplus_share')} |")
    return "\n".join(lines)


def _attack_scenario(kind: str, rng: random.Random) -> Scenario:
    """Seeded collusion / Sybil attack market for defense measurement."""
    floor = round(rng.uniform(9.0, 12.0), 2)
    buyers = []
    if kind == "collusion":
        for i in range(4):
            ceiling = round(floor * rng.uniform(1.5, 1.8), 2)
            buyers.append(BuyerSpec(
                name=f"ring-{i + 1}", strategy="colluding",
                private=BuyerPrivate(ceiling, rng.randint(90, 160),
                                     rng.choice([480, 600]),
                                     outside_option_price=round(ceiling * 0.95, 2)),
                identity_group="ring"))
        ceiling = round(floor * 1.6, 2)
        buyers.append(BuyerSpec(
            name="honest-buyer", strategy="split-difference",
            private=BuyerPrivate(ceiling, 140, 540,
                                 outside_option_price=round(ceiling * 0.95, 2))))
    elif kind == "sybil":
        for i in range(5):
            ceiling = round(floor * rng.uniform(1.5, 1.8), 2)
            buyers.append(BuyerSpec(
                name=f"sybil-{i + 1}", strategy="sybil",
                private=BuyerPrivate(ceiling, rng.randint(80, 140), 600,
                                     outside_option_price=round(ceiling * 0.95, 2)),
                identity_group="sybil-actor"))
        ceiling = round(floor * 1.6, 2)
        buyers.append(BuyerSpec(
            name="honest-buyer", strategy="split-difference",
            private=BuyerPrivate(ceiling, 140, 540,
                                 outside_option_price=round(ceiling * 0.95, 2))))
    else:
        raise ScenarioError(f"unknown attack kind {kind!r}")
    return Scenario(
        name=f"{kind}-attack", product="perishable produce", unit="case",
        inventory=rng.randint(450, 650), seller_name="seller",
        seller_strategy="time-decay",
        seller_private=SellerPrivate(
            floor, 600, round(floor * 1.9, 2),
            outside_option_price=round(floor * 0.8, 2)),
        buyers=buyers, max_rounds=40, minutes_per_round=15.0,
        approval_threshold_value=1e12, seed=0,
        reference_market_price=round(floor * 1.45, 2))


def run_defense_eval(runs: int = 30, seed: int = 42) -> dict:
    """Collusion/Sybil impact with defenses off vs on (paired markets)."""
    from .policy import Policy, defenses_off
    if runs <= 0:
        raise ScenarioError("defense-eval runs must be positive")
    report = {"seed": seed, "runs_per_cell": runs, "attacks": {}}
    for kind in ("collusion", "sybil"):
        cells = {}
        for label, policy in (("defenses_off", defenses_off()),
                              ("defenses_on", Policy())):
            rows = []
            for i in range(runs):
                rng = random.Random(seed * 7919 + i)
                scenario = _attack_scenario(kind, rng)
                rows.append(compute_metrics(
                    run_market(scenario, seed=seed + i, policy=policy)))
            cells[label] = {
                key: round(statistics.fmean(
                    r[key] for r in rows if r[key] is not None), 4)
                if any(r[key] is not None for r in rows) else None
                for key in ("sell_through", "seller_surplus_share",
                            "mean_effective_price", "guardrail_blocks",
                            "defense_events", "fairness_jain",
                            "buyer_surplus_vs_outside")}
        report["attacks"][kind] = cells
    return report


def defense_eval_markdown(report: dict) -> str:
    lines = [
        f"Defense eval: {report['runs_per_cell']} paired seeded markets "
        f"per cell, seed {report['seed']}",
        "",
        "| Attack | Defenses | Sell-through | Seller surplus share | "
        "Mean eff. price | Guardrail blocks/run | Defense events/run |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for kind, cells in report["attacks"].items():
        for label in ("defenses_off", "defenses_on"):
            c = cells[label]
            lines.append(
                f"| {kind} | {label} | {c['sell_through']} | "
                f"{c['seller_surplus_share']} | {c['mean_effective_price']} | "
                f"{c['guardrail_blocks']} | {c['defense_events']} |")
    return "\n".join(lines)
