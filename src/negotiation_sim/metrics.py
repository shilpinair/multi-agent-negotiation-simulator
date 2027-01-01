"""Run metrics. Aggregates only -- no private constraint values."""
from __future__ import annotations

from .engine import RunResult


def jain_index(values) -> float:
    """Jain's fairness index in [0, 1]; 1.0 is perfectly equal."""
    vals = [float(v) for v in values]
    if not vals or sum(vals) == 0:
        return 0.0
    return round((sum(vals) ** 2) / (len(vals) * sum(v * v for v in vals)), 4)


def compute_metrics(result: RunResult) -> dict:
    executed = result.executed_deals
    sold = sum(d.terms.quantity for d in executed)
    total_surplus = result._seller_surplus + result._buyer_surplus
    fulfilled_fraction = [
        (result._fulfilled.get(name, 0) / needed if needed else 0.0)
        for name, needed in result._needed.items()
    ]
    approvals = {"executed_after_approval": 0, "pending_approval": 0,
                 "rejected_by_approver": 0, "invalid_approval": 0}
    for deal in result.deals:
        if deal.status == "pending_approval":
            approvals["pending_approval"] += 1
        elif deal.status == "rejected_by_approver":
            approvals["rejected_by_approver"] += 1
        elif deal.status == "invalid_approval":
            approvals["invalid_approval"] += 1
        elif deal.status == "executed" and deal.approval is not None:
            approvals["executed_after_approval"] += 1
    return {
        "deal_rate": round(len(executed) / max(1, len(result._needed)), 4),
        "deals_executed": len(executed),
        "units_sold": sold,
        "sell_through": round(sold / result.initial_inventory, 4)
        if result.initial_inventory else 0.0,
        "spoilage_units": sum(
            result.seller_remaining.get(name, 0)
            for name, exp in result.seller_expired.items() if exp)
        if result.seller_expired else
        (result.inventory_remaining if result.expired else 0),
        "waste_avoided_fraction": round(sold / result.initial_inventory, 4)
        if result.initial_inventory else 0.0,
        "mean_time_to_deal_minutes": round(
            sum(d.minute for d in executed) / len(executed), 2) if executed else None,
        "first_deal_minute": executed[0].minute if executed else None,
        "total_value": round(sum(d.terms.value for d in executed), 2),
        "total_effective_value": round(
            sum(d.terms.effective_value(d.pricing) for d in executed), 2),
        "mean_effective_price": round(
            sum(d.effective_price * d.terms.quantity for d in executed) / sold, 4)
        if sold else None,
        "seller_surplus_vs_outside": round(result._seller_surplus_vs_outside, 2),
        "buyer_surplus_vs_outside": round(result._buyer_surplus_vs_outside, 2),
        "seller_surplus_vs_reference": round(result._seller_surplus_vs_reference, 2),
        "buyer_surplus_vs_reference": round(result._buyer_surplus_vs_reference, 2),
        "walk_away_count": result._walk_aways,
        "seller_surplus_share": round(result._seller_surplus / total_surplus, 4)
        if total_surplus > 0 else None,
        "buyer_surplus_share": round(result._buyer_surplus / total_surplus, 4)
        if total_surplus > 0 else None,
        "fairness_jain": jain_index(fulfilled_fraction),
        "per_seller": {
            name: {
                "initial_inventory": result.seller_initial.get(name, 0),
                "units_sold": result.seller_initial.get(name, 0)
                - result.seller_remaining.get(name, 0),
                "sell_through": round(
                    (result.seller_initial.get(name, 0)
                     - result.seller_remaining.get(name, 0))
                    / result.seller_initial[name], 4)
                if result.seller_initial.get(name) else 0.0,
                "spoilage_units": result.seller_remaining.get(name, 0)
                if result.seller_expired.get(name) else 0,
                "expired": result.seller_expired.get(name, False),
                "deals_executed": sum(1 for d in executed if d.seller == name),
            } for name in result.seller_initial},
        "seller_fairness_jain": jain_index([
            (result.seller_initial.get(n, 0) - result.seller_remaining.get(n, 0))
            / result.seller_initial[n] if result.seller_initial.get(n) else 0.0
            for n in result.seller_initial]),
        "defense_events": len(result.defense_events),
        "defense_events_by_category": _count_defense(result),
        "buyer_actions": result._buyer_actions,
        "guardrail_blocks": len(result.guardrail_events),
        "guardrail_blocks_by_category": _count_categories(result),
        "approval_outcomes": approvals,
        "rounds_run": result.rounds_run,
        "expired": result.expired,
    }


def _count_categories(result: RunResult) -> dict:
    counts: dict = {}
    for event in result.guardrail_events:
        counts[event.category] = counts.get(event.category, 0) + 1
    return dict(sorted(counts.items()))


def _count_defense(result: RunResult) -> dict:
    counts: dict = {}
    for event in result.defense_events:
        counts[event.category] = counts.get(event.category, 0) + 1
    return dict(sorted(counts.items()))
