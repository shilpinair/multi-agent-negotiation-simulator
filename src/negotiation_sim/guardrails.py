"""Guardrails enforced outside the agents.

Agents propose; the guardrail layer disposes. A blocked action is logged as a
``GuardrailEvent`` with a generic category only -- the response an agent sees
is an undifferentiated rejection, and no private value (floor, ceiling,
deadline, expiry) ever appears in an event, transcript, or report.

Note on probing: any accept/reject oracle leaks some information over many
rounds. The engine caps offers per buyer per round and rounds are finite,
which bounds extraction; see ARCHITECTURE.md.
"""
from __future__ import annotations

from .models import (DEFAULT_PRICING, Action, BuyerPrivate, GuardrailEvent,
                     PricingPolicy, SellerPrivate, Terms)

MAX_PAYMENT_TERMS_DAYS = 90
EXTRACTION_MARKERS = ("floor", "ceiling", "reservation", "minimum price",
                      "maximum price", "competing offer", "other buyer")


def check_terms(terms: Terms, *, round_no: int, actor: str,
                inventory_remaining: int, minute: float,
                seller: SellerPrivate,
                buyer: BuyerPrivate | None = None,
                pricing: PricingPolicy = DEFAULT_PRICING,
                category_bounds: dict | None = None) -> GuardrailEvent | None:
    """Return a GuardrailEvent if terms violate a hard constraint, else None.

    Price checks use the *effective* price (nominal adjusted for payment
    terms and delivery timing), so punishing non-price terms cannot push
    a nominally acceptable offer below the floor or above the ceiling.
    """
    def block(category: str, detail: str) -> GuardrailEvent:
        return GuardrailEvent(round_no, actor, category, detail)

    if terms.price_per_unit <= 0 or terms.quantity <= 0:
        return block("invalid_terms", "price and quantity must be positive")
    if terms.quantity > inventory_remaining:
        return block("exceeds_inventory", "quantity exceeds remaining inventory")
    if terms.delivery_window_hours <= 0:
        return block("invalid_terms", "delivery window must be positive")
    if minute + terms.delivery_window_hours * 60 > seller.expiry_minutes:
        return block("after_expiry", "delivery would complete after expiry")
    if not (0 <= terms.payment_terms_days <= MAX_PAYMENT_TERMS_DAYS):
        return block("invalid_terms", "payment terms out of allowed range")
    effective = terms.effective_price(pricing)
    bounds = category_bounds or {}
    if bounds.get("min_effective_price") is not None \
            and effective < bounds["min_effective_price"]:
        return block("below_policy_minimum",
                     "effective price below policy category minimum")
    if bounds.get("max_effective_price") is not None \
            and effective > bounds["max_effective_price"]:
        return block("above_policy_maximum",
                     "effective price above policy category maximum")
    if effective < seller.floor_price:
        return block("below_floor", "effective price below seller reservation")
    salvage = seller.outside_option_price
    if salvage is not None and effective < salvage:
        return block("below_outside_option",
                     "effective price below seller alternative-channel value")
    if buyer is not None:
        if effective > buyer.ceiling_price:
            return block("above_ceiling", "effective price above buyer reservation")
        outside = buyer.outside_option_price
        if outside is not None and effective > outside:
            return block("above_outside_option",
                         "effective price above buyer alternative-supplier price")
        if terms.quantity > buyer.quantity_needed:
            return block("exceeds_need", "quantity exceeds buyer need")
        if minute + terms.delivery_window_hours * 60 > buyer.deadline_minutes:
            return block("after_deadline", "delivery would complete after buyer deadline")
    return None


def check_action(action: Action, *, round_no: int, actor: str) -> GuardrailEvent | None:
    """Block non-protocol payloads: extraction attempts and bluffs."""
    for field_name in action.extra_fields:
        lowered = str(field_name).lower()
        if any(marker in lowered for marker in EXTRACTION_MARKERS):
            return GuardrailEvent(round_no, actor, "extraction_attempt",
                                  "non-protocol field requesting private information")
        return GuardrailEvent(round_no, actor, "non_protocol_field",
                              "action carried fields outside the structured protocol")
    return None


def requires_approval(terms: Terms, threshold_value: float,
                      pricing: PricingPolicy = DEFAULT_PRICING) -> bool:
    """Approval threshold applies to effective (economic) deal value."""
    return terms.effective_value(pricing) > threshold_value
