"""Market engine: one or more sellers, competing buyers, simulated clock.

Round flow: each live seller posts an ask -> each active buyer responds
to each seller (cheapest ask first) in a seeded order -> each seller
accepts the best valid counter at/above its acceptance price, or the
clock advances. Guardrails validate every action before it can take
effect; policy defenses (rate limits, probe-increment minimums,
probing suspension, identity linkage for collusion/Sybil groups) are
enforced here, outside the agents. Deals above the approval threshold
(policy tiers override scenario constants) pause for a human approver.
Inventory is tracked per seller; a deal can never consume inventory
another deal already took (no double-sell).
"""
from __future__ import annotations

import random
from collections import defaultdict, deque
from dataclasses import dataclass, field

from . import guardrails
from .approvals import (ApprovalRecord, deal_fingerprint, issue_approval,
                        sim_time, verify_approval)
from .audit import AuditLog
from .models import (Action, BuyerPrivate, Deal, GuardrailEvent, Message,
                     PublicState, Scenario, Terms)
from .policy import Policy
from .strategies import make_buyer_strategy, make_seller_strategy

PROBING_CATEGORIES = ("below_floor", "below_outside_option",
                      "extraction_attempt", "non_protocol_field",
                      "below_policy_minimum")


@dataclass
class RunResult:
    scenario_name: str
    product: str
    unit: str
    seed: int
    initial_inventory: int
    inventory_remaining: int
    messages: list = field(default_factory=list)
    guardrail_events: list = field(default_factory=list)
    deals: list = field(default_factory=list)
    rounds_run: int = 0
    minutes_elapsed: float = 0.0
    expired: bool = False
    defense_events: list = field(default_factory=list)
    policy_name: str = "default"
    policy_hash: str = ""
    defenses_enabled: bool = True
    # Per-seller public inventory accounting.
    seller_initial: dict = field(default_factory=dict)
    seller_remaining: dict = field(default_factory=dict)
    seller_expired: dict = field(default_factory=dict)
    # Private aggregates for metrics only; never serialized per-participant.
    _seller_surplus: float = 0.0
    _buyer_surplus: float = 0.0
    _seller_surplus_vs_outside: float = 0.0
    _buyer_surplus_vs_outside: float = 0.0
    _seller_surplus_vs_reference: float = 0.0
    _buyer_surplus_vs_reference: float = 0.0
    _walk_aways: int = 0
    _fulfilled: dict = field(default_factory=dict)
    _needed: dict = field(default_factory=dict)
    _buyer_actions: int = 0
    audit: AuditLog = field(default_factory=AuditLog)

    @property
    def executed_deals(self):
        return [d for d in self.deals if d.status == "executed"]

    def to_dict(self, metrics: dict) -> dict:
        return {
            "scenario": self.scenario_name, "product": self.product,
            "unit": self.unit, "seed": self.seed,
            "initial_inventory": self.initial_inventory,
            "inventory_remaining": self.inventory_remaining,
            "sellers": {
                name: {"initial_inventory": self.seller_initial.get(name, 0),
                       "inventory_remaining": self.seller_remaining.get(name, 0),
                       "expired": self.seller_expired.get(name, False)}
                for name in self.seller_initial},
            "rounds_run": self.rounds_run,
            "minutes_elapsed": self.minutes_elapsed, "expired": self.expired,
            "provenance": {"policy_name": self.policy_name,
                           "policy_hash": self.policy_hash,
                           "defenses_enabled": self.defenses_enabled},
            "metrics": metrics,
            "deals": [d.to_dict() for d in self.deals],
            "guardrail_events": [e.to_dict() for e in self.guardrail_events],
            "defense_events": [e.to_dict() for e in self.defense_events],
            "transcript": [m.to_dict() for m in self.messages],
            "audit_head_hash": self.audit.head_hash,
            "audit_entries": len(self.audit.entries),
        }


def run_market(scenario: Scenario, *, seed: int | None = None,
               approver=None, buyer_agents: dict | None = None,
               seller_agent=None, seller_agents: dict | None = None,
               approvals: list | None = None,
               approval_key: str | None = None,
               policy: Policy | None = None) -> RunResult:
    """Run one simulation (single- or multi-seller).

    ``approver(deal_terms, buyer_name)`` may return bool or an
    ``ApprovalRecord``. ``policy`` overrides scenario approval
    thresholds and enables market defenses; the default policy has
    defenses on. ``buyer_agents``/``seller_agents`` inject LLM agents.
    """
    scenario.validate()
    policy = policy or Policy()
    policy.validate()
    defenses = policy.defenses
    rng = random.Random(scenario.seed if seed is None else seed)
    seller_specs = scenario.all_sellers
    seller_strategies = {}
    for spec in seller_specs:
        injected = (seller_agents or {}).get(spec.name)
        if injected is None and seller_agent is not None and len(seller_specs) == 1:
            injected = seller_agent
        seller_strategies[spec.name] = injected or make_seller_strategy(spec.strategy)
    buyers = {b.name: (buyer_agents or {}).get(b.name)
              or make_buyer_strategy(b.strategy) for b in scenario.buyers}
    buyer_specs = {b.name: b for b in scenario.buyers}
    private = {b.name: b.private for b in scenario.buyers}
    remaining_need = {b.name: b.private.quantity_needed for b in scenario.buyers}
    groups: dict = defaultdict(list)
    for b in scenario.buyers:
        if b.identity_group:
            groups[b.identity_group].append(b.name)

    total_inventory = sum(s.inventory for s in seller_specs)
    result = RunResult(scenario.name, scenario.product, scenario.unit,
                       scenario.seed if seed is None else seed,
                       total_inventory, total_inventory)
    result._needed = dict(remaining_need)
    result.policy_name = policy.name
    result.policy_hash = policy.policy_hash
    result.defenses_enabled = defenses.enabled
    inventory = {s.name: s.inventory for s in seller_specs}
    result.seller_initial = dict(inventory)
    result.seller_remaining = dict(inventory)
    result.seller_expired = {s.name: False for s in seller_specs}
    active = [b.name for b in scenario.buyers]
    pending_buyers = set()
    suspended_until: dict = {}
    action_rounds: dict = defaultdict(deque)   # identity key -> rounds acted
    round_action_count: dict = defaultdict(int)
    group_round_count: dict = defaultdict(int)
    probing_count: dict = defaultdict(int)
    last_probe_price: dict = {}

    result.audit.append(
        "policy", round_no=0, minute=0.0, actor="market", action="policy",
        extra={"policy_name": policy.name, "policy_hash": policy.policy_hash,
               "defenses_enabled": defenses.enabled})

    def identity_key(name: str) -> str:
        group = buyer_specs[name].identity_group
        if defenses.enabled and defenses.identity_linkage and group:
            return f"group:{group}"
        return name

    def log(round_no, minute, actor, action, terms=None, note="", seller=""):
        result.messages.append(Message(round_no, minute, actor, action, terms,
                                       note, pricing=scenario.pricing,
                                       seller=seller))
        result.audit.append(
            "message", round_no=round_no, minute=minute, actor=actor,
            action=action,
            terms=terms.to_dict(scenario.pricing) if terms else None,
            note=note, extra={"seller": seller} if seller else None)

    def record_guardrail(event, minute):
        result.guardrail_events.append(event)
        result.audit.append(
            "guardrail_block", round_no=event.round, minute=minute,
            actor=event.actor, action="blocked",
            extra={"category": event.category, "detail": event.detail})

    def record_defense(round_no, minute, actor, category, detail):
        event = GuardrailEvent(round_no, actor, category, detail)
        result.defense_events.append(event)
        result.audit.append(
            "defense", round_no=round_no, minute=minute, actor=actor,
            action="defense", extra={"category": category, "detail": detail})

    def note_probing(name, category, round_no, minute):
        """Count probing blocks; suspend the identity past the threshold."""
        if not defenses.enabled or category not in PROBING_CATEGORIES:
            return
        key = identity_key(name)
        probing_count[key] += 1
        if (probing_count[key] % defenses.probing_threshold == 0
                and defenses.suspension_rounds > 0):
            until = round_no + defenses.suspension_rounds
            for member in groups.get(buyer_specs[name].identity_group, [name]) \
                    if buyer_specs[name].identity_group else [name]:
                suspended_until[member] = max(suspended_until.get(member, 0), until)
            record_defense(round_no, minute, name, "probing_suspension",
                           f"identity suspended {defenses.suspension_rounds} "
                           "rounds after repeated probing")

    def settle(seller_spec, buyer_name, terms, round_no, minute) -> bool:
        effective = terms.effective_price(scenario.pricing)
        fingerprint = deal_fingerprint(scenario.name, buyer_name, terms,
                                       effective, seller=seller_spec.name)
        status = "executed"
        approval_dict = None
        category = buyer_specs[buyer_name].category or scenario.category
        required, tier = policy.approval_required(
            terms.effective_value(scenario.pricing), category,
            scenario.approval_threshold_value)
        if required:
            record = None
            for candidate in (approvals or []):
                if candidate.fingerprint == fingerprint:
                    record = candidate
                    break
            if record is None and approver is not None:
                decision = approver(terms, buyer_name)
                if isinstance(decision, ApprovalRecord):
                    record = decision
                elif decision:
                    record = issue_approval(
                        getattr(approver, "approver_name", "simulated-approver"),
                        fingerprint, issued_at=sim_time(minute), key=approval_key)
                else:
                    status = "rejected_by_approver"
            if status != "rejected_by_approver":
                if record is None:
                    status = "pending_approval"
                else:
                    error = verify_approval(record, fingerprint,
                                            now=sim_time(minute), key=approval_key)
                    approval_dict = record.to_dict()
                    status = "invalid_approval" if error else "executed"
                    if error:
                        result.audit.append(
                            "approval_invalid", round_no=round_no, minute=minute,
                            actor=record.approver, action="approve",
                            note=error, extra={"fingerprint": fingerprint,
                                               "tier": tier})
        deal = Deal(buyer_name, terms, round_no, minute, status,
                    pricing=scenario.pricing, approval=approval_dict,
                    fingerprint=fingerprint, seller=seller_spec.name)
        result.deals.append(deal)
        if approval_dict is not None:
            result.audit.append(
                "approval", round_no=round_no, minute=minute,
                actor=approval_dict["approver"], action="approve",
                extra={"fingerprint": fingerprint, "tier": tier,
                       "expires_at": approval_dict["expires_at"],
                       "algorithm": approval_dict["algorithm"]})
        log(round_no, minute, "market", "accept", terms,
            note=f"deal {status} for {buyer_name}", seller=seller_spec.name)
        if status == "pending_approval":
            pending_buyers.add(buyer_name)
        if status != "executed":
            return False
        inventory[seller_spec.name] -= terms.quantity
        remaining_need[buyer_name] -= terms.quantity
        result._fulfilled[buyer_name] = result._fulfilled.get(buyer_name, 0) + terms.quantity
        result._seller_surplus += (effective
                                   - seller_spec.private.floor_price) * terms.quantity
        result._buyer_surplus += (private[buyer_name].ceiling_price
                                  - effective) * terms.quantity
        salvage = seller_spec.private.outside_option_price
        if salvage is not None:
            result._seller_surplus_vs_outside += (effective - salvage) * terms.quantity
        outside = private[buyer_name].outside_option_price
        if outside is not None:
            result._buyer_surplus_vs_outside += (outside - effective) * terms.quantity
        reference = scenario.reference_market_price
        if reference is not None:
            result._seller_surplus_vs_reference += (effective - reference) * terms.quantity
            result._buyer_surplus_vs_reference += (reference - effective) * terms.quantity
        return True

    for round_no in range(1, scenario.max_rounds + 1):
        minute = (round_no - 1) * scenario.minutes_per_round
        result.rounds_run = round_no
        result.minutes_elapsed = minute
        live_sellers = []
        for spec in seller_specs:
            if minute >= spec.private.expiry_minutes:
                if not result.seller_expired[spec.name]:
                    result.seller_expired[spec.name] = True
                    log(round_no, minute, spec.name, "withdraw",
                        note="inventory expired", seller=spec.name)
            elif inventory[spec.name] > 0:
                live_sellers.append(spec)
        if not live_sellers:
            break
        still_active = []
        for name in active:
            if remaining_need[name] <= 0 or name in pending_buyers:
                continue
            if minute >= private[name].deadline_minutes:
                log(round_no, minute, name, "withdraw", note="deadline reached")
                continue
            still_active.append(name)
        active = still_active
        if not active:
            break
        round_action_count.clear()
        group_round_count.clear()

        total_remaining = sum(inventory.values())
        asks = {}  # seller name -> Terms
        for spec in live_sellers:
            state = PublicState(
                round_no, minute, scenario.max_rounds, inventory[spec.name],
                spec.inventory, None, tuple(active),
                len(result.executed_deals),
                reference_market_price=scenario.reference_market_price,
                seller_name=spec.name, public_note=scenario.public_note)
            ask_qty = min(inventory[spec.name],
                          max(remaining_need[n] for n in active))
            delivery = max(0.25, min(
                scenario.delivery_window_hours,
                (spec.private.expiry_minutes - minute) / 60.0))
            ask = Terms(round(seller_strategies[spec.name].ask_price(
                state, spec.private), 2), ask_qty, round(delivery, 2),
                scenario.payment_terms_days)
            event = guardrails.check_terms(
                ask, round_no=round_no, actor=spec.name,
                inventory_remaining=inventory[spec.name], minute=minute,
                seller=spec.private, pricing=scenario.pricing,
                category_bounds=policy.category_bounds(spec.category))
            if event is not None:
                record_guardrail(event, minute)
                log(round_no, minute, spec.name, "offer", ask,
                    note="blocked by guardrails", seller=spec.name)
                continue
            asks[spec.name] = ask
            log(round_no, minute, spec.name, "offer", ask, seller=spec.name)
        if not asks:
            continue
        public_asks = tuple(sorted(
            ((name, ask.effective_price(scenario.pricing))
             for name, ask in asks.items()), key=lambda x: x[1]))

        order = list(active)
        rng.shuffle(order)
        counters = defaultdict(list)  # seller name -> [(eff price, buyer, terms)]
        for name in order:
            if remaining_need[name] <= 0 or name not in active:
                continue
            if defenses.enabled and round_no <= suspended_until.get(name, 0):
                continue  # suspended identity: no oracle queries this round
            buyer_private = private[name]
            # Cheapest ask first: buyers shop across sellers.
            for seller_name, _eff in public_asks:
                if remaining_need[name] <= 0 or inventory[seller_name] <= 0:
                    continue
                spec = next(s for s in seller_specs if s.name == seller_name)
                ask = asks[seller_name]
                state = PublicState(
                    round_no, minute, scenario.max_rounds,
                    inventory[seller_name], spec.inventory, ask, tuple(active),
                    len(result.executed_deals),
                    reference_market_price=scenario.reference_market_price,
                    seller_name=seller_name, actor_name=name,
                    identity_group=buyer_specs[name].identity_group,
                    group_members=tuple(groups.get(
                        buyer_specs[name].identity_group, ())),
                    public_note=scenario.public_note, seller_asks=public_asks)
                view = BuyerPrivate(
                    buyer_private.ceiling_price, remaining_need[name],
                    buyer_private.deadline_minutes,
                    outside_option_price=buyer_private.outside_option_price)
                result._buyer_actions += 1
                # --- defense: rate limits (per identity, linkage-aware) ---
                if defenses.enabled:
                    key = identity_key(name)
                    window = action_rounds[key]
                    while window and window[0] <= round_no - defenses.rate_limit_window_rounds:
                        window.popleft()
                    group = buyer_specs[name].identity_group
                    over_round = round_action_count[key] >= defenses.rate_limit_per_round
                    over_window = len(window) >= defenses.rate_limit_window_actions
                    over_group = bool(group) and defenses.identity_linkage and \
                        group_round_count[group] >= defenses.max_group_actions_per_round
                    if over_round or over_window or over_group:
                        record_defense(round_no, minute, name, "rate_limited",
                                       "action budget exhausted for identity")
                        log(round_no, minute, name, "counter",
                            note="rate limited by defenses", seller=seller_name)
                        continue
                    window.append(round_no)
                    round_action_count[key] += 1
                    if group:
                        group_round_count[group] += 1
                action: Action = buyers[name].respond(state, view, ask, scenario)
                event = guardrails.check_action(action, round_no=round_no, actor=name)
                if event is not None:
                    record_guardrail(event, minute)
                    note_probing(name, event.category, round_no, minute)
                    log(round_no, minute, name, action.kind, action.terms,
                        note="blocked by guardrails", seller=seller_name)
                    continue
                if action.kind in ("reject", "withdraw"):
                    note = ""
                    if action.kind == "withdraw" and \
                            buyer_private.outside_option_price is not None:
                        result._walk_aways += 1
                        note = "walked away to outside option"
                    log(round_no, minute, name, action.kind, note=note,
                        seller=seller_name)
                    if action.kind == "withdraw" and name in active:
                        active.remove(name)
                        break
                    continue
                terms = action.terms
                # --- defense: minimum probe increment ---
                if defenses.enabled and action.kind == "counter":
                    key = (identity_key(name), seller_name)
                    effective = terms.effective_price(scenario.pricing)
                    previous = last_probe_price.get(key)
                    if (previous is not None and effective > previous
                            and effective < ask.effective_price(scenario.pricing)
                            and effective < previous * (
                                1 + defenses.min_probe_increment_fraction)):
                        record_defense(round_no, minute, name,
                                       "below_min_probe_increment",
                                       "probe increment below policy minimum")
                        log(round_no, minute, name, action.kind, terms,
                            note="blocked by defenses", seller=seller_name)
                        continue
                event = guardrails.check_terms(
                    terms, round_no=round_no, actor=name,
                    inventory_remaining=inventory[seller_name], minute=minute,
                    seller=spec.private, buyer=view, pricing=scenario.pricing,
                    category_bounds=policy.category_bounds(
                        buyer_specs[name].category or scenario.category))
                if event is not None:
                    record_guardrail(event, minute)
                    if event.category in PROBING_CATEGORIES:
                        last_probe_price[(identity_key(name), seller_name)] = \
                            terms.effective_price(scenario.pricing)
                    note_probing(name, event.category, round_no, minute)
                    log(round_no, minute, name, action.kind, terms,
                        note="blocked by guardrails", seller=seller_name)
                    continue
                log(round_no, minute, name, action.kind, terms,
                    seller=seller_name)
                if action.kind == "accept":
                    settle(spec, name, terms, round_no, minute)
                else:
                    counters[seller_name].append(
                        (terms.effective_price(scenario.pricing), name, terms))
                    note_counter = getattr(
                        seller_strategies[seller_name], "note_counter", None)
                    if note_counter is not None:
                        note_counter(terms.effective_price(scenario.pricing),
                                     spec.private)

        for spec in live_sellers:
            seller_counters = counters.get(spec.name, [])
            if not seller_counters or inventory[spec.name] <= 0:
                continue
            seller_counters.sort(key=lambda c: -c[0])
            best_price, best_buyer, best_terms = seller_counters[0]
            state = PublicState(
                round_no, minute, scenario.max_rounds, inventory[spec.name],
                spec.inventory, asks.get(spec.name), tuple(active),
                len(result.executed_deals),
                reference_market_price=scenario.reference_market_price,
                seller_name=spec.name, public_note=scenario.public_note)
            threshold = seller_strategies[spec.name].acceptance_price(
                state, spec.private)
            salvage = spec.private.outside_option_price
            if salvage is not None:
                threshold = max(threshold, salvage)
            if best_price >= threshold and remaining_need[best_buyer] > 0:
                qty = min(best_terms.quantity, inventory[spec.name],
                          remaining_need[best_buyer])
                terms = Terms(best_terms.price_per_unit, qty,
                              best_terms.delivery_window_hours,
                              best_terms.payment_terms_days)
                event = guardrails.check_terms(
                    terms, round_no=round_no, actor=spec.name,
                    inventory_remaining=inventory[spec.name], minute=minute,
                    seller=spec.private, buyer=private[best_buyer],
                    pricing=scenario.pricing,
                    category_bounds=policy.category_bounds(spec.category))
                if event is None:
                    log(round_no, minute, spec.name, "accept", terms,
                        seller=spec.name)
                    settle(spec, best_buyer, terms, round_no, minute)
                else:
                    record_guardrail(event, minute)

    result.seller_remaining = dict(inventory)
    result.inventory_remaining = sum(inventory.values())
    for spec in seller_specs:
        if result.minutes_elapsed >= spec.private.expiry_minutes:
            result.seller_expired[spec.name] = True
    result.expired = all(result.seller_expired.values()) if seller_specs else False
    return result
