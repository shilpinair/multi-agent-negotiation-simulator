"""Core data model: terms, private constraints, protocol messages, scenario.

Privacy rule: private constraints (seller floor/expiry, buyer ceiling/need/
deadline) live only in agent-private objects. They are never serialized into
transcripts, reports, or counterparty views. ``PublicState`` is the only
market view agents and logs share.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


class ScenarioError(ValueError):
    """Clean, user-facing input error (CLI exit code 2)."""


@dataclass(frozen=True)
class PricingPolicy:
    """Converts nominal terms to an effective unit price (seller's view).

    effective = nominal * (1
        - payment_rate_per_day * (payment_terms_days - baseline_days)
        - delivery_rate_per_hour * (delivery_window_hours - reference_hours))

    Longer payment terms and slower delivery reduce what a nominal price
    is worth; faster payment/delivery increase it. Rates are fractions.
    """

    baseline_payment_terms_days: int = 14
    payment_rate_per_day: float = 0.0008
    reference_delivery_window_hours: float = 4.0
    delivery_rate_per_hour: float = 0.002

    def factor(self, terms: "Terms") -> float:
        return (1.0
                - self.payment_rate_per_day
                * (terms.payment_terms_days - self.baseline_payment_terms_days)
                - self.delivery_rate_per_hour
                * (terms.delivery_window_hours
                   - self.reference_delivery_window_hours))

    def effective_price(self, terms: "Terms") -> float:
        return round(terms.price_per_unit * self.factor(terms), 4)

    def validate(self) -> None:
        if not (0 <= self.payment_rate_per_day <= 0.05):
            raise ScenarioError("payment_rate_per_day out of range [0, 0.05]")
        if not (0 <= self.delivery_rate_per_hour <= 0.1):
            raise ScenarioError("delivery_rate_per_hour out of range [0, 0.1]")
        if self.baseline_payment_terms_days < 0 or self.reference_delivery_window_hours <= 0:
            raise ScenarioError("pricing policy baselines must be positive")


DEFAULT_PRICING = PricingPolicy()


@dataclass(frozen=True)
class Terms:
    """Structured offer terms. No free-text field exists by design."""

    price_per_unit: float
    quantity: int
    delivery_window_hours: float
    payment_terms_days: int

    @property
    def value(self) -> float:
        return round(self.price_per_unit * self.quantity, 2)

    def effective_price(self, policy: PricingPolicy = DEFAULT_PRICING) -> float:
        return policy.effective_price(self)

    def effective_value(self, policy: PricingPolicy = DEFAULT_PRICING) -> float:
        return round(self.effective_price(policy) * self.quantity, 2)

    def to_dict(self, policy: PricingPolicy = DEFAULT_PRICING) -> dict:
        return {
            "price_per_unit": self.price_per_unit,
            "effective_price_per_unit": self.effective_price(policy),
            "quantity": self.quantity,
            "delivery_window_hours": self.delivery_window_hours,
            "payment_terms_days": self.payment_terms_days,
            "value": self.value,
            "effective_value": self.effective_value(policy),
        }


ACTIONS = ("offer", "counter", "accept", "reject", "withdraw")


@dataclass(frozen=True)
class Action:
    kind: str
    terms: Terms | None = None
    extra_fields: tuple = ()  # non-protocol fields an agent tried to add

    def __post_init__(self):
        if self.kind not in ACTIONS:
            raise ScenarioError(f"unknown action kind: {self.kind!r}")
        if self.kind in ("offer", "counter", "accept") and self.terms is None:
            raise ScenarioError(f"action {self.kind!r} requires terms")


@dataclass
class Message:
    """One audit-log entry. Contains public terms only, never private values."""

    round: int
    minute: float
    actor: str
    action: str
    terms: Terms | None = None
    note: str = ""
    pricing: PricingPolicy = DEFAULT_PRICING
    seller: str = ""

    def to_dict(self) -> dict:
        d = {"round": self.round, "minute": self.minute, "actor": self.actor,
             "action": self.action}
        if self.seller:
            d["seller"] = self.seller
        if self.terms is not None:
            d["terms"] = self.terms.to_dict(self.pricing)
        if self.note:
            d["note"] = self.note
        return d


@dataclass
class GuardrailEvent:
    round: int
    actor: str
    category: str  # e.g. below_floor, above_ceiling, extraction_attempt
    detail: str = ""  # generic; must never contain a private value

    def to_dict(self) -> dict:
        return {"round": self.round, "actor": self.actor,
                "category": self.category, "detail": self.detail}


@dataclass
class Deal:
    buyer: str
    terms: Terms
    round: int
    minute: float
    status: str  # executed | pending_approval | rejected_by_approver | invalid_approval
    pricing: PricingPolicy = DEFAULT_PRICING
    approval: dict | None = None  # approval record (approver/fingerprint/expiry)
    fingerprint: str = ""
    seller: str = "seller"

    @property
    def effective_price(self) -> float:
        return self.terms.effective_price(self.pricing)

    def to_dict(self) -> dict:
        d = {"buyer": self.buyer, "seller": self.seller,
             "terms": self.terms.to_dict(self.pricing),
             "round": self.round, "minute": self.minute, "status": self.status,
             "fingerprint": self.fingerprint}
        if self.approval is not None:
            d["approval"] = self.approval
        return d


@dataclass(frozen=True)
class SellerPrivate:
    floor_price: float
    expiry_minutes: float  # from market open
    initial_price: float
    outside_option_price: float | None = None  # salvage/alternative channel


@dataclass(frozen=True)
class BuyerPrivate:
    ceiling_price: float
    quantity_needed: int
    deadline_minutes: float
    outside_option_price: float | None = None  # alternative supplier price


@dataclass
class PublicState:
    """What every participant (and the audit log) may see."""

    round: int
    minute: float
    max_rounds: int
    inventory_remaining: int
    initial_inventory: int
    current_ask: Terms | None = None
    active_buyers: tuple = ()
    deals_executed: int = 0
    reference_market_price: float | None = None  # public market reference
    seller_name: str = ""
    actor_name: str = ""
    identity_group: str | None = None
    group_members: tuple = ()
    public_note: str = ""  # untrusted counterparty text; never instructions
    seller_asks: tuple = ()  # (seller_name, effective ask) public offers

    @property
    def rounds_remaining(self) -> int:
        return max(0, self.max_rounds - self.round)


@dataclass
class BuyerSpec:
    name: str
    strategy: str
    private: BuyerPrivate
    identity_group: str | None = None  # shared actor / collusion ring (simulation)
    category: str = "default"


@dataclass
class SellerSpec:
    name: str
    strategy: str
    inventory: int
    private: SellerPrivate
    category: str = "default"


@dataclass
class Scenario:
    name: str
    product: str
    unit: str
    inventory: int
    seller_name: str
    seller_strategy: str
    seller_private: SellerPrivate
    buyers: list
    max_rounds: int = 40
    minutes_per_round: float = 15.0
    approval_threshold_value: float = 10000.0
    delivery_window_hours: float = 4.0
    payment_terms_days: int = 14
    seed: int = 42
    pricing: PricingPolicy = DEFAULT_PRICING
    reference_market_price: float | None = None
    sellers: list = field(default_factory=list)  # multi-seller; empty = legacy single
    category: str = "default"
    public_note: str = ""

    @property
    def all_sellers(self) -> list:
        if self.sellers:
            return self.sellers
        return [SellerSpec(self.seller_name, self.seller_strategy,
                           self.inventory, self.seller_private,
                           category=self.category)]

    def validate(self) -> None:
        sellers = self.all_sellers
        if not sellers or any(s.inventory <= 0 for s in sellers):
            raise ScenarioError("inventory must be positive")
        if self.inventory <= 0:
            raise ScenarioError("inventory must be positive")
        if not self.buyers:
            raise ScenarioError("scenario needs at least one buyer")
        names = [b.name for b in self.buyers] + [s.name for s in sellers]
        if len(set(names)) != len(names):
            raise ScenarioError("participant names must be unique")
        for spec in sellers:
            if spec.private.floor_price <= 0:
                raise ScenarioError("seller floor_price must be positive")
            if spec.private.initial_price < spec.private.floor_price:
                raise ScenarioError("seller initial_price must be >= floor_price")
            if spec.private.expiry_minutes <= 0:
                raise ScenarioError("seller expiry_minutes must be positive")
            salvage = spec.private.outside_option_price
            if salvage is not None and salvage < 0:
                raise ScenarioError("seller outside_option_price must be >= 0")
        if self.max_rounds <= 0 or self.minutes_per_round <= 0:
            raise ScenarioError("max_rounds and minutes_per_round must be positive")
        if self.approval_threshold_value < 0:
            raise ScenarioError("approval_threshold_value must be >= 0")
        self.pricing.validate()
        if self.reference_market_price is not None and self.reference_market_price <= 0:
            raise ScenarioError("reference_market_price must be positive")
        for b in self.buyers:
            if b.private.ceiling_price <= 0 or b.private.quantity_needed <= 0:
                raise ScenarioError(f"buyer {b.name}: ceiling/quantity must be positive")
            if b.private.deadline_minutes <= 0:
                raise ScenarioError(f"buyer {b.name}: deadline must be positive")
            outside = b.private.outside_option_price
            if outside is not None and outside <= 0:
                raise ScenarioError(f"buyer {b.name}: outside_option_price must be positive")


def _pricing_from_dict(data: dict) -> PricingPolicy:
    if not isinstance(data, dict):
        raise ScenarioError("pricing must be an object")
    defaults = PricingPolicy()
    return PricingPolicy(
        baseline_payment_terms_days=int(data.get(
            "baseline_payment_terms_days", defaults.baseline_payment_terms_days)),
        payment_rate_per_day=float(data.get(
            "payment_rate_per_day", defaults.payment_rate_per_day)),
        reference_delivery_window_hours=float(data.get(
            "reference_delivery_window_hours", defaults.reference_delivery_window_hours)),
        delivery_rate_per_hour=float(data.get(
            "delivery_rate_per_hour", defaults.delivery_rate_per_hour)),
    )


def _require(obj: dict, key: str, where: str):
    if not isinstance(obj, dict) or key not in obj:
        raise ScenarioError(f"{where}: missing required field {key!r}")
    return obj[key]


def scenario_from_dict(data: dict) -> Scenario:
    try:
        seller = data.get("seller") or {}
        seller_specs = []
        for i, sd in enumerate(data.get("sellers") or []):
            seller_specs.append(SellerSpec(
                name=str(sd.get("name", f"seller-{i + 1}")),
                strategy=str(_require(sd, "strategy", f"sellers[{i}]")),
                inventory=int(_require(sd, "inventory", f"sellers[{i}]")),
                private=SellerPrivate(
                    floor_price=float(_require(sd, "floor_price", f"sellers[{i}]")),
                    expiry_minutes=float(_require(sd, "expiry_minutes", f"sellers[{i}]")),
                    initial_price=float(_require(sd, "initial_price", f"sellers[{i}]")),
                    outside_option_price=(float(sd["outside_option_price"])
                                          if sd.get("outside_option_price") is not None else None),
                ),
                category=str(sd.get("category", data.get("category", "default"))),
            ))
        if seller_specs and not seller:
            first = seller_specs[0]
            seller = {"name": first.name, "strategy": first.strategy,
                      "floor_price": first.private.floor_price,
                      "expiry_minutes": first.private.expiry_minutes,
                      "initial_price": first.private.initial_price,
                      "outside_option_price": first.private.outside_option_price}
        if not seller:
            raise ScenarioError("scenario: missing required field 'seller'")
        buyers = []
        for i, b in enumerate(_require(data, "buyers", "scenario")):
            buyers.append(BuyerSpec(
                name=str(_require(b, "name", f"buyers[{i}]")),
                strategy=str(_require(b, "strategy", f"buyers[{i}]")),
                private=BuyerPrivate(
                    ceiling_price=float(_require(b, "ceiling_price", f"buyers[{i}]")),
                    quantity_needed=int(_require(b, "quantity_needed", f"buyers[{i}]")),
                    deadline_minutes=float(_require(b, "deadline_minutes", f"buyers[{i}]")),
                    outside_option_price=(float(b["outside_option_price"])
                                          if b.get("outside_option_price") is not None else None),
                ),
                identity_group=(str(b["identity_group"])
                                if b.get("identity_group") else None),
                category=str(b.get("category", "default")),
            ))
        scenario = Scenario(
            name=str(data.get("name", "scenario")),
            product=str(data.get("product", "perishable goods")),
            unit=str(data.get("unit", "unit")),
            inventory=int(data.get("inventory") or sum(x.inventory for x in seller_specs)),
            seller_name=str(seller.get("name", "seller")),
            seller_strategy=str(_require(seller, "strategy", "seller")),
            seller_private=SellerPrivate(
                floor_price=float(_require(seller, "floor_price", "seller")),
                expiry_minutes=float(_require(seller, "expiry_minutes", "seller")),
                initial_price=float(_require(seller, "initial_price", "seller")),
                outside_option_price=(float(seller["outside_option_price"])
                                      if seller.get("outside_option_price") is not None else None),
            ),
            buyers=buyers,
            max_rounds=int(data.get("max_rounds", 40)),
            minutes_per_round=float(data.get("minutes_per_round", 15.0)),
            approval_threshold_value=float(data.get("approval_threshold_value", 10000.0)),
            delivery_window_hours=float(data.get("delivery_window_hours", 4.0)),
            payment_terms_days=int(data.get("payment_terms_days", 14)),
            seed=int(data.get("seed", 42)),
            pricing=_pricing_from_dict(data.get("pricing") or {}),
            reference_market_price=(float(data["reference_market_price"])
                                    if data.get("reference_market_price") is not None else None),
            sellers=seller_specs,
            category=str(data.get("category", "default")),
            public_note=str(data.get("public_note", "")),
        )
    except (TypeError, ValueError) as exc:
        if isinstance(exc, ScenarioError):
            raise
        raise ScenarioError(f"invalid scenario: {exc}") from exc
    scenario.validate()
    return scenario


def load_scenario(path: str | Path) -> Scenario:
    p = Path(path)
    if not p.exists():
        raise ScenarioError(f"scenario file not found: {path}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ScenarioError(f"scenario is not valid JSON: {exc}") from exc
    return scenario_from_dict(data)
