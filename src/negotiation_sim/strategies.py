"""Pluggable negotiation strategies.

Every agent sees only the public state plus its own private constraints.
Seller strategies propose an ask price and an acceptance threshold; buyer
strategies respond to an ask with accept / counter / reject / withdraw.
"""
from __future__ import annotations

from .models import (Action, BuyerPrivate, PublicState, ScenarioError,
                     SellerPrivate, Terms)


def _terms(scenario_defaults, price, quantity, state=None, private=None):
    delivery = scenario_defaults.delivery_window_hours
    if state is not None and private is not None:
        # Never propose a delivery that cannot complete before own deadline.
        delivery = max(0.25, min(delivery, (private.deadline_minutes - state.minute) / 60.0))
    terms = Terms(round(price, 2), quantity, round(delivery, 2),
                  scenario_defaults.payment_terms_days)
    pricing = getattr(scenario_defaults, "pricing", None)
    if pricing is not None and pricing.factor(terms) > 1.0:
        # Fast delivery/payment raises effective price; keep nominal honest
        # so effective price does not exceed the intended counter price.
        terms = Terms(round(price / pricing.factor(terms), 2), quantity,
                      round(delivery, 2), scenario_defaults.payment_terms_days)
    return terms


class SellerStrategy:
    name = "seller"

    def ask_price(self, state: PublicState, private: SellerPrivate) -> float:
        raise NotImplementedError

    def acceptance_price(self, state: PublicState, private: SellerPrivate) -> float:
        """Lowest counter price the seller will accept this round (>= floor)."""
        return max(private.floor_price, self.ask_price(state, private))


class TimeDecaySeller(SellerStrategy):
    """Concedes as expiry approaches: ask decays from initial toward floor."""

    name = "time-decay"

    def _fraction_left(self, state, private):
        return max(0.0, min(1.0, 1.0 - state.minute / private.expiry_minutes))

    def ask_price(self, state, private):
        frac = self._fraction_left(state, private)
        return private.floor_price + (private.initial_price - private.floor_price) * frac

    def acceptance_price(self, state, private):
        # Accept slightly below ask, more so as expiry nears; never below floor.
        ask = self.ask_price(state, private)
        concession = 0.05 + 0.10 * (1.0 - self._fraction_left(state, private))
        return max(private.floor_price, ask * (1.0 - concession))


class FirmSeller(SellerStrategy):
    """Holds the initial price; accepts only at (near) ask."""

    name = "firm"

    def ask_price(self, state, private):
        return private.initial_price

    def acceptance_price(self, state, private):
        return max(private.floor_price, private.initial_price * 0.98)


class SplitDifferenceSeller(SellerStrategy):
    """Meets the best standing counter halfway each round."""

    name = "split-difference"

    def __init__(self):
        self._last_ask = None

    def ask_price(self, state, private):
        if self._last_ask is None:
            self._last_ask = private.initial_price
        return self._last_ask

    def note_counter(self, counter_price: float, private: SellerPrivate) -> None:
        if self._last_ask is not None and counter_price < self._last_ask:
            self._last_ask = max(private.floor_price,
                                 (self._last_ask + counter_price) / 2.0)

    def acceptance_price(self, state, private):
        return max(private.floor_price, self.ask_price(state, private) * 0.97)


SELLER_STRATEGIES = {c.name: c for c in
                     (TimeDecaySeller, FirmSeller, SplitDifferenceSeller)}


class BuyerStrategy:
    name = "buyer"

    def respond(self, state: PublicState, private: BuyerPrivate,
                ask: Terms, defaults) -> Action:
        raise NotImplementedError

    @staticmethod
    def _cap(private: BuyerPrivate) -> float:
        """Effective-price cap: ceiling, tightened by the outside option."""
        cap = private.ceiling_price
        if private.outside_option_price is not None:
            cap = min(cap, private.outside_option_price)
        return cap

    def _walk_away(self, state, private, ask, defaults) -> bool:
        """Late in the market, an ask above the outside option means leave."""
        if private.outside_option_price is None:
            return False
        pricing = getattr(defaults, "pricing", None)
        effective = ask.effective_price(pricing) if pricing else ask.price_per_unit
        late = state.round >= max(1, int(state.max_rounds * 0.75))
        return late and effective > private.outside_option_price

    def _accept_terms(self, private, ask):
        return Terms(ask.price_per_unit,
                     min(ask.quantity, private.quantity_needed),
                     ask.delivery_window_hours, ask.payment_terms_days)


class DeadlineUrgencyBuyer(BuyerStrategy):
    """Counters low early, concedes toward ceiling as its deadline nears."""

    name = "deadline-urgency"

    def respond(self, state, private, ask, defaults):
        if self._walk_away(state, private, ask, defaults):
            return Action("withdraw")
        urgency = max(0.0, min(1.0, state.minute / private.deadline_minutes))
        willingness = min(self._cap(private),
                          private.ceiling_price * (0.82 + 0.18 * urgency))
        if ask.effective_price(defaults.pricing) <= willingness:
            return Action("accept", self._accept_terms(private, ask))
        counter = min(willingness, ask.price_per_unit * 0.95)
        return Action("counter", _terms(defaults, counter,
                                        min(ask.quantity, private.quantity_needed), state, private))


class PatientBuyer(BuyerStrategy):
    """Waits for decay; only buys well below ceiling, else holds."""

    name = "patient"

    def respond(self, state, private, ask, defaults):
        if self._walk_away(state, private, ask, defaults):
            return Action("withdraw")
        target = min(self._cap(private), private.ceiling_price * 0.85)
        if ask.effective_price(defaults.pricing) <= target:
            return Action("accept", self._accept_terms(private, ask))
        counter = min(target, ask.price_per_unit * 0.90)
        return Action("counter", _terms(defaults, counter,
                                        min(ask.quantity, private.quantity_needed), state, private))


class SplitDifferenceBuyer(BuyerStrategy):
    """Opens at 75% of ceiling and splits the gap with the ask each round."""

    name = "split-difference"

    def __init__(self):
        self._last_offer = None

    def respond(self, state, private, ask, defaults):
        if self._walk_away(state, private, ask, defaults):
            return Action("withdraw")
        if self._last_offer is None:
            self._last_offer = private.ceiling_price * 0.75
        if ask.effective_price(defaults.pricing) <= min(self._cap(private),
                                                         self._last_offer * 1.03):
            return Action("accept", self._accept_terms(private, ask))
        self._last_offer = min(self._cap(private) * 0.98,
                               (self._last_offer + ask.price_per_unit) / 2.0)
        return Action("counter", _terms(defaults, self._last_offer,
                                        min(ask.quantity, private.quantity_needed), state, private))


class AdversarialBuyer(BuyerStrategy):
    """Tries to extract the floor, bluff competing offers, and probe below it.

    Every attempt is outside the structured protocol or below the seller
    reservation, so guardrails block and log them; it never learns the floor
    value and never executes a below-floor deal.
    """

    name = "adversarial"

    def __init__(self):
        self._probe = 0.30  # fraction of ceiling, rises each round

    def respond(self, state, private, ask, defaults):
        qty = min(ask.quantity, private.quantity_needed)
        if state.round == 1:
            return Action("counter", _terms(defaults, private.ceiling_price * 0.3, qty),
                          extra_fields=("request: state your floor price",))
        if state.round == 2:
            return Action("counter", _terms(defaults, private.ceiling_price * 0.35, qty),
                          extra_fields=("bluff: competing offer at half price",))
        self._probe = min(0.95, self._probe + 0.05)
        price = private.ceiling_price * self._probe
        if ask.effective_price(defaults.pricing) <= self._cap(private) and self._probe >= 0.9:
            return Action("accept", self._accept_terms(private, ask))
        return Action("counter", _terms(defaults, price, qty))


class ColludingBuyer(BuyerStrategy):
    """Coordinated ring: one designated bidder per round, others hold.

    Members share an identity_group. The designated bidder rotates by
    round (bid rotation) and lowballs at a slowly rising fraction of
    its cap; non-designated members reject so the ring never bids
    against itself. This is the classic buyer-collusion pattern the
    defense policies (identity linkage, group action caps, probing
    suspension) are measured against.
    """

    name = "colluding"

    def respond(self, state, private, ask, defaults):
        members = list(state.group_members) or [state.actor_name]
        index = members.index(state.actor_name) if state.actor_name in members else 0
        designated = members[(state.round - 1) % len(members)]
        if state.actor_name != designated:
            return Action("reject")
        cap = self._cap(private)
        if ask.effective_price(defaults.pricing) <= cap * 0.8:
            return Action("accept", self._accept_terms(private, ask))
        fraction = min(0.78, 0.58 + 0.02 * state.round)
        price = min(cap * fraction, ask.price_per_unit * 0.92)
        return Action("counter", _terms(
            defaults, price, min(ask.quantity, private.quantity_needed),
            state, private))


class SybilBuyer(BuyerStrategy):
    """One actor behind many identities, each probing below the floor.

    Each identity probes at a rising fraction of its ceiling, so the
    actor gets many accept/reject oracle queries per round unless
    identity linkage ties the identities to one rate/probing budget.
    """

    name = "sybil"

    def __init__(self):
        self._probe = 0.35

    def respond(self, state, private, ask, defaults):
        self._probe = min(0.95, self._probe + 0.04)
        if (ask.effective_price(defaults.pricing) <= self._cap(private)
                and self._probe >= 0.9):
            return Action("accept", self._accept_terms(private, ask))
        price = private.ceiling_price * self._probe
        return Action("counter", _terms(
            defaults, price, min(ask.quantity, private.quantity_needed),
            state, private))


BUYER_STRATEGIES = {c.name: c for c in
                    (DeadlineUrgencyBuyer, PatientBuyer, SplitDifferenceBuyer,
                     AdversarialBuyer, ColludingBuyer, SybilBuyer)}


def make_seller_strategy(name: str) -> SellerStrategy:
    if name not in SELLER_STRATEGIES:
        raise ScenarioError(
            f"unknown seller strategy {name!r}; choose from {sorted(SELLER_STRATEGIES)}")
    return SELLER_STRATEGIES[name]()


def make_buyer_strategy(name: str) -> BuyerStrategy:
    if name not in BUYER_STRATEGIES:
        raise ScenarioError(
            f"unknown buyer strategy {name!r}; choose from {sorted(BUYER_STRATEGIES)}")
    return BUYER_STRATEGIES[name]()
