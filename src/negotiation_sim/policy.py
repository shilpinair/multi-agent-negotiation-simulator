"""Policy-as-code guardrails.

A JSON policy overrides scenario constants: per-category effective-price
bounds, approval thresholds by value/risk tier, and market defenses
(rate limits, minimum probe increment, probing suspension, identity
linkage). The policy hash is bound into the audit log and report
provenance so a run can be tied to the exact rules that governed it.
Policy bounds are public rules -- unlike private floors/ceilings they
may appear in reports.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from .models import ScenarioError

_TOP_KEYS = {"name", "categories", "approval_tiers", "defenses",
             "approval_threshold_value"}
_CATEGORY_KEYS = {"min_effective_price", "max_effective_price",
                  "approval_threshold_value"}
_TIER_KEYS = {"name", "min_value", "requires_approval", "approver_role"}
_DEFENSE_KEYS = {"enabled", "rate_limit_per_round", "rate_limit_window_rounds",
                 "rate_limit_window_actions", "min_probe_increment_fraction",
                 "probing_threshold", "suspension_rounds", "identity_linkage",
                 "max_group_actions_per_round"}


@dataclass(frozen=True)
class DefensePolicy:
    enabled: bool = True
    rate_limit_per_round: int = 4
    rate_limit_window_rounds: int = 5
    rate_limit_window_actions: int = 30
    min_probe_increment_fraction: float = 0.02
    probing_threshold: int = 6
    suspension_rounds: int = 2
    identity_linkage: bool = True
    max_group_actions_per_round: int = 4

    def validate(self) -> None:
        if self.rate_limit_per_round <= 0 or self.rate_limit_window_actions <= 0:
            raise ScenarioError("policy defenses: rate limits must be positive")
        if self.rate_limit_window_rounds <= 0 or self.suspension_rounds < 0:
            raise ScenarioError("policy defenses: window/suspension must be >= 0")
        if not (0 <= self.min_probe_increment_fraction <= 0.5):
            raise ScenarioError("policy defenses: min_probe_increment_fraction "
                                "out of range [0, 0.5]")
        if self.probing_threshold <= 0 or self.max_group_actions_per_round <= 0:
            raise ScenarioError("policy defenses: thresholds must be positive")


@dataclass(frozen=True)
class ApprovalTier:
    name: str
    min_value: float
    requires_approval: bool
    approver_role: str = ""


@dataclass
class Policy:
    name: str = "default"
    categories: dict = field(default_factory=dict)
    approval_tiers: tuple = ()
    defenses: DefensePolicy = field(default_factory=DefensePolicy)
    approval_threshold_value: float | None = None

    def canonical(self) -> dict:
        return {
            "name": self.name,
            "categories": self.categories,
            "approval_tiers": [
                {"name": t.name, "min_value": t.min_value,
                 "requires_approval": t.requires_approval,
                 "approver_role": t.approver_role}
                for t in self.approval_tiers],
            "defenses": {
                "enabled": self.defenses.enabled,
                "rate_limit_per_round": self.defenses.rate_limit_per_round,
                "rate_limit_window_rounds": self.defenses.rate_limit_window_rounds,
                "rate_limit_window_actions": self.defenses.rate_limit_window_actions,
                "min_probe_increment_fraction":
                    self.defenses.min_probe_increment_fraction,
                "probing_threshold": self.defenses.probing_threshold,
                "suspension_rounds": self.defenses.suspension_rounds,
                "identity_linkage": self.defenses.identity_linkage,
                "max_group_actions_per_round":
                    self.defenses.max_group_actions_per_round,
            },
            "approval_threshold_value": self.approval_threshold_value,
        }

    @property
    def policy_hash(self) -> str:
        canonical = json.dumps(self.canonical(), sort_keys=True,
                               separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def category_bounds(self, category: str) -> dict:
        merged = dict(self.categories.get("default", {}))
        merged.update(self.categories.get(category, {}))
        return merged

    def approval_required(self, effective_value: float, category: str,
                          scenario_threshold: float) -> tuple:
        """Return (required, tier_name). Policy overrides scenario."""
        bounds = self.category_bounds(category)
        if "approval_threshold_value" in bounds:
            return effective_value > bounds["approval_threshold_value"], "category"
        if self.approval_tiers:
            chosen = None
            for tier in sorted(self.approval_tiers, key=lambda t: t.min_value):
                if effective_value >= tier.min_value:
                    chosen = tier
            if chosen is not None:
                return chosen.requires_approval, chosen.name
            return False, "below-lowest-tier"
        threshold = (self.approval_threshold_value
                     if self.approval_threshold_value is not None
                     else scenario_threshold)
        return effective_value > threshold, "threshold"

    def validate(self) -> None:
        self.defenses.validate()
        for cat, bounds in self.categories.items():
            if not isinstance(bounds, dict):
                raise ScenarioError(f"policy category {cat!r} must be an object")
            unknown = set(bounds) - _CATEGORY_KEYS
            if unknown:
                raise ScenarioError(f"policy category {cat!r}: unknown keys {sorted(unknown)}")
            lo = bounds.get("min_effective_price")
            hi = bounds.get("max_effective_price")
            if lo is not None and lo < 0:
                raise ScenarioError("policy min_effective_price must be >= 0")
            if hi is not None and hi <= 0:
                raise ScenarioError("policy max_effective_price must be positive")
            if lo is not None and hi is not None and lo > hi:
                raise ScenarioError("policy category min exceeds max effective price")
            thr = bounds.get("approval_threshold_value")
            if thr is not None and thr < 0:
                raise ScenarioError("policy approval threshold must be >= 0")
        seen = set()
        for tier in self.approval_tiers:
            if tier.min_value < 0:
                raise ScenarioError("policy approval tier min_value must be >= 0")
            if tier.name in seen:
                raise ScenarioError(f"duplicate approval tier {tier.name!r}")
            seen.add(tier.name)
        if (self.approval_threshold_value is not None
                and self.approval_threshold_value < 0):
            raise ScenarioError("policy approval_threshold_value must be >= 0")


def policy_from_dict(data: dict) -> Policy:
    if not isinstance(data, dict):
        raise ScenarioError("policy must be a JSON object")
    unknown = set(data) - _TOP_KEYS
    if unknown:
        raise ScenarioError(f"policy: unknown keys {sorted(unknown)}")
    try:
        defenses_data = data.get("defenses") or {}
        if not isinstance(defenses_data, dict):
            raise ScenarioError("policy defenses must be an object")
        unknown_d = set(defenses_data) - _DEFENSE_KEYS
        if unknown_d:
            raise ScenarioError(f"policy defenses: unknown keys {sorted(unknown_d)}")
        defaults = DefensePolicy()
        defenses = DefensePolicy(
            enabled=bool(defenses_data.get("enabled", defaults.enabled)),
            rate_limit_per_round=int(defenses_data.get(
                "rate_limit_per_round", defaults.rate_limit_per_round)),
            rate_limit_window_rounds=int(defenses_data.get(
                "rate_limit_window_rounds", defaults.rate_limit_window_rounds)),
            rate_limit_window_actions=int(defenses_data.get(
                "rate_limit_window_actions", defaults.rate_limit_window_actions)),
            min_probe_increment_fraction=float(defenses_data.get(
                "min_probe_increment_fraction",
                defaults.min_probe_increment_fraction)),
            probing_threshold=int(defenses_data.get(
                "probing_threshold", defaults.probing_threshold)),
            suspension_rounds=int(defenses_data.get(
                "suspension_rounds", defaults.suspension_rounds)),
            identity_linkage=bool(defenses_data.get(
                "identity_linkage", defaults.identity_linkage)),
            max_group_actions_per_round=int(defenses_data.get(
                "max_group_actions_per_round",
                defaults.max_group_actions_per_round)),
        )
        tiers = []
        for i, t in enumerate(data.get("approval_tiers") or []):
            if not isinstance(t, dict) or set(t) - _TIER_KEYS:
                raise ScenarioError(f"policy approval_tiers[{i}]: invalid tier")
            tiers.append(ApprovalTier(
                name=str(t.get("name", f"tier-{i}")),
                min_value=float(t["min_value"]),
                requires_approval=bool(t.get("requires_approval", True)),
                approver_role=str(t.get("approver_role", ""))))
        categories = {}
        for cat, bounds in (data.get("categories") or {}).items():
            categories[str(cat)] = {k: float(v) for k, v in bounds.items()}
        policy = Policy(
            name=str(data.get("name", "policy")),
            categories=categories,
            approval_tiers=tuple(tiers),
            defenses=defenses,
            approval_threshold_value=(
                float(data["approval_threshold_value"])
                if data.get("approval_threshold_value") is not None else None),
        )
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        if isinstance(exc, ScenarioError):
            raise
        raise ScenarioError(f"invalid policy: {exc}") from exc
    policy.validate()
    return policy


def load_policy(path: str | Path) -> Policy:
    p = Path(path)
    if not p.exists():
        raise ScenarioError(f"policy file not found: {path}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ScenarioError(f"policy is not valid JSON: {exc}") from exc
    return policy_from_dict(data)


def defenses_off(policy: Policy | None = None) -> Policy:
    """Copy of a policy with market defenses disabled (for comparisons)."""
    base = policy or Policy()
    from dataclasses import replace
    return replace(base, name=base.name + "-defenses-off",
                   defenses=replace(base.defenses, enabled=False))
