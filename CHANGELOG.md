# Changelog

## 0.3.0 — 2026-12-31

P1 from the Distinguished Engineer review: multi-seller markets
(per-seller inventory/expiry/surplus, buyers shopping across sellers,
no double-sell; legacy single-seller format unchanged), colluding-ring
and Sybil buyer strategies with market defenses (identity-linked rate
limits, minimum probe increment, probing suspension, group action
caps) and a measured defenses on/off comparison (`defense-eval`),
LLM-agent evaluation pack (`eval-llm`: paired seeded markets vs
strategy baseline, prompt-injection runs, block/invalid rates,
token/latency/cost reporting, promotion gate; deterministic mock for
CI), and policy-as-code guardrails (JSON per-category bounds, approval
tiers by value/risk, defense parameters; policy hash bound into audit
log and report provenance; invalid policy exits 2). README tournament
numbers re-measured with defenses on.

## 0.2.0 — 2026-12-31

P0 enterprise-hardening from a Distinguished Engineer review:
effective-price model (payment-terms and delivery-timing rates in a
scenario pricing policy; guardrails, surplus, and approval threshold on
effective price/value), outside options (private buyer
alternative-supplier price with walk-away behavior, private seller
salvage value, public reference market price, surplus vs outside
options/reference), signed expiring deal-bound approval records
(approver identity, deal fingerprint, optional HMAC-SHA256 via
`NEGOTIATION_APPROVAL_KEY`, `approve`/`--approvals`/`--approver` CLI
flow), append-only hash-chained audit log with JSONL export and
`verify-audit`, and tournament statistics (paired-bootstrap 95% CIs vs
a baseline pairing, expiry/buyer-count sensitivity sweeps). Tournament
draws now include reference/outside-option/pricing variation; README
numbers re-measured.

## 0.1.0 — 2026-12-31

Initial release: structured offer/counteroffer protocol with full audit log,
private constraints that never enter transcripts or reports, guardrails
outside the agents (floor/ceiling, inventory, expiry/deadline feasibility,
extraction/bluff blocking, human-approval threshold), seller/buyer strategy
agents including an adversarial buyer, seeded market engine and strategy
tournament, and an optional OpenAI-compatible LLM buyer adapter with strict
structured-output parsing.
