# Architecture

```mermaid
flowchart TB
    subgraph Agents["Agents (untrusted proposers)"]
        SA[Seller strategy / LLM]
        BA[Buyer strategies / LLM]
    end
    subgraph Engine["Market engine (trusted)"]
        CLK[Simulated clock + rounds]
        GRD[Guardrails]
        APR[Approval gate]
        LOG[Audit log - public terms only]
        MET[Metrics - aggregates only]
    end
    SA -->|ask| GRD
    BA -->|counter / accept| GRD
    GRD -->|valid| APR
    GRD -->|blocked| LOG
    APR -->|executed / pending / rejected| LOG
    CLK --> GRD
    LOG --> MET
```

## Trust boundaries

- **Agents are untrusted proposers.** Strategy and LLM agents alike only
  ever *propose* structured actions. Nothing an agent returns can execute
  a deal directly; the engine validates every action through guardrails
  first. This holds even if an LLM is prompt-injected or a strategy is
  adversarial by design (the bundled `adversarial` buyer is the test case).
- **Private constraints** (`SellerPrivate`, `BuyerPrivate`) — floor,
  ceiling, deadlines, and outside options (buyer alternative-supplier
  price, seller salvage value) — are held by the engine and shown only
  to their owner agent. `PublicState` (which does carry the public
  reference market price), audit messages, guardrail events, deals, and
  metrics contain no private values; surplus vs outside options is
  aggregate-only. Guardrail events carry a generic category (e.g.
  `below_floor`) and detail string with no numbers from private state.
- **Effective pricing** is part of the trusted engine: nominal terms
  are converted with the scenario `PricingPolicy` (payment-terms and
  delivery-timing rates) and guardrails/surplus/approval threshold all
  evaluate the effective price, so non-price terms cannot smuggle a
  deal past the floor or ceiling.
- **The approval gate** is the human boundary: above the configured
  effective-value threshold a deal cannot execute without a verified
  approval record (approver identity, deal fingerprint, simulator-clock
  issue/expiry, optional HMAC-SHA256 via `NEGOTIATION_APPROVAL_KEY`),
  and the buyer is paused while pending so it cannot route around the
  gate with repeated attempts. Expired/tampered/wrong-deal/unsigned
  (when a key is configured) approvals are rejected and audit-logged.
  This proves key possession, not identity — production needs SSO
  approver identity and KMS-managed keys.
- **The audit log** is append-only and hash-chained: each entry binds
  the previous entry's hash, so tampering, reordering, or deletion
  breaks `verify-audit`. The chain proves internal consistency; an
  operator who rewrites the whole log can forge a consistent chain,
  so production use needs the head hash anchored somewhere trusted.
- **The LLM adapter** is the only network boundary. It sends public state
  plus the buyer agent's own private constraints to an endpoint the
  operator configures. It never sends counterparty private data, because
  it never receives any.

## Information-leakage honesty

An accept/reject oracle inherently leaks information: a probing buyer can
binary-search toward the floor over many rounds. This simulator bounds
that with finite rounds, one action per buyer per round, and generic
block responses — and the adversarial agent demonstrates that extraction
*requests* and below-floor *execution* are blocked — but it does not
claim probing is information-theoretically impossible. A production
marketplace would add real identity and anomaly monitoring on top of
the rate limits, probe-increment minimums, and suspension implemented
here.

## Determinism

Strategy-agent runs and tournaments are deterministic for a given seed
(seeded RNG controls buyer response order and tournament market draws;
approval timestamps use the simulator clock; bootstrap CIs use stable
seeded resampling). Tournament pairings share the same market draw per
run index, which is what makes cross-pairing differences paired for the
bootstrap. LLM-agent runs are nondeterministic and are excluded from
tournament numbers.

## Multi-seller, defenses, and policy

- **Multi-seller:** inventory, expiry, and surplus are tracked per
  seller; buyers respond to each live seller (cheapest ask first) and
  need caps are enforced across sellers, so inventory cannot be
  double-sold and a buyer cannot over-commit across sellers.
- **Market defenses** (policy-configurable, on by default) sit in the
  trusted engine: per-identity rate limits (per round and rolling
  window), a minimum increment between successive blocked probes,
  probing suspension after repeated below-floor/extraction blocks, and
  identity linkage — buyers sharing an `identity_group` (collusion
  ring or Sybil actor) share rate/probing budgets and group action
  caps. Defense events are audit-logged with generic categories.
  Measured honestly in the README: defenses bound oracle queries but
  can cost the seller price via delay, and barely dent a disciplined
  colluding ring.
- **Policy-as-code:** a JSON policy (per-category effective-price
  bounds, approval tiers by value/risk, defense parameters) overrides
  scenario constants. Its SHA-256 hash is the audit log's first entry
  and part of report provenance. Policy bounds are public rules;
  private floors/ceilings remain private.
- **LLM evaluation:** `eval-llm` runs an LLM buyer (mock or real
  endpoint) through paired seeded markets vs a strategy baseline,
  half with prompt injection in the untrusted public note, and gates
  promotion on block/invalid rates and surplus retained. The model is
  advisory until it passes; guardrails enforce constraints either way.

## Known limits

Simulated time; no logistics/credit/quality model; effective-price
rates are assumptions, not market data; identity linkage is a
simulation flag, not detection; approval identity and audit anchoring
are simulated. Surplus metrics are aggregate-only by design. See
README limitations.
