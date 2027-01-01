# Contributing

1. Open an issue describing the strategy, guardrail, or scenario change.
2. Branch from `main`; keep changes focused.
3. Add or update tests — guardrail changes need a case that fails without them.
4. Run `python -m unittest discover -s tests`, the example scenario, and a
   seeded tournament before opening a PR. State the seed behind any numbers.
5. PRs require green CI and code-owner approval. Disclose what an AI agent
   generated vs. what a human verified.

Reviewer checklist: private constraints never appear in transcripts/reports;
guardrails stay outside agents; tournament claims are seeded and
reproducible; no real market data or secrets in scenarios.
