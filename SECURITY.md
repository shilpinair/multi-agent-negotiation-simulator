# Security Policy

Report vulnerabilities privately via this repository's GitHub Security tab
("Report a vulnerability"). Please do not open public issues for security
problems.

Notes for users:
- Zero runtime dependencies; the only network calls are the optional LLM
  agent adapter, to an endpoint you configure via environment variables.
- `NEGOTIATION_LLM_API_KEY` is read from the environment and is never
  written to transcripts or reports. Do not put keys in scenario files.
- Scenario files contain private constraints (floor/ceiling prices and
  outside options). Treat real scenario files as confidential even
  though reports and audit logs never serialize those values.
- `NEGOTIATION_APPROVAL_KEY`, when set, HMAC-signs approval records and
  makes unsigned approvals invalid. It proves possession of the key,
  not approver identity; keep it out of scenario/report files, and use
  SSO + KMS in any real deployment. Approval timestamps run on the
  simulator clock.
- Audit logs are hash-chained but not anchored: anyone with write
  access can rewrite a whole log into a consistent chain. Anchor the
  head hash somewhere trusted before treating a log as evidence.
- This is a simulator, not a trading system. Real deals need human
  approval, contracts, and compliance review outside this code.
- Policy files are public rules (bounds, tiers, defense parameters);
  they contain no private constraints and their hash is recorded in
  reports/audit logs. Scenario files remain confidential.
- The LLM eval pack sends the untrusted public note to the model as
  data with explicit ignore-instructions framing; guardrails, not the
  prompt, enforce constraints. Mock mode makes no network calls.
- Identity groups are simulation flags for collusion/Sybil scenarios,
  not identity verification.
