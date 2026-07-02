\# SecOpsAI — Adversarial AI Detection Engineering



Expadox Lab Cohort 2 — Production-grade AI-powered threat detection system.



\## Project Overview



SecOpsAI detects five adversarial attack types that evade traditional rule-based IDS:

\- C2 Beaconing

\- Lateral Movement

\- DNS Tunnelling

\- Slow-and-low Exfiltration

\- Model Evasion Attacks



\## Results



| Metric | Value | Requirement |

|--------|-------|-------------|

| Rule baseline F1 | 3.06% | Baseline |

| XGBoost ML F1 | 84.53% | Beat baseline by ≥15pp |

| Improvement | 81.47 percentage points | ≥15pp — PASSED |

| McNemar p-value | 0.0 | <0.05 — PASSED |

| Test coverage | 96% | ≥80% — PASSED |

| API latency p99 | <2ms | <200ms — PASSED |

| Attacks survived | 3/5 | ≥3/5 — PASSED |



\## Stack



Python 3.12 · XGBoost · IBM ART · FastAPI · Docker · Kafka · PostgreSQL · Prometheus · GitHub Actions



\## Phases



\- Phase 1 — Security Architecture \& STRIDE Threat Model

\- Phase 2 — Data Pipeline \& Feature Engineering (CICIDS2017)

\- Phase 3 — Detection Model Development \& Validation

\- Phase 4 — Adversarial Hardening (IBM ART)

\- Phase 5 — Production Detection API (FastAPI)

\- Phase 6 — Alert Pipeline \& Automated Response



\## CI/CD



GitHub Actions runs 29 integration tests on every commit.

Coverage: 96%

