# Proposal-to-implementation traceability matrix

Sources: *Project Proposal* (2 Nov 2026, objectives O1–O5, sections 4–10) and *Technical Architecture* document
(sections A–L, Figures 1–11). **Final status, checked on 7 Dec 2026** against the code, the test suite (229 tests,
all passing locally on 7 Dec 2026, before the authentication and dashboard changes; 251 after them and the multi-site validation; `outputs/evidence/test_results.csv`) and the saved runs. Container and PostgreSQL
end-to-end results are from the 10 Nov 2026 run (218 tests at that time); they were not re-run for this update.
Section 5 gives the final status of the roadmap set at the Initial Implementation (report §8.2).

Status values: **Completed** (implemented and tested) · **Partially completed** · **Modified** (implemented
differently from the design, with a reason) · **Not implemented** (with impact) · **Simulated** (works, but the
infrastructure behaviour is modelled, not measured).

Evidence paths are relative to the repository root. `EVIDENCE.md` = `outputs/evidence/EVIDENCE.md`.

## 1. Objectives (proposal section 3)

| # | Proposed objective | Status | Evidence / justification |
|---|---|---|---|
| O1a | Preserve the six measured prompts; check top-8 routing and expert-identity schemas | Completed | `outputs/workload_routing.csv` (6 × 1,024 rows), schema + invariant checks in `moeplace/data.py`; `tests/test_data_and_schemas.py` (17 tests) |
| O1b | Collect ≥ 100 additional prompts, grouped 60/20/20 split | **Partially completed** | The 24-prompt `extended` set (8 per category, 231 tokens) was profiled on OLMoE on 10 Nov 2026: `outputs/measurements/routing-20261110T123026Z/` (top-8 invariant verified; 1.8 % of experts unobserved vs 15 % before). Placement was re-evaluated on it (`outputs/runs/extended_prompts-5e1b709690/`): −29.8 % vs static on the 18 new prompts, better in all 1,000 random splits; `tests/test_extended_prompts.py`. The ≥ 100-prompt target was not reached. **Impact:** migration, controller and agent results still rest on 6 prompts / 44 tokens; held-out p95 over 3 requests is descriptive only. Stated in report §8. |
| O2 | Compare static, random, load-balanced and demand-aware placement on held-out demand; 10 % peak-load target | Completed (simulated hardware) | Demand-aware −29.4 % held-out peak load vs static (−29.8 % on 18 unseen prompts, `EVIDENCE.md` §3.1); beats 100 % of 10,000 random placements; 5.6 % above the speed-proportional lower bound (`EVIDENCE.md` §3, `scripts/collect_evidence.py`) |
| O3a | Compare never / always / cost-aware migration | Completed (simulated) | `moeplace/policy.py`; 30 seeded Poisson scenarios at 12 and 100 GB/s with 95 % CIs (`EVIDENCE.md` §4, `outputs/runs/replicates30*`) |
| O3b | Six operational use cases with reasons for every action; infeasible moves blocked; approvals | Completed (simulated) | `moeplace/usecases.py`, `moeplace/agent.py`; `outputs/runs/usecases-f497898bea/`; zero residency violations; `tests/test_agent_usecases.py`, `tests/test_dashboard_multisite.py` |
| O4a | Scaling over 16–16,384 experts, 3–96 devices, 1–8 sites, replica budgets | Completed (measured planner time) | `outputs/runs/scalability-75c1324c80/`; 0.34 ms at proposal size, 272 ms at 16,384 experts (`EVIDENCE.md` §5) |
| O4b | Five forecasters, numerical error and decision regret | Completed (synthetic site traffic) | `moeplace/forecast.py`; site-aware popularity error 0.004 vs 0.048 global (`EVIDENCE.md` §6) |
| O5a | Dashboard, CLI runners, metadata, tests | Completed | `dashboard/`, `scripts/run_experiment.py`, `metadata.json` per run, 251 tests |
| O5b | GitHub CI, passing before claiming it | Completed | `.github/workflows/ci.yml`; runs on github.com/aaalzaabi/moe-expert-placement are green |
| O5c | Container for CPU-only planning and dashboard replay (proposal §6: "not yet implemented") | **Completed in this deliverable** | `Dockerfile`, `docker-compose.yml`; 218 tests pass in the container; 14/14 end-to-end checks on SQLite and on PostgreSQL (`EVIDENCE.md` §2) |

## 2. Architectural components (architecture document, Figures 1, 2, 2b, 7, 8)

| Proposed component | Implementation status | Evidence / justification |
|---|---|---|
| Router profiler (real OLMoE routing) | Completed | `scripts/profile_routing.py`, `profile_workloads.py`; measured CSVs |
| Expert-size calibration from the checkpoint | Completed | `scripts/inspect_expert_memory.py`; 12,582,912 B per expert, test-pinned |
| Configuration layer (devices, network, seeds, sizes) | Completed | `moeplace/config.py` (`SimConfig.validate()` → `ConfigError`), `service/settings.py` (`MOE_*` env vars) |
| Placement planner (static / balanced / demand-aware) | Completed | `moeplace/placement.py`; `tests/test_placement.py` |
| vLLM default layout as a baseline (`contiguous`) | **Added after the Initial Implementation** | `moeplace/placement.py` (`_contiguous`); `scripts/evaluate_layer_aware.py`; `EVIDENCE.md` §3.2. Demand-aware has 26 % lower held-out peak load than vLLM's layout on the original split (29 % on the 18 unseen prompts). |
| Per-layer placement (`layer_aware`) | **Added after the Initial Implementation** | `moeplace/placement.py` (`_layer_aware`, `_refine_layer`); `tests/test_placement.py`; `EVIDENCE.md` §3.2. Over 1,000 random splits: −17.4 % simulated p95 and −18.7 % per-layer critical path vs demand-aware. On the single "train 6, test 18" split its p95 is 1.1 % worse and its peak 2.9 % higher (reported, not hidden). |
| Discrete-event simulator (queues, links, pinning, atomic activation, rollback) | Completed (simulated) | `moeplace/simulator.py`; 21 invariant tests |
| Cost-aware migration controller + state machine | Completed (simulated) | `moeplace/policy.py`; illegal transitions raise `InvalidTransition` (tested) |
| Multi-site planner (replicas, memory, residency) | Completed (analytic model, validated by simulation) | `moeplace/multisite.py`; greedy = exhaustive optimum on 20/20 tiny instances; latency model checked against `moeplace/multisite_sim.py` (`EVIDENCE.md` §6.1) |
| Site-aware forecaster, regret, drift | Completed (synthetic traffic) | `moeplace/forecast.py`, `moeplace/workload.py` |
| Operations agent with typed tools, authoriser, approval, audit | Completed (simulated actions) | `moeplace/agent.py`; human approval is a dashboard button / API call |
| Experiment runner with hashed run ids and metadata | Completed | `moeplace/experiment.py`; reproduction tests regenerate every saved CSV bit-for-bit |
| Streamlit dashboard | Completed | `dashboard/`; UI tests via Streamlit `AppTest`. Since Dec 2026 the page *Approve through the API* submits, approves and applies proposals over HTTP (`dashboard/api_client.py`, `app_pages/approvals.py`; `tests/test_dashboard_api.py`). Research and simulation pages still call `moeplace` directly, read-only. |
| Planner API: plan, propose, approve, apply, audit | **Modified** | `service/`. Paths are `/plan`, `/proposals/{id}/approve` instead of `/v1/placements:plan`, `/v1/migrations/{id}:approve`. Reason: one version exists, so a `/v1/` prefix added no value yet; adding it is a router prefix change. Idempotency-Key and 409 semantics are implemented as designed. |
| Decision / approval / audit persistence (PostgreSQL) | **Modified → Completed** | SQLAlchemy models with DB-level invariants; SQLite by default for zero-setup review, PostgreSQL 16 verified end-to-end in Docker (`outputs/evidence/e2e_postgres_container.json`) |
| Authentication (OIDC roles planner.read/write/approve) | **Partially completed (Dec 2026)** | Bearer-token authentication with roles `operator` and `approver` (`MOE_API_TOKENS`, `service/app.py`): writes need a token (401), only approvers decide (403), the approver's name comes from the token, and nobody can approve their own proposal (403). `tests/test_service.py` `TestAuthentication`. **Not OIDC:** tokens are static, with no login page, expiry or rotation. |
| SSE migration status stream | Not implemented | Polling `GET /proposals/{id}` and `/audit` covers the need for a single operator. |
| Migration executor (gRPC + mTLS) and vLLM expert-parallel serving | **Not implemented (deferred)** | Requires multi-GPU hardware (ADR-6). `apply` changes the active plan in the database only — stated in API docs and the report. A real two-device expert-parallel smoke run (MPS + CPU) exists: `outputs/real_runs/smoke_mps_cpu-*` (logits identical to the single-device model). |
| Prometheus + Grafana monitoring | Not implemented | Structured request logs with `X-Request-ID` and `/health` are implemented; metrics export is future work. |
| Scheduled production worker for hourly cycles | **Modified** | Cycles are user-initiated (dashboard button, API call). Proposal §4 already states no unattended service runs. |
| Docker Compose control plane (planner-api, dashboard, postgres, prometheus, grafana) | **Partially completed** | `docker-compose.yml` runs api, dashboard, postgres (profile) and tests; Prometheus/Grafana omitted (above). |
| Data retention / pruning policy | Not implemented | Documented as a policy (architecture §H); no personal data is stored. |

## 3. Proposal deployment stages (proposal section 6)

| Stage | Status | Evidence |
|---|---|---|
| Current prototype (local profiling, saved results, simulated planning, agent cycles) | Completed | README quick start |
| Reproducible package (pinned deps, GitHub remote + CI, container) | Completed | `requirements*.txt` (exact pins), CI green, Docker image |
| Shadow mode on real telemetry | Not started | Needs a serving system to observe |
| Controlled GPU trial | Not started | `docs/FUTURE_GPU_VALIDATION.md` lists what must be measured |

## 4. Changes that improved on the original design

| Change | Why it is better |
|---|---|
| Single-cluster event simulator built before the multi-site model | Migration cost under real 12.58 MB experts had to be understood first; the multi-site planner reduces exactly to demand-aware placement for one site (tested). |
| Deterministic Authoriser, no LLM in the decision path | Rules are auditable and unit-tested; the API and the agent share the same `Authoriser`, so the two cannot disagree. |
| Database invariants (partial unique index: one active plan; unique approval per proposal) | Hold even if two requests race or application code has a bug. |
| Optimistic stale check on `apply` (`base_plan_id` must still be active) | A proposal's gain is only valid against the plan it was assessed on; tested end-to-end (409). |
| Overwrite guards and hashed run ids for experiments | Original results can never be silently replaced. |

## 5. Final status of the Initial-Implementation roadmap (report §8.2)

| Roadmap item | Final status | Evidence / justification and impact |
|---|---|---|
| Profile ≥ 100 prompts, including decode tokens, fixed 60/20/20 split | **Not implemented** | The 24-prompt prefill profile (`outputs/measurements/routing-20261110T123026Z/`) is the latest measurement. **Impact:** placement results rest on 24 prompts / 231 tokens of prefill routing; decode behaviour is not measured and no claim is made about it. |
| Rolling forecast window and expected-cost rule for the migration controller | **Not implemented** | `moeplace/policy.py` still uses the threshold rule (≥ 2 % makespan gain, no p95 regression). **Impact:** controller accuracy stays at 70–77 % (`EVIDENCE.md` §4). |
| Validate the analytic multi-site latency model against the event simulator | **Completed (Dec 2026)** | `moeplace/multisite_sim.py` simulates tokens through each plan (FIFO GPU and WAN queues); `scripts/validate_multisite.py`, `EVIDENCE.md` §6.1, `tests/test_multisite_sim.py`. The network part of the formula is within 0.5 % of the simulation in every use case with cross-site traffic, and J matches simulated utilisation within 0.003. The model leaves out queueing: 0.2–3.1 ms per token at normal load (−2.3 % total error at the uc1 peak), −28 % at J = 0.98, and −54 to −91 % if GPUs serve in 2 ms batches. **Impact:** trustworthy below J ≈ 0.9 with per-assignment service; mean only (p95 is ~4× the mean at the uc1 peak). |
| Authentication (OIDC proxy; approver from identity) | **Partially completed** | Token authentication with roles; the approver comes from the token; no self-approval (§2). Static tokens, not OIDC. |
| Prometheus `/metrics` | **Not implemented** | Request logs with method, path, status, duration and `X-Request-ID`, plus `/health`, are the monitoring in place (`service/app.py`). |
| Versioned schema migrations (Alembic) | **Not implemented** | `service/db.py` uses `create_all`. **Impact:** a schema change needs a fresh database. |
| Structured JSON logs | **Not implemented** | Plain-text logs with a request id (`service/app.py`). |
| Publish the container image (CD) | **Completed** | `.github/workflows/ci.yml` `publish` job pushes to GHCR after CI passes on `main`. |
| Deploy on a target host with health checks | **Partially completed** | Docker Compose with `HEALTHCHECK`s runs locally (`Dockerfile`, `docker-compose.yml`); no separate server or cloud host. |
| Dashboard → API path (report §8.3 item 2) | **Completed** | The dashboard's approval page drives the API; `tests/test_dashboard_api.py` checks submit → approve → apply → audit through the API and database, with and without authentication. |
| Authenticated workflow with two identities (report §8.3 item 4) | **Completed** | An operator cannot approve; an approver cannot approve their own proposal (`TestAuthentication`, `test_dashboard_api.py`). |
| End-to-end and failure-case tests against the deployed system | **Completed** | 14/14 checks on SQLite and PostgreSQL containers (`EVIDENCE.md` §2, 10 Nov 2026); 53 negative / failure-case tests in the suite (`EVIDENCE.md` §1). |
| API approval demo for a GPU failure at a residency site | **Completed (added)** | `examples/residency_1_initial.json` … `residency_4_*.json`; apply before approval returns 409, every step is in `/audit`. |
| Calibrate the simulator on NVIDIA GPUs; real migration executor (stretch) | **Not implemented** | No multi-GPU access. All GPU latencies remain **simulated** (`docs/FUTURE_GPU_VALIDATION.md`). |

## 6. Operations checklist (brief §4.6)

| Requirement | Status | Where |
|---|---|---|
| Reproducible deployment | Completed | `Dockerfile`, `docker-compose.yml`, pinned `requirements*.txt`, GHCR image |
| Health checks | Completed | `GET /health` (`service/app.py`); `HEALTHCHECK` in `Dockerfile` and `docker-compose.yml` |
| Logging | Completed | per-request log line with `X-Request-ID`; audit table for every proposal, approval and apply |
| Monitoring of key metrics | Partially completed | request duration in the logs; `scripts/bench_api.py` measures p50/p95 (`EVIDENCE.md` §7); no metrics endpoint |
| Rollback / recovery | Partially completed | Every plan, proposal and approval is kept in the database. Recovery means submitting the earlier scenario again: it goes through the same checks and approval (`examples/residency_4_gpu_repaired.json` restores the layout after a GPU repair). There is no one-step revert to an old plan id, and no automated database backup and restore script. A stale apply is refused (409). The simulator models atomic activation with rollback. |
