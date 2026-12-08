# Demonstration video script (about 10 minutes)

The brief asks the recording to show: the deployed system running the main workflows end to end, the
architecture and key decisions, test and evaluation results, how the system handles failures, and what changed
since the Initial Implementation. Each row below names which of these it covers.

Record the screen at 1080p with the microphone on. Before recording: close other apps, start Docker Desktop, and run

```bash
cd ~/Desktop/MOE/moe-expert-placement
docker compose down -v && docker compose up --build -d api      # deployed API on :8000, fresh database
docker compose ps                                                # api shows "healthy"
.venv/bin/streamlit run dashboard/app.py --server.port 8502      # dashboard (on the host, so the live model page works)
```

| Time | Show | Say (key points) | Covers |
|---|---|---|---|
| 0:00–1:00 | Slides: problem and architecture; `docs/figures/architecture_implemented.png` | Where MoE experts live decides each GPU's load. Components: profiler → placement planner → simulator and controller → agent with Authoriser → API + database → dashboard. Real = routing and expert sizes; simulated = GPUs and network. | architecture |
| 1:00–1:45 | Slides: key decisions | Greedy demand-aware placement (fast, 5.6 % above the lower bound) instead of an exact solver; deterministic rules, not an LLM, decide; a person approves large or regulated changes; simulator because there is no GPU cluster. | key decisions |
| 1:45–2:30 | Terminal: `docker compose ps` (healthy), `curl localhost:8000/health`, browser `localhost:8000/docs` | The system is deployed with Docker Compose; health check, request logging with a request id, pinned dependencies; the CI pipeline publishes the image to GHCR. | deployment |
| 2:30–4:00 | Dashboard → **Guided story** scenes 2–3: Simple, vLLM default, Demand-aware | Real uneven routing; demand-aware puts the busiest expert on the GPU that finishes soonest. −29.4 % held-out peak load vs simple, −26 % vs vLLM's layout, beats all 10,000 random layouts. Simulated loads. | main workflow |
| 4:00–5:00 | **Try your own prompt** → short question → **Run on the real model** → turn on **See how the experts handled it** | Real OLMoE answer and real routing of a new prompt; the GPU part is simulated. | main workflow (real model) |
| 5:00–6:15 | **See the agent decide** → *Data must stay local* → hour 1 (plan kept) → hour 2 (waits for approval) → **Approve** | Observe → forecast → propose → check → approve → act. A change at a residency site waits for a person. Zero residency violations. | main workflow, governance |
| 6:15–7:30 | Terminal against the deployed API (`API=http://localhost:8000`): `bash ../api_submit.sh residency_1_initial`, `--approve 1`, `--apply 1`, `residency_3_gpu_failed`, `--apply 2` (**409**), `--approve 2`, `--apply 2`, `--audit`; then `python3 scripts/smoke_e2e.py --url http://localhost:8000` | A GPU fails; the repair needs approval; applying without approval is refused (409); invalid input is refused (422); a stale plan is refused (409); every step is in the audit log. 14/14 end-to-end checks. | failure handling, end to end |
| 7:30–8:45 | Terminal: `.venv/bin/python -m unittest discover -s tests -t .` (251 OK); `outputs/evidence/EVIDENCE.md` §1, §3, §4, §7; GitHub Actions page | 251 tests (unit, integration, end-to-end, 55 failure cases), all passing in CI. Held-out results, 30 seeded migration scenarios with confidence intervals, planner 272 ms at 16,384 experts, API p95 18.5 ms. | test and evaluation results |
| 8:45–9:30 | `docs/TRACEABILITY.md` §5 and `EVIDENCE.md` §3.2 | Since the Initial Implementation: vLLM's layout added as a baseline; per-layer placement (−17.4 % p95 over 1,000 splits); multi-site latency formula validated by simulation (EVIDENCE §6.1); approval demo for a GPU failure at a residency site; image published by CI. Roadmap items not done are listed with their impact. | changes since Initial Implementation |
| 9:30–10:00 | Slides: limitations | 24 short prompts, prefill only; hardware simulated, no measured multi-GPU speed-up; token login but not OIDC; no metrics endpoint; multi-site latency formula leaves out queueing; controller right 70–77 % of the time. | honest limits |

Tips: zoom the terminal font to 16 pt. If the live model is slow, cut the waiting time in editing and say so.
Port 8501 may be used by another app on this Mac, so the dashboard uses 8502.
