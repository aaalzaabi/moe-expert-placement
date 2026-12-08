"""Validate the analytic multi-site latency model against a request-level event simulation, per use case.

Initial Implementation feedback: "Validate the analytic multi-site model against the event simulator and report
the error per use case." For every use case the planner makes a plan for a busy (peak) and a quiet (trough)
15-minute window of the first evaluation day, using that window's demand. Then:

  analytic   multisite.evaluate(): added latency L per token (cross-site round trips only, no queueing),
             bottleneck utilisation J
  simulated  multisite_sim.simulate(): tokens arrive (Poisson), pick 8 experts per layer with the same
             probabilities, queue FIFO on devices and WAN links, pay the round trip, wait for the slowest
             expert of each layer. Split into a network part and a queueing part.

Two stress tests on the multi-region plan show where the analytic model stops being accurate:
  load        demand scaled until J = 0.7 ... 0.98 (plan unchanged)
  granularity each assignment served in a 2 ms batch slot instead of 20 us (same utilisation)

Everything about hardware is HYPOTHETICAL; routing profiles are MEASURED on OLMoE.
Usage:  python scripts/validate_multisite.py [--tokens 40000] [--seeds 3]
Output: outputs/runs/multisite_validation-<hash>/ (validation.csv, stress.csv, metadata.json)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from moeplace import data as D  # noqa: E402
from moeplace import experiment as E  # noqa: E402
from moeplace import multisite as M  # noqa: E402
from moeplace import multisite_sim as MS  # noqa: E402
from moeplace import usecases as U  # noqa: E402

ASSUMPTIONS = ("Sites, GPUs, speeds, bandwidth, RTT and per-assignment service times are HYPOTHETICAL (CostModel). "
               "Expert-routing profiles are MEASURED on OLMoE; site traffic is synthetic. Per-token co-selection of "
               "experts is not in the measured profiles, so the simulator samples each layer's 8 experts with the "
               "measured marginal probabilities. Intra-site transfers are ignored, as in the analytic model.")


def compare(plan, Y, topo, util_cap, n_tokens, seeds, rate_scale=1.0, service_scale=1.0) -> dict:
    ev = M.evaluate(plan, Y * rate_scale, topo, util_cap)
    runs = []
    for seed in range(seeds):
        jobs = MS.sample_tokens(plan, Y, topo, n_tokens, seed=seed, rate_scale=rate_scale * 1.0 / service_scale)
        runs.append(MS.summarize(MS.simulate(jobs, topo, service_scale=service_scale), jobs.arrival))
    sim = pd.DataFrame(runs)
    L = ev["added_latency_ms_per_token"]
    added, net, q = sim.added_ms.mean(), sim.network_ms.mean(), sim.queue_ms.mean()
    half_ci = lambda col: float(1.96 * sim[col].std(ddof=1) / np.sqrt(len(sim))) if len(sim) > 1 else float("nan")  # noqa: E731
    return {
        "J_analytic": ev["J"], "util_max_simulated": float(sim.device_util_max.mean()),
        "remote_share_analytic": ev["remote_share"], "remote_share_simulated": float(sim.remote_share.mean()),
        "L_analytic_ms": L,
        "network_simulated_ms": net, "network_ci95_ms": half_ci("network_ms"),
        "queue_simulated_ms": q, "queue_p95_simulated_ms": float(sim.queue_ms_p95.mean()),
        "added_simulated_ms": added, "added_ci95_ms": half_ci("added_ms"),
        "added_p95_simulated_ms": float(sim.added_ms_p95.mean()),
        "queue_correction_ms": MS.analytic_queue_ms(plan, Y * rate_scale, topo, service_scale),
        "error_network_pct": 100 * (L - net) / net if net > 0 else float("nan"),
        "error_total_ms": L - added,
        # percent only where the model predicts a network delay; where L = 0 the error is the omitted queueing (ms)
        "error_total_pct": 100 * (L - added) / added if L > 0 and added > 0 else float("nan"),
        "tokens_per_seed": int(sim.tokens.mean()), "seeds": len(sim),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, default=40000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args(argv)
    routing = D.load_routing()
    rows, stress = [], []
    t_start = time.perf_counter()
    for key, uc in U.USE_CASES.items():
        if args.only and key not in args.only:
            continue
        Y, _ = uc.demand(routing)
        day = slice(uc.train_end, uc.train_end + U.DAY)
        vol = Y[day].sum(axis=(1, 2))
        windows = {"peak": uc.train_end + int(vol.argmax()), "trough": uc.train_end + int(vol.argmin())}
        cases = [(name, t, uc.topology) for name, t in windows.items()]
        for (w, ev_name, dev) in [(w, e, d) for (w, e, d) in uc.events if e == "fail"]:
            cases.append(("peak after failure", windows["peak"], uc.topology.without([dev])))
        for name, t, topo in cases:
            plan = M.plan_sites(Y[t], topo, **uc.plan_kw())
            r = compare(plan, Y[t], topo, uc.util_cap, args.tokens, args.seeds)
            rows.append({"use_case": key, "title": uc.title, "window": name, "window_index": t,
                         "sites": topo.n_sites, "devices": topo.n_devices, **r})
            print(f"[{key} {name}] J={r['J_analytic']:.3f} L={r['L_analytic_ms']:.1f} ms  sim network="
                  f"{r['network_simulated_ms']:.1f}±{r['network_ci95_ms']:.1f} queue={r['queue_simulated_ms']:.2f} "
                  f"error={r['error_total_ms']:+.2f} ms ({r['error_total_pct']:+.1f}%)  ({time.perf_counter() - t_start:.0f} s)", flush=True)
        if key == "uc1_multi_region":
            t = windows["peak"]
            plan = M.plan_sites(Y[t], uc.topology, **uc.plan_kw())
            J0 = M.evaluate(plan, Y[t], uc.topology)["J"]
            for target in (0.7, 0.8, 0.9, 0.95, 0.98):
                r = compare(plan, Y[t], uc.topology, uc.util_cap, args.tokens, args.seeds, rate_scale=target / J0)
                stress.append({"test": "load", "service_us": 20.0, "J_target": target, **r})
                print(f"  [load J={target}] queue={r['queue_simulated_ms']:.2f} ms error={r['error_total_pct']:+.1f}%")
            for target in (0.5, 0.7, 0.9):
                r = compare(plan, Y[t], uc.topology, uc.util_cap, args.tokens, args.seeds, rate_scale=target / J0,
                            service_scale=100.0)
                stress.append({"test": "granularity", "service_us": 2000.0, "J_target": target, **r})
                print(f"  [2 ms slots J={target}] queue={r['queue_simulated_ms']:.1f} ms "
                      f"error={r['error_total_pct']:+.1f}%")
    frames = {"validation.csv": pd.DataFrame(rows), "stress.csv": pd.DataFrame(stress)}
    E.save_frames("multisite_validation", {"tokens": args.tokens, "seeds": args.seeds, "only": args.only}, frames,
                  assumptions=ASSUMPTIONS)


if __name__ == "__main__":
    main()
