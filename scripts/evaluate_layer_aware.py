"""Held-out evaluation of the two strategies added after the group comparison: contiguous and layer_aware.

contiguous   vLLM's built-in expert map (equal blocks per layer): the layout a real deployment gets today
layer_aware  demand_aware per layer + swap refinement: targets each layer's slowest GPU, since layers run in order

Every placement is planned on TRAINING prompts only and scored on held-out prompts with:
  peak_load            max over GPUs of whole-model held-out load / speed (the original Phase 3B metric)
  layer_critical_path  sum over layers of the slowest GPU's held-out load / speed (latency proxy)
  p95_latency_ms, makespan_ms   event simulator (moeplace.simulator.run), no migration, held-out requests

Evaluations:
  original   train 0,2,4 / test 1,3,5 on the published 6-prompt measurement (outputs/expert_routing.csv)
  unseen     train the original 6 prompts, test the 18 new prompts of the 24-prompt measurement
  splits     N random category-stratified 50/50 splits of the 24 prompts

Routing is MEASURED; GPUs, speeds and the cost model are the project's HYPOTHETICAL cluster.

Usage:  python scripts/evaluate_layer_aware.py [--splits 200] [--seed 0]
Output: outputs/runs/layer_aware-<hash>/ (CSV files + metadata.json)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from moeplace import config as C  # noqa: E402
from moeplace import data as D  # noqa: E402
from moeplace import experiment as E  # noqa: E402
from moeplace import placement as P  # noqa: E402
from moeplace import simulator as S  # noqa: E402

EXTENDED = Path(__file__).resolve().parents[1] / "outputs" / "measurements" / "routing-20261110T123026Z"
ORIGINAL_IDS = tuple(range(6))


def score(routing: pd.DataFrame, train_ids, test_ids, cfg: C.SimConfig, simulate: bool = True) -> pd.DataFrame:
    if set(train_ids) & set(test_ids):
        raise ValueError("train and test prompts overlap (evaluation leakage)")
    pl = P.plan(D.demand(routing, train_ids), cfg, C.ALL_STRATEGIES, eval_demand=D.demand(routing, test_ids))
    out = P.summary(pl, "test_demand", cfg, C.ALL_STRATEGIES)[["strategy", "peak_load", "imbalance"]]
    out = out.merge(P.layer_summary(pl, "test_demand", cfg, C.ALL_STRATEGIES), on="strategy")
    if simulate:
        traces = D.build_traces(routing, test_ids)
        sims = []
        for s in C.ALL_STRATEGIES:
            lay = {s: P.layout(pl, s)}
            run_cfg = cfg.with_(source_strategy=s, target_strategy=s, train_ids=tuple(train_ids),
                                test_ids=tuple(test_ids))
            r = S.run(traces, lay, run_cfg, tuple(test_ids), allow_migration=False).summary
            sims.append({"strategy": s, "p95_latency_ms": r["p95_latency_ms"], "makespan_ms": r["makespan_ms"],
                         "total_link_mb": r["total_link_mb"]})
        out = out.merge(pd.DataFrame(sims), on="strategy")
    return out


def stratified(cats: pd.Series, k: int, rng: np.random.Generator):
    train, test = [], []
    for _, ids in cats.groupby(cats).groups.items():
        ids = sorted(int(i) for i in ids)
        pick = set(rng.choice(ids, size=k, replace=False).tolist())
        train += [i for i in ids if i in pick]
        test += [i for i in ids if i not in pick]
    return sorted(train), sorted(test)


def relative(df: pd.DataFrame, ref: str) -> pd.DataFrame:
    """% change of each metric vs the reference strategy, per evaluation/draw (negative = better)."""
    metrics = ["peak_load", "layer_critical_path", "p95_latency_ms", "makespan_ms"]
    keys = [c for c in ("evaluation", "draw") if c in df]
    base = df[df.strategy == ref].set_index(keys)[metrics]
    rows = df.set_index(keys)
    rel = 100 * (rows[metrics] - base.reindex(rows.index).to_numpy()) / base.reindex(rows.index).to_numpy()
    return rel.assign(strategy=rows.strategy.to_numpy()).reset_index()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = C.SimConfig()
    rng = np.random.default_rng(a.seed)

    original = D.load_routing()
    extended = D.load_routing(EXTENDED)
    cats = extended.groupby("request_id").category.first()
    new_ids = [int(i) for i in cats.index if int(i) not in ORIGINAL_IDS]

    headline = pd.concat([
        score(original, cfg.train_ids, cfg.test_ids, cfg).assign(evaluation="original split (6 prompts)"),
        score(extended, ORIGINAL_IDS, new_ids, cfg).assign(evaluation="unseen: train 6, test 18 new"),
    ], ignore_index=True)

    per_cat = int(cats.value_counts().min())
    split_rows = []
    for d in range(a.splits):
        tr, te = stratified(cats, per_cat // 2, rng)
        split_rows.append(score(extended, tr, te, cfg).assign(evaluation="splits", draw=d))
    splits = pd.concat(split_rows, ignore_index=True)

    rel = relative(splits, "demand_aware")
    split_summary = rel.groupby("strategy").agg(
        **{f"mean_{m}_vs_demand_aware_pct": (m, "mean") for m in
           ["peak_load", "layer_critical_path", "p95_latency_ms", "makespan_ms"]},
        share_lower_p95_pct=("p95_latency_ms", lambda x: 100 * (x < 0).mean()),
        share_lower_critical_path_pct=("layer_critical_path", lambda x: 100 * (x < 0).mean()),
    ).reset_index()

    params = {"splits": a.splits, "seed": a.seed, "gpu_speeds": list(cfg.gpu_speeds),
              "capacity_slots": cfg.capacity_slots, "strategies": list(C.ALL_STRATEGIES)}
    out = E.save_frames("layer_aware", params,
                        {"headline.csv": headline, "splits.csv": splits, "splits_summary.csv": split_summary},
                        result_kind="measured routing; simulated hardware", routing_source=EXTENDED)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    cols = ["evaluation", "strategy", "peak_load", "layer_critical_path", "mean_layer_imbalance",
            "p95_latency_ms", "makespan_ms", "total_link_mb"]
    print(headline[cols].round(2).to_string(index=False))
    print(split_summary.round(2).to_string(index=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
