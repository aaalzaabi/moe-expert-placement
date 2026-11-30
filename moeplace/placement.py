"""Expert placement algorithms (generalised from optimize_placement.py / evaluate_placement.py).

Loads here are token-assignment counts divided by a hypothetical relative GPU
speed. They are a LOAD PROXY, not GPU utilisation and not latency.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def _layer_ids(n_experts: int, layers) -> np.ndarray:
    """Layer of each expert. Default: canonical (layer, expert) order with EXPERTS_PER_LAYER per layer, or a
    single layer when the count does not divide (small synthetic inputs)."""
    if layers is not None:
        layers = np.asarray(layers)
        if len(layers) != n_experts:
            raise ValueError(f"layers has {len(layers)} entries for {n_experts} experts")
        return layers
    if n_experts % C.EXPERTS_PER_LAYER == 0:
        return np.arange(n_experts) // C.EXPERTS_PER_LAYER
    return np.zeros(n_experts, dtype=int)


def _contiguous(layers: np.ndarray, n: int, capacity: int) -> np.ndarray:
    """vLLM's expert map: in every layer, rank r holds the block [r*E//n, (r+1)*E//n), the last rank also taking
    the remainder. Ignores demand and GPU speed."""
    out = np.empty(len(layers), dtype=int)
    for layer in np.unique(layers):
        idx = np.flatnonzero(layers == layer)
        base = len(idx) // n
        pos = np.arange(len(idx))
        out[idx] = np.minimum(pos // base, n - 1) if base else pos
    counts = np.bincount(out, minlength=n)
    if counts.max() > capacity:
        raise ValueError(f"contiguous layout needs {counts.max()} slots on a GPU, capacity is {capacity}")
    return out


def _refine_layer(bins: list[list[int]], demand: np.ndarray, speeds: np.ndarray, max_rounds: int = 500) -> None:
    """Swap one expert of the slowest GPU (highest load / speed) with one elsewhere, best swap first, while that
    lowers the slowest GPU's time. Swaps keep every GPU's expert count, so slot limits still hold."""
    n = len(bins)
    loads = np.array([demand[b].sum() for b in bins], dtype=float)
    for _ in range(max_rounds):
        norm = loads / speeds
        hi = int(np.argmax(norm))
        best = None
        for g in range(n):
            if g == hi:
                continue
            for ia, a in enumerate(bins[hi]):
                for ib, b in enumerate(bins[g]):
                    d = demand[a] - demand[b]
                    if d <= 0:
                        continue
                    m = max((loads[hi] - d) / speeds[hi], (loads[g] + d) / speeds[g])
                    if m < norm[hi] - 1e-9 and (best is None or m < best[0] - 1e-12):
                        best = (m, g, ia, ib, d)
        if best is None:
            return
        _, g, ia, ib, d = best
        bins[hi][ia], bins[g][ib] = bins[g][ib], bins[hi][ia]
        loads[hi] -= d
        loads[g] += d


def _layer_aware(demand: np.ndarray, layers: np.ndarray, speeds: np.ndarray, capacity: int) -> np.ndarray:
    """demand_aware applied to each layer on its own, then swap refinement.

    Each layer gives GPU g at most ceil(free_g * layer_size / experts_left) slots: proportional to the slots it has
    left, so no GPU uses up its capacity on early layers. The caps sum to at least the layer size and the free
    slots always cover the experts left, so every layer can be placed."""
    n = len(speeds)
    out = np.empty(len(demand), dtype=int)
    free = np.full(n, capacity, dtype=int)
    left = len(demand)
    for layer in np.unique(layers):
        idx = np.flatnonzero(layers == layer)
        cap = np.minimum(free, -(-free * len(idx) // left))
        loads = np.zeros(n)
        bins: list[list[int]] = [[] for _ in range(n)]
        for i in sorted(idx, key=lambda i: (-demand[i], i)):
            g = min((g for g in range(n) if len(bins[g]) < cap[g]),
                    key=lambda g: ((loads[g] + demand[i]) / speeds[g], g))
            bins[g].append(i)
            loads[g] += demand[i]
        _refine_layer(bins, demand, speeds)
        for g, b in enumerate(bins):
            out[b] = g
            free[g] -= len(b)
        left -= len(idx)
    return out


def assign(demand: np.ndarray, strategy: str, speeds, capacity: int, layers=None) -> np.ndarray:
    """Return gpu_id for each expert (experts in canonical (layer, expert) order).

    static        round-robin by expert index (i mod n), skipping full GPUs
    balanced      greedy: highest-demand expert -> GPU with lowest raw load (ignores speed)
    demand_aware  greedy: highest-demand expert -> GPU minimising (load + demand) / speed
    contiguous    vLLM's layout: equal blocks of each layer's experts in index order (ignores demand and speed)
    layer_aware   demand_aware per layer, then swaps that lower each layer's slowest GPU
    Ties break toward the lower GPU id; demand ties keep canonical order (stable sort).
    `layers` gives each expert's layer (only contiguous and layer_aware use it).
    """
    demand = np.asarray(demand, dtype=float)
    speeds = np.asarray(speeds, dtype=float)
    n = len(speeds)
    if capacity * n < len(demand):
        raise ValueError(f"Insufficient capacity: {n} GPUs x {capacity} slots < {len(demand)} experts")
    if strategy == "contiguous":
        return _contiguous(_layer_ids(len(demand), layers), n, capacity)
    if strategy == "layer_aware":
        return _layer_aware(demand, _layer_ids(len(demand), layers), speeds, capacity)
    loads = np.zeros(n)
    counts = np.zeros(n, dtype=int)
    out = np.empty(len(demand), dtype=int)

    if strategy == "static":
        order = range(len(demand))
    elif strategy in ("balanced", "demand_aware"):
        order = sorted(range(len(demand)), key=lambda i: -demand[i])
    else:
        raise ValueError(f"Unknown strategy {strategy!r}; expected one of {C.ALL_STRATEGIES}")

    for i in order:
        d = demand[i]
        feasible = [g for g in range(n) if counts[g] < capacity]
        if strategy == "static":
            gpu = next((g % n for g in range(i, i + n) if counts[g % n] < capacity), feasible[0])
        elif strategy == "balanced":
            gpu = min(feasible, key=lambda g: (loads[g], g))
        else:
            gpu = min(feasible, key=lambda g: ((loads[g] + d) / speeds[g], g))
        out[i] = gpu
        loads[gpu] += d
        counts[gpu] += 1
    return out


def plan(train_demand: pd.Series, cfg: C.SimConfig, strategies=C.STRATEGIES, eval_demand: pd.Series | None = None) -> pd.DataFrame:
    """Placements for all strategies in the schema of heterogeneous_placements.csv."""
    base = train_demand.rename("train_demand").reset_index()
    if eval_demand is not None:
        base["test_demand"] = eval_demand.reindex(train_demand.index, fill_value=0).to_numpy()
    frames = []
    for s in strategies:
        gpu = assign(base.train_demand.to_numpy(), s, cfg.gpu_speeds, cfg.capacity_slots,
                     layers=base.layer_id.to_numpy())
        frames.append(base.assign(gpu_id=gpu, strategy=s))
    return pd.concat(frames, ignore_index=True)


def layout(placements: pd.DataFrame, strategy: str) -> dict[tuple[int, int], int]:
    rows = placements[placements.strategy == strategy]
    if rows.empty:
        raise ValueError(f"No placement rows for strategy {strategy!r}")
    if rows.duplicated(["layer_id", "expert_id"]).any():
        raise ValueError(f"Duplicate expert in {strategy} placement")
    return {(int(r.layer_id), int(r.expert_id)): int(r.gpu_id) for r in rows.itertuples()}


def gpu_metrics(placements: pd.DataFrame, strategy: str, demand_col: str, cfg: C.SimConfig) -> pd.DataFrame:
    """Per-GPU load proxy, expert count, weight residency and feasibility."""
    rows = placements[placements.strategy == strategy]
    n = cfg.num_gpus
    load = rows.groupby("gpu_id")[demand_col].sum().reindex(range(n), fill_value=0).to_numpy(float)
    count = rows.groupby("gpu_id").size().reindex(range(n), fill_value=0).to_numpy()
    speeds = np.asarray(cfg.gpu_speeds, float)
    weight_gb = count * cfg.expert_bytes / C.GB
    out = pd.DataFrame({
        "gpu_id": range(n),
        "speed": speeds,
        "experts": count,
        "assignments": load,
        "normalized_load": load / speeds,
        "weight_gb": weight_gb,
        "slot_capacity": cfg.capacity_slots,
    })
    out["slots_ok"] = out.experts <= cfg.capacity_slots
    if cfg.gpu_memory_gb is not None:
        out["memory_gb"] = cfg.gpu_memory_gb
        out["memory_ok"] = out.weight_gb <= cfg.gpu_memory_gb
    else:
        out["memory_ok"] = True
    out["feasible"] = out.slots_ok & out.memory_ok
    return out


def summary(placements: pd.DataFrame, demand_col: str, cfg: C.SimConfig, strategies=C.STRATEGIES) -> pd.DataFrame:
    """Peak/mean normalized load and imbalance (same definitions as heldout_comparison.csv)."""
    rows = []
    for s in strategies:
        m = gpu_metrics(placements, s, demand_col, cfg)
        mean = m.normalized_load.mean()
        rows.append({
            "strategy": s,
            "peak_load": m.normalized_load.max(),
            "mean_load": mean,
            "imbalance": m.normalized_load.max() / mean if mean > 0 else 1.0,
            "max_experts_per_gpu": int(m.experts.max()),
            "max_weight_gb": float(m.weight_gb.max()),
            "feasible": bool(m.feasible.all()),
        })
    return pd.DataFrame(rows)


def layer_summary(placements: pd.DataFrame, demand_col: str, cfg: C.SimConfig, strategies=None) -> pd.DataFrame:
    """Per-layer view. Layers run one after another and each waits for its slowest GPU, so the sum over layers of
    the slowest GPU's (load / speed) is a latency proxy that whole-model peak load does not capture.

    layer_critical_path  sum over layers of max_g(layer load_g / speed_g)
    layer_lower_bound    the same with each layer's work split exactly in proportion to speed
    mean/max_layer_imbalance  per layer: slowest GPU / that layer's lower bound"""
    strategies = placements.strategy.unique() if strategies is None else strategies
    speeds = np.asarray(cfg.gpu_speeds, float)
    rows = []
    for s in strategies:
        r = placements[placements.strategy == s]
        grid = (r.pivot_table(index="layer_id", columns="gpu_id", values=demand_col, aggfunc="sum")
                .reindex(columns=range(cfg.num_gpus), fill_value=0).fillna(0).to_numpy(float))
        slowest = (grid / speeds).max(axis=1)
        best = grid.sum(axis=1) / speeds.sum()
        ratio = np.divide(slowest, best, out=np.ones_like(slowest), where=best > 0)
        rows.append({"strategy": s, "layer_critical_path": float(slowest.sum()),
                     "layer_lower_bound": float(best.sum()),
                     "mean_layer_imbalance": float(ratio.mean()), "max_layer_imbalance": float(ratio.max())})
    return pd.DataFrame(rows)


def moved_experts(placements: pd.DataFrame, src: str, dst: str) -> pd.DataFrame:
    a, b = layout(placements, src), layout(placements, dst)
    rows = [{"layer_id": k[0], "expert_id": k[1], "src_gpu": a[k], "dst_gpu": b[k]} for k in sorted(a) if a[k] != b[k]]
    return pd.DataFrame(rows, columns=["layer_id", "expert_id", "src_gpu", "dst_gpu"])


def random_baseline(eval_demand, cfg: C.SimConfig, n: int = 10_000, seed: int = 0) -> np.ndarray:
    """Peak normalized load of n RANDOM placements that respect the same slot capacity.

    Used to answer "is the planner better than guessing?": a placement method is only meaningful if it beats
    (almost) all random placements on held-out demand."""
    eval_demand = np.asarray(eval_demand, float)
    speeds = np.asarray(cfg.gpu_speeds, float)
    slots = np.repeat(np.arange(cfg.num_gpus), cfg.capacity_slots)  # every free slot, shuffled
    rng = np.random.default_rng(seed)
    peaks = np.empty(n)
    for i in range(n):
        gpu = rng.permutation(slots)[: len(eval_demand)]
        peaks[i] = (np.bincount(gpu, weights=eval_demand, minlength=cfg.num_gpus) / speeds).max()
    return peaks


def lower_bound(eval_demand, cfg: C.SimConfig) -> float:
    """Best possible peak normalized load: work split exactly in proportion to GPU speed (ignores slot limits,
    so no real placement can do better)."""
    return float(np.sum(eval_demand) / np.sum(cfg.gpu_speeds))


def validate_vs_random(placements: pd.DataFrame, cfg: C.SimConfig, demand_col: str = "test_demand",
                       n: int = 10_000, seed: int = 0) -> dict:
    """Compare each strategy's held-out peak load with random placements, the theoretical best and hindsight."""
    base = placements[placements.strategy == placements.strategy.iloc[0]].sort_values(["layer_id", "expert_id"])
    demand = base[demand_col].to_numpy(float)
    rand = random_baseline(demand, cfg, n, seed)
    lb = lower_bound(demand, cfg)
    hindsight = (np.bincount(assign(demand, "demand_aware", cfg.gpu_speeds, cfg.capacity_slots), weights=demand,
                             minlength=cfg.num_gpus) / np.asarray(cfg.gpu_speeds)).max()
    rows = []
    for s in placements.strategy.unique():
        peak = gpu_metrics(placements, s, demand_col, cfg).normalized_load.max()
        rows.append({"strategy": s, "peak_load": peak, "beats_random_pct": 100 * float((rand > peak).mean()),
                     "gap_to_best_pct": 100 * (peak - lb) / lb})
    return {"table": pd.DataFrame(rows), "random": rand, "lower_bound": lb, "hindsight": float(hindsight),
            "random_best": float(rand.min()), "random_median": float(np.median(rand)), "n": n, "seed": seed}
