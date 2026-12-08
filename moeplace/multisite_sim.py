"""Request-level simulation of a multi-site plan, used to validate the analytic model in multisite.py.

Why this module exists (Initial Implementation feedback): the analytic model predicts the added latency per token
as L = 16 * RTT * (1 - (1 - r_s)^8) and the bottleneck utilisation J, but it has no queueing and assumes the 8
experts of a layer are remote independently. This module simulates individual tokens through the same plan so the
prediction can be compared with a simulated measurement, use case by use case.

Model (all hardware HYPOTHETICAL, the same CostModel parameters the analytic model uses)
  * Tokens of site s arrive as a Poisson process with rate V_s / (128 * W) tokens per second.
  * Per layer, a token selects 8 distinct experts. Each expert's inclusion probability is exactly
    Y[s, e] / tokens_s (systematic sampling over a random order), so the simulated marginals equal the demand the
    analytic model uses. Real per-token co-selection is not in the measured profiles, so it is not modelled.
  * Each selected expert is served by plan.serve[s, e]. The experts a token sends to one device in a layer form
    one task of n x (1 / (speed * assignments_per_s)), queued FIFO on the device (as in simulator.py). A remote
    task first crosses the directed WAN link (s -> serving site), a FIFO queue with service
    n x activation_bytes / bandwidth, and pays RTT/2; its result crosses the reverse link and pays RTT/2 again.
    Intra-site transfers are ignored, as in the analytic model.
  * Layer l+1 starts when all 8 jobs of layer l are back (as in simulator.py).

`simulate` is a discrete-event simulation (event heap, FIFO queues), the same style as simulator.py.

Outputs per token (ms): total latency T, the same token without any waiting T0, and the same token with every
expert local and no waiting T_local. Then  network part = T0 - T_local  (what L predicts) and
queueing part = T - T0  (what the analytic model omits).
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from . import config as C
from . import multisite as M

L_, K_ = C.NUM_LAYERS, C.TOP_K
PER_TOKEN = L_ * K_


@dataclass
class Jobs:
    """One row per (token, layer, slot). Times in seconds."""
    arrival: np.ndarray        # (N,) token arrival time
    site: np.ndarray           # (N,) origin site of the token
    device: np.ndarray         # (N, L, K) serving device
    remote: np.ndarray         # (N, L, K) bool
    serve_site: np.ndarray     # (N, L, K)


def sample_tokens(plan: M.Plan, Y: np.ndarray, topo: M.Topology, n_tokens: int, seed: int = 0,
                  rate_scale: float = 1.0) -> Jobs:
    """Sample n_tokens tokens (split across sites by volume) with Poisson arrivals at the window's rates."""
    rng = np.random.default_rng(seed)
    Y = np.asarray(Y, float)
    S, E = Y.shape
    V = Y.sum(axis=1)
    tokens_per_window = V / PER_TOKEN
    lam = tokens_per_window / topo.cost.window_s * rate_scale        # tokens per second per site
    total_rate = lam.sum()
    duration = n_tokens / total_rate
    arrivals, sites = [], []
    for s in range(S):
        if lam[s] <= 0:
            continue
        n = rng.poisson(lam[s] * duration)
        arrivals.append(np.sort(rng.uniform(0, duration, n)))
        sites.append(np.full(n, s))
    arrival = np.concatenate(arrivals)
    site = np.concatenate(sites)
    order = np.argsort(arrival, kind="stable")
    arrival, site = arrival[order], site[order]
    N = len(arrival)
    experts = np.zeros((N, L_, K_), dtype=np.int64)
    for s in range(S):
        idx = np.flatnonzero(site == s)
        if len(idx) == 0:
            continue
        pi = Y[s].reshape(L_, C.EXPERTS_PER_LAYER) / tokens_per_window[s]   # inclusion probabilities, rows sum 8
        pi = np.minimum(pi, 1.0)
        pi = pi / pi.sum(axis=1, keepdims=True) * K_
        for layer in range(L_):
            experts[idx, layer] = layer * C.EXPERTS_PER_LAYER + _systematic(pi[layer], len(idx), rng)
    device = plan.serve[site[:, None, None], experts]
    serve_site = topo.site_of[device]
    remote = serve_site != site[:, None, None]
    return Jobs(arrival, site, device, remote, serve_site)


def _systematic(pi: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """n draws of K distinct items with inclusion probabilities pi (sum K, each <= 1): systematic sampling over a
    fresh random order per draw. Returns (n, K) item indices."""
    m = len(pi)
    perm = np.argsort(rng.random((n, m)), axis=1)
    cum = np.cumsum(pi[perm], axis=1)                     # (n, m), ends at K
    u = rng.random((n, 1))
    targets = u + np.arange(K_)[None, :]                  # (n, K) points in [0, K)
    pos = np.empty((n, K_), dtype=np.int64)
    for i in range(K_):                                   # first position whose cumulative sum exceeds the target
        pos[:, i] = (cum <= targets[:, [i]]).sum(axis=1)
    pos = np.minimum(pos, m - 1)
    return np.take_along_axis(perm, pos, axis=1)


def simulate(jobs: Jobs, topo: M.Topology, service_scale: float = 1.0) -> dict:
    """Discrete-event simulation of all tokens. Every device and every directed WAN link is a FIFO queue; events are
    processed in time order, so each resource is reserved in order of arrival. As in simulator.py, the experts a
    token sends to the same device in one layer form one task (n x service time) and one transfer each way
    (n x activation bytes). Local tasks are reserved at the layer start (the current event time); a remote task
    needs an event when it reaches the device and one when its result enters the return link.
    Returns per-token arrays in seconds."""
    c = topo.cost
    G, S = topo.n_devices, topo.n_sites
    N = len(jobs.arrival)
    comp_g = (1.0 / (topo.speeds * c.assignments_per_s) * service_scale).tolist()
    xfer = c.activation_bytes / (c.inter_site_gb_per_s * C.GB) * service_scale
    half = c.inter_site_rtt_ms / 2000.0
    site_of = topo.site_of.tolist()
    free = [0.0] * (G + S * S)
    device = jobs.device.tolist()
    site = jobs.site.tolist()
    arrival = jobs.arrival.tolist()
    heap = [(arrival[i], i, 0, -1, 0, 0) for i in range(N)]  # (time, token, layer, device, n, kind) 0=layer 1=dev 2=back
    heapq.heapify(heap)
    pending = [0] * N
    layer_end = [0.0] * N
    end = [0.0] * N
    push, pop = heapq.heappush, heapq.heappop
    while heap:
        t, i, layer, g, n, kind = pop(heap)
        if kind == 0:
            if layer == L_:
                end[i] = t
                continue
            si = site[i]
            groups: dict[int, int] = {}
            for g2 in device[i][layer]:
                groups[g2] = groups.get(g2, 0) + 1
            le = t
            n_remote = 0
            for g2, n2 in groups.items():
                if site_of[g2] != si:
                    res = G + si * S + site_of[g2]
                    st = t if t > free[res] else free[res]
                    free[res] = st + n2 * xfer
                    push(heap, (st + n2 * xfer + half, i, layer, g2, n2, 1))
                    n_remote += 1
                else:
                    st = t if t > free[g2] else free[g2]
                    free[g2] = done = st + n2 * comp_g[g2]
                    if done > le:
                        le = done
            layer_end[i] = le
            pending[i] = n_remote
            if n_remote == 0:
                push(heap, (le, i, layer + 1, -1, 0, 0))
        elif kind == 1:
            st = t if t > free[g] else free[g]
            free[g] = done = st + n * comp_g[g]
            push(heap, (done, i, layer, g, n, 2))
        else:
            res = G + site_of[g] * S + site[i]
            st = t if t > free[res] else free[res]
            free[res] = st + n * xfer
            done = st + n * xfer + half
            if done > layer_end[i]:
                layer_end[i] = done
            pending[i] -= 1
            if pending[i] == 0:
                push(heap, (layer_end[i], i, layer + 1, -1, 0, 0))
    latency = np.array(end) - jobs.arrival
    comp = np.array(comp_g)[jobs.device]                                         # (N, L, K)
    n_same = (jobs.device[..., :, None] == jobs.device[..., None, :]).sum(axis=-1)  # slots sharing the device
    task = n_same * comp
    no_wait = (task + jobs.remote * (2 * (n_same * xfer + half))).max(axis=2).sum(axis=1)
    local = task.max(axis=2).sum(axis=1)
    duration = jobs.arrival.max() - jobs.arrival.min() if N > 1 else 1.0
    busy = np.bincount(jobs.device.ravel(), weights=comp.ravel(), minlength=G)
    return {"latency": latency, "latency_no_wait": no_wait, "latency_local": local,
            "device_util": busy / duration, "remote": jobs.remote}


def summarize(sim: dict, arrival: np.ndarray, trim: float = 0.1) -> dict:
    """Mean per-token components in ms over the middle (1 - 2 * trim) of arrivals (warm-up and drain removed)."""
    n = len(arrival)
    keep = slice(int(n * trim), int(n * (1 - trim)))
    T = sim["latency"][keep] * 1e3
    T0 = sim["latency_no_wait"][keep] * 1e3
    TL = sim["latency_local"][keep] * 1e3
    net = T0 - TL
    q = T - T0
    return {
        "tokens": int(len(T)),
        "network_ms": float(net.mean()), "network_ms_se": float(net.std(ddof=1) / np.sqrt(len(net))),
        "queue_ms": float(q.mean()), "queue_ms_p95": float(np.percentile(q, 95)),
        "added_ms": float((T - TL).mean()), "added_ms_p95": float(np.percentile(T - TL, 95)),
        "latency_ms_p50": float(np.percentile(T, 50)), "latency_ms_p95": float(np.percentile(T, 95)),
        "remote_share": float(sim["remote"][keep].mean()),
        "device_util_max": float(sim["device_util"].max()),
    }


def analytic_queue_ms(plan: M.Plan, Y: np.ndarray, topo: M.Topology, service_scale: float = 1.0) -> float:
    """A queue-aware correction to the analytic model: M/D/1 mean wait on each device (Pollaczek-Khinchine with
    deterministic service), weighted by where a layer's slowest job is likely to be: per layer we add the largest
    expected wait among the devices that serve the site's demand, weighted by demand. Returns ms per token."""
    c = topo.cost
    Y = np.asarray(Y, float)
    load = np.zeros(topo.n_devices)
    np.add.at(load, plan.serve.ravel(), Y.ravel())
    s = 1.0 / (topo.speeds * c.assignments_per_s) * service_scale
    rho = load / (topo.speeds * c.assignments_per_s * c.window_s)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(rho < 1, rho * s / (2 * (1 - rho)), np.inf)
    total = 0.0
    V = Y.sum(axis=1)
    for st in range(Y.shape[0]):
        if V[st] <= 0:
            continue
        per_layer = 0.0
        Ys = Y[st].reshape(L_, C.EXPERTS_PER_LAYER)
        serve = plan.serve[st].reshape(L_, C.EXPERTS_PER_LAYER)
        for layer in range(L_):
            used = Ys[layer] > 0
            per_layer += w[serve[layer][used]].max() if used.any() else 0.0
        total += V[st] * per_layer
    return float(total / V.sum() * 1e3)
