"""Request-level simulation of multi-site plans (moeplace/multisite_sim.py) and its agreement with the analytic model."""
import unittest

import numpy as np

from tests.helpers import routing
from moeplace import config as C
from moeplace import multisite as M
from moeplace import multisite_sim as MS
from moeplace import usecases as U

L, K, X = C.NUM_LAYERS, C.TOP_K, C.EXPERTS_PER_LAYER


def two_sites(rtt_ms=60.0, a=5.0e4):
    sites = (M.Site("a"), M.Site("b"))
    devs = (M.Device("a0", 0, 1.0, 1024), M.Device("b0", 1, 2.0, 1024))
    cost = M.CostModel(window_s=900.0, assignments_per_s=a, inter_site_rtt_ms=rtt_ms)
    return M.Topology(sites, devs, cost).validate()


def demand_and_plan(topo, remote_layers=(), tokens=2.0e6):
    """Uniform demand at site a only; experts of `remote_layers` are served from site b, the rest locally."""
    Y = np.zeros((2, L * X))
    Y[0] = tokens * K / X
    primary = np.zeros(L * X, dtype=int)
    for layer in remote_layers:
        primary[layer * X:(layer + 1) * X] = 1
    return Y, M.plan_from_primary(primary, topo)


class TestSampling(unittest.TestCase):
    def test_each_layer_picks_eight_distinct_experts_with_the_given_probabilities(self):
        rng = np.random.default_rng(0)
        pi = rng.dirichlet(np.ones(X)) * K
        pi = np.minimum(pi, 1.0)
        pi = pi / pi.sum() * K
        draws = MS._systematic(pi, 20000, rng)
        self.assertTrue(all(len(set(row)) == K for row in draws[:500]))
        freq = np.bincount(draws.ravel(), minlength=X) / 20000
        np.testing.assert_allclose(freq, pi, atol=0.02)

    def test_poisson_arrivals_match_the_window_rate(self):
        topo = two_sites()
        Y, plan = demand_and_plan(topo)
        jobs = MS.sample_tokens(plan, Y, topo, 5000, seed=1)
        rate = len(jobs.arrival) / (jobs.arrival.max() - jobs.arrival.min())
        self.assertAlmostEqual(rate / (2.0e6 / 900.0), 1.0, delta=0.05)


class TestSimulator(unittest.TestCase):
    def test_one_token_has_no_queueing_and_pays_one_round_trip_per_remote_layer(self):
        topo = two_sites()
        Y, plan = demand_and_plan(topo, remote_layers=(0, 5, 9))
        jobs = MS.sample_tokens(plan, Y, topo, 1, seed=0)
        jobs.arrival, jobs.site = jobs.arrival[:1], jobs.site[:1]
        for f in ("device", "remote", "serve_site"):
            setattr(jobs, f, getattr(jobs, f)[:1])
        sim = MS.simulate(jobs, topo)
        self.assertAlmostEqual(sim["latency"][0], sim["latency_no_wait"][0], places=12)
        network_ms = (sim["latency_no_wait"][0] - sim["latency_local"][0]) * 1e3
        self.assertAlmostEqual(network_ms, 3 * 60.0, delta=0.5)   # 3 remote layers x RTT (+ tiny transfers)

    def test_queueing_never_makes_a_token_faster_and_grows_with_load(self):
        topo = two_sites()
        Y, plan = demand_and_plan(topo, remote_layers=(2,))
        queue = []
        for scale in (0.3, 0.9):
            jobs = MS.sample_tokens(plan, Y, topo, 3000, seed=3, rate_scale=scale * 1.6)
            sim = MS.simulate(jobs, topo)
            self.assertTrue((sim["latency"] >= sim["latency_no_wait"] - 1e-12).all())
            queue.append(MS.summarize(sim, jobs.arrival)["queue_ms"])
        self.assertGreater(queue[1], queue[0])

    def test_device_queue_is_fifo_by_arrival(self):
        """Two tokens on one local device: the later token waits for the earlier one's work, never the reverse."""
        topo = two_sites(a=1.0)                                  # 1 s per assignment on a0: queues are obvious
        Y, plan = demand_and_plan(topo)
        jobs = MS.sample_tokens(plan, Y, topo, 2, seed=0)
        jobs.arrival = np.array([0.0, 0.5])
        jobs.site = np.zeros(2, dtype=int)
        jobs.device, jobs.remote, jobs.serve_site = (getattr(jobs, f)[:1].repeat(2, axis=0)
                                                     for f in ("device", "remote", "serve_site"))
        lat = MS.simulate(jobs, topo)["latency"]
        # token 0: layer 0 runs 0-8 s; token 1 arrives at 0.5 s and queues behind it (8-16 s); token 0's layer 1
        # arrives at 8 s, after token 1's layer 0, so it waits too. The two tokens then alternate on the device.
        self.assertAlmostEqual(lat[0], 2 * L * K - K)             # finishes at 248 s
        self.assertAlmostEqual(lat[1], 2 * L * K - 0.5)           # finishes at 256 s
        self.assertLess(0.0 + lat[0], 0.5 + lat[1])               # FIFO: token 0 always ahead of token 1


class TestAgreementWithAnalyticModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        uc = U.USE_CASES["uc1_multi_region"]
        Y, _ = uc.demand(routing())
        t = uc.train_end + int(Y[uc.train_end:uc.train_end + U.DAY].sum(axis=(1, 2)).argmax())
        cls.topo, cls.Y = uc.topology, Y[t]
        cls.plan = M.plan_sites(cls.Y, cls.topo, **uc.plan_kw())
        cls.ev = M.evaluate(cls.plan, cls.Y, cls.topo, uc.util_cap)
        jobs = MS.sample_tokens(cls.plan, cls.Y, cls.topo, 8000, seed=0)
        cls.sim = MS.summarize(MS.simulate(jobs, cls.topo), jobs.arrival)

    def test_utilisation_and_remote_share_match(self):
        self.assertAlmostEqual(self.sim["device_util_max"], self.ev["rho_compute_max"], delta=0.03)
        self.assertAlmostEqual(self.sim["remote_share"], self.ev["remote_share"], delta=0.002)

    def test_network_latency_matches_the_formula(self):
        L_pred = self.ev["added_latency_ms_per_token"]
        self.assertGreater(L_pred, 0)
        self.assertLess(abs(self.sim["network_ms"] - L_pred) / L_pred, 0.05)

    def test_the_formula_omits_queueing(self):
        self.assertGreater(self.sim["queue_ms"], 0.0)
        self.assertGreater(self.sim["added_ms"], self.ev["added_latency_ms_per_token"] * 0.95)


if __name__ == "__main__":
    unittest.main()
