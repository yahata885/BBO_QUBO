"""RS: ランダム探索（理論.md 2 節）。一様ランダムな 48 ビット → 修復 → 評価 を繰り返す。"""
import numpy as np

from .history import Timer
from .problem import random_feasible


def run_random_search(seed, problem, history, init, exp, n_total):
    rng = np.random.RandomState(exp["rng_offset"]["repair"] + seed)
    for x, res, rinfo in init:
        history.add(x, res, "initial", 0, **rinfo)
    history.save()

    it = 0
    while len(history) < n_total:
        it += 1
        x, rinfo = random_feasible(problem.n_bits, problem.n_tls, history.seen, rng)
        with Timer() as t_sim:
            res = problem.evaluate(x)
        history.add(x, res, "opt", it, **rinfo, sim_time=t_sim.sec)
        history.save()
    return history
