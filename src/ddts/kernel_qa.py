"""カーネル QA 系の最適化ループ: RWS, DDTS, DDTS_fs, DDTS_f3, DDTS_u2（理論.md 3〜6 節）。

1 反復:
  1. Z スコア（全評価点で計算し直す）
  2. 重み w1 ~ U(0,1) を rng_w から 1 回引く
  3. 学習データを作り、KMTrainer で Q を得る
       RWS     : Q = w1·Q(Z1) + (1−w1)·Q(Z2)
       DDTS 系 : y = max_i w_i (Z_i − ũ_i)、Q = Q(標準化した y)
  4. ソルバー（古典 / Amplify AE）で xᵀQx を最小化
  5. 重複・制約違反なら修復 → SUMO で評価
"""
import numpy as np

from . import acquisition as acq
from .history import Timer
from .problem import repair
from .solver import make_solver
from .surrogate import fit_Q

KQA_METHODS = ("RWS", "DDTS", "DDTS_fs", "DDTS_f3", "DDTS_u2")


def ideal_point(method, Z, exp):
    """手法ごとの理想点 ũ と、その記録"""
    d = exp["ddts"]
    if method == "DDTS":
        return acq.ideal_ddts(Z, d["ideal_scale"])
    if method == "DDTS_fs":
        return acq.ideal_front(Z, d["front_k"], d["ideal_scale"])
    if method == "DDTS_f3":
        return acq.ideal_fixed(Z, d["fixed_ideal"])
    if method == "DDTS_u2":
        return acq.ideal_ddts(Z, d["double_scale"])           # ũ = 2·min Z
    raise ValueError(method)


def make_Q(method, X, F, w1, exp):
    """学習して Q を返す。戻り値: (Q, 記録用 dict)"""
    sp = exp["surrogate"]
    fit = lambda y: fit_Q(X, acq.standardize(y), sp["gamma"], sp["beta"], sp["reg_param"])
    Z, m, s = acq.zscore(F)
    info = dict(w1=w1, mu1=m[0], mu2=m[1], sd1=s[0], sd2=s[1])
    if method == "RWS":
        return w1 * fit(Z[:, 0]) + (1 - w1) * fit(Z[:, 1]), info
    u, extra = ideal_point(method, Z, exp)
    y = acq.chebyshev(Z, np.array([w1, 1 - w1]), u)
    info.update(acq.ideal_diagnostics(Z, u), **extra)
    return fit(y), info


def run_kernel_qa(method, seed, problem, history, init, exp, n_total, solver_name=None):
    """init: problem.initial_points の戻り値。history に初期点から順に追加し、評価回数が n_total になるまで回す。
    solver_name: "classical" / "amplify_ae"。省くと config/experiment.json の solver.type"""
    assert method in KQA_METHODS, method
    off = exp["rng_offset"]
    rng_repair = np.random.RandomState(off["repair"] + seed)
    rng_w = np.random.RandomState(off["weight"] + seed)
    rng_solver = np.random.RandomState(off["solver"] + seed)
    solver_name = solver_name or exp["solver"].get("type", "classical")
    solver = make_solver(exp, problem, solver_name)

    for x, res, rinfo in init:
        history.add(x, res, "initial", 0, **rinfo)
    history.save()

    it = 0
    while len(history) < n_total:
        it += 1
        w1 = rng_w.uniform()
        with Timer() as t_fit:
            Q, info = make_Q(method, history.Xa(), history.Fa(), w1, exp)
        with Timer() as t_solve:
            x, e = solver.solve(Q, rng_solver)
        x, rinfo = repair(x, problem.n_tls, history.seen, rng_repair)
        with Timer() as t_sim:
            res = problem.evaluate(x)
        history.add(x, res, "opt", it, solver=solver_name, energy=e, **info, **rinfo,
                    fit_time=t_fit.sec, solve_time=t_solve.sec, sim_time=t_sim.sec)
        history.save()
    return history
