"""NSGA2（重複なし）（理論.md 7 節）。

  集団 N = 10、初期集団 = 共通の初期 10 点
  親選択   : 二者トーナメント（復元抽出、(ランク, −混雑距離) が小さい方、同点は先に引いた方）
  交叉     : 一点交叉を必ず行う。切断点 k ~ {1..47}、子 = p1[:k] + p2[k:]（子は 1 個）
  突然変異 : 各ビットを確率 p_mut で反転
  修復     : 既評価点・同世代の子と重複、または制約違反なら修復
  生存選択 : 親 + 子を (ランク, −混雑距離) の昇順に並べて上位 N 個
"""
import numpy as np

from .acquisition import nondominated_mask
from .history import Timer
from .problem import bits_str, repair


def nondominated_rank(F):
    """各個体のランク（0 = 非支配）"""
    F = np.asarray(F, dtype=float)
    rank = np.full(len(F), -1)
    r = 0
    while np.any(rank < 0):
        idx = np.where(rank < 0)[0]
        rank[idx[nondominated_mask(F[idx])]] = r
        r += 1
    return rank


def crowding_distance(F):
    """同じランクの中での混雑距離。両端は ∞、2 個以下なら全部 ∞"""
    F = np.asarray(F, dtype=float)
    n, d = len(F), np.zeros(len(F))
    if n <= 2:
        return np.full(n, np.inf)
    for m in range(F.shape[1]):
        o = np.argsort(F[:, m], kind="stable")
        span = F[o[-1], m] - F[o[0], m]
        d[o[0]] = d[o[-1]] = np.inf
        if span > 0:
            d[o[1:-1]] += (F[o[2:], m] - F[o[:-2], m]) / span
    return d


def rank_and_crowding(F):
    F = np.asarray(F, dtype=float)
    rank = nondominated_rank(F)
    crowd = np.zeros(len(F))
    for r in np.unique(rank):
        i = np.where(rank == r)[0]
        crowd[i] = crowding_distance(F[i])
    return rank, crowd


def run_nsga2(seed, problem, history, init, exp, n_total):
    N, pm = exp["nsga2"]["pop_size"], exp["nsga2"]["p_mut"]
    rng = np.random.RandomState(exp["rng_offset"]["repair"] + seed)
    assert len(init) == N, "初期集団の数は pop_size と同じにする"
    for x, res, rinfo in init:
        history.add(x, res, "initial", 0, **rinfo)
    history.save()

    pop = list(range(len(history)))         # 親集団（history の添字）
    gen = 0
    while len(history) < n_total:
        gen += 1
        F = history.Fa()
        rank, crowd = rank_and_crowding(F[pop])
        key = lambda i: (rank[i], -crowd[i])

        def tournament():
            a, b = rng.randint(0, len(pop), 2)
            return history.X[pop[a if key(a) <= key(b) else b]]

        children = []                        # (x, 修復の記録, 交叉点)
        child_bits = set()
        for _ in range(min(N, n_total - len(history))):
            p1, p2 = tournament(), tournament()
            k = rng.randint(1, problem.n_bits)
            c = np.concatenate([p1[:k], p2[k:]]).astype(int)
            flip = rng.uniform(size=problem.n_bits) < pm
            c[flip] = 1 - c[flip]
            c, rinfo = repair(c, problem.n_tls, history.seen | child_bits, rng)
            children.append((c, rinfo, k, int(flip.sum())))
            child_bits.add(bits_str(c))

        first = len(history)
        for c, rinfo, k, n_mut in children:
            with Timer() as t_sim:
                res = problem.evaluate(c)
            history.add(c, res, "opt", gen, cut=k, n_mut=n_mut, **rinfo, sim_time=t_sim.sec)
        history.save()

        R = pop + list(range(first, len(history)))
        rank, crowd = rank_and_crowding(history.Fa()[R])
        order = sorted(range(len(R)), key=lambda i: (rank[i], -crowd[i]))
        pop = [R[i] for i in order[:N]]
    return history
