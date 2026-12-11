"""評価指標（理論.md 8 節）。

HV:
  1. 比べる全手法 × 全 seed の全評価点から、目的ごとに min（最良）と max（最悪）を取る
  2. f̂ = (f − min) / (max − min)。最良点が (0,0)、最悪点が (1,1)
  3. 参照点 = ref_scale × 最悪点 = (1.1, 1.1)
"""
import numpy as np


def minmax_bounds(arrays):
    """arrays: 目的値の配列 (n, 2) のリスト。全点を合わせた min・max"""
    A = np.vstack(arrays)
    return A.min(axis=0), A.max(axis=0)


def normalize(F, lo, hi):
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    return (np.asarray(F, dtype=float) - lo) / span


def front_2d(G):
    """2 目的の非支配解を f1 昇順で返す（同じ点は 1 つにまとめる）"""
    G = np.asarray(G, dtype=float)
    out, best = [], np.inf
    for g in G[np.lexsort((G[:, 1], G[:, 0]))]:
        if g[1] < best:
            out.append(g); best = g[1]
    return np.array(out).reshape(-1, 2)


def hypervolume(G, ref):
    """正規化済みの点 G の HV（2 目的、最小化）。参照点 ref より悪い点は使わない"""
    G = np.asarray(G, dtype=float)
    G = G[np.all(G < ref, axis=1)]
    h, b = 0.0, ref[1]
    for g1, g2 in front_2d(G):
        h += (ref[0] - g1) * (b - g2)
        b = g2
    return h


def hv_curve(G, ref):
    """t = 1..len(G) のそれぞれで、最初の t 点の HV"""
    G = np.asarray(G, dtype=float)
    return np.array([hypervolume(G[:t], ref) for t in range(1, len(G) + 1)])


def igd_plus(A, R):
    """IGD+: 基準の前線 R の各点から、A の点への距離 √Σ max(a − r, 0)² の最小の平均"""
    A, R = front_2d(A), np.asarray(R, dtype=float)
    d = np.sqrt((np.maximum(A[None, :, :] - R[:, None, :], 0) ** 2).sum(axis=2))
    return float(d.min(axis=1).mean())
