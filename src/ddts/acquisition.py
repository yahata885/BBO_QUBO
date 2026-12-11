"""獲得関数の部品（理論.md 3〜6 節）。どれも numpy だけで書いた小さな関数なので、手計算と照合しやすい。

  Z スコア       Z = (F − mean F) / std F（母標準偏差、毎反復すべての評価点で計算し直す）
  Chebyshev      y = max_i w_i (Z_i − ũ_i)
  理想点 ũ       DDTS: 1.1·min Z / DDTS_fs: 非支配解の mean − 3·std / DDTS_f3: (−3, −3) / DDTS_u2: 2·min Z
  標準化         ỹ = (y − mean y) / std y
"""
import numpy as np

EPS = 1e-12


def zscore(F):
    """戻り値: (Z, 平均 m, 標準偏差 s)。s ≤ 1e-12 の目的は 1 で割る"""
    F = np.asarray(F, dtype=float)
    m, s = F.mean(axis=0), F.std(axis=0)            # std は ddof=0（母標準偏差）
    s = np.where(s > EPS, s, 1.0)
    return (F - m) / s, m, s


def nondominated_mask(F):
    """非支配解なら True（最小化）。同じ値の点はどちらも非支配として残す"""
    F = np.asarray(F, dtype=float)
    return np.array([not np.any(np.all(F <= f, axis=1) & np.any(F < f, axis=1)) for f in F])


def chebyshev(Z, w, u):
    """y = max_i w_i (Z_i − u_i)"""
    return np.max(np.asarray(w) * (np.asarray(Z) - np.asarray(u)), axis=1)


def standardize(y):
    """ỹ = (y − mean y) / std y。std ≤ 1e-12 なら平均を引くだけ"""
    y = np.asarray(y, dtype=float) - np.mean(y)
    sd = y.std()
    return y / sd if sd > EPS else y


# ---------------- 理想点 ----------------
def ideal_ddts(Z, scale=1.1):
    """DDTS: ũ = scale · min Z（目的ごと、DDTS は scale=1.1、DDTS_u2 は 2）。min Z ≤ 0 なので必ず全点より良い側に来る"""
    return scale * np.asarray(Z).min(axis=0), {}


def ideal_front(Z, k=3.0, fallback_scale=1.1):
    """DDTS_fs: P = Z 空間の非支配解。|P| ≥ 2 なら ũ = mean(P) − k·std(P)（母標準偏差）、|P| = 1 なら fallback_scale · min Z"""
    Z = np.asarray(Z)
    P = Z[nondominated_mask(Z)]
    if len(P) >= 2:
        return P.mean(axis=0) - k * P.std(axis=0), dict(n_nd=len(P), fallback=0)
    return fallback_scale * Z.min(axis=0), dict(n_nd=len(P), fallback=1)


def ideal_fixed(Z, value=(-3.0, -3.0)):
    """DDTS_f3: ũ = (−3, −3) 固定"""
    return np.array(value, dtype=float), {}


def ideal_diagnostics(Z, u):
    """理想点を越えた点があるか（理論.md 9 節 A）の記録"""
    Z, u = np.asarray(Z), np.asarray(u)
    zmin = Z.min(axis=0)
    return dict(u1=u[0], u2=u[1], zmin1=zmin[0], zmin2=zmin[1],
                beyond_u1=int(zmin[0] < u[0]), beyond_u2=int(zmin[1] < u[1]),
                n_beyond=int(np.any(Z < u, axis=1).sum()))
