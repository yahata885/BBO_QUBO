"""パレート図: 手法ごとの評価点と非支配解（パレートフロント）を描く。

使い方:
  python scripts/plot_pareto.py RWS DDTS_fs --label DDTS_fs=DDTS2
  python scripts/plot_pareto.py RWS DDTS_fs --label DDTS_fs=DDTS2 --n 200     # 最初の 200 評価まで

出力:
  figures/pareto_{手法}_all.png     10 seed の全評価点をまとめた図（薄い点 = 全評価点、線 = まとめたときの非支配解）
  figures/pareto_{手法}_seeds.png   seed ごとの図（各 seed の非支配解）

軸: 横 f1 = −平均車速 [m/s]、縦 f2 = 道路ごとの平均車速の標準偏差 [m/s]。どちらも小さいほど良い（左下が良い）。
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ddts import config as C                     # noqa: E402
from ddts.metrics import front_2d                # noqa: E402

import matplotlib                                # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                  # noqa: E402
plt.rcParams["font.family"] = ["Hiragino Sans", "Arial Unicode MS", "DejaVu Sans"]

exp = C.load_experiment()
ap = argparse.ArgumentParser()
ap.add_argument("methods", nargs="+")
ap.add_argument("--label", action="append", default=[], help="手法=表示名")
ap.add_argument("--n", type=int, default=exp["n_total"], help="各 seed の最初の n 評価を使う（初期点を含む）")
ap.add_argument("--results_dir", default="results", help="結果のフォルダ名（例: results_1000）")
args = ap.parse_args()
LABEL = {m: m for m in args.methods} | dict(kv.split("=", 1) for kv in args.label)
seeds, N0 = exp["seeds"], exp["n_init"]
XL, YL = "f1 = −Average speed [m/s]", "f2 = Std. of edge mean speeds [m/s]"

F = {(m, s): pd.read_csv(C.result_path(m, s, os.path.join(C.ROOT, args.results_dir)))[["f1", "f2"]].to_numpy(float)[:args.n] for m in args.methods for s in seeds}
init = np.vstack([F[(args.methods[0], s)][:N0] for s in seeds])   # 初期点は全手法で共通


def draw_front(ax, P, color, label=None, lw=2):
    """非支配解を点で描き、階段状の線でつなぐ"""
    P = front_2d(P)
    ax.step(P[:, 0], P[:, 1], where="post", color=color, lw=lw, label=label)
    ax.plot(P[:, 0], P[:, 1], "o", color=color, ms=4)
    return len(P)


name = "_".join(args.methods) + ("" if args.n == exp["n_total"] else f"_n{args.n}")
os.makedirs(C.FIGURES_DIR, exist_ok=True)

# ---- 10 seed をまとめた図 ----
fig, ax = plt.subplots(figsize=(8.5, 7))
ax.scatter(init[:, 0], init[:, 1], s=14, c="gray", marker="x", alpha=0.6, label="Initial points")
for i, m in enumerate(args.methods):
    A = np.vstack([F[(m, s)][N0:] for s in seeds])
    ax.scatter(A[:, 0], A[:, 1], s=6, color=f"C{i}", alpha=0.12)
for i, m in enumerate(args.methods):
    k = draw_front(ax, np.vstack([F[(m, s)] for s in seeds]), f"C{i}", LABEL[m])
    print(f"{LABEL[m]}: 10 seed をまとめた非支配解 {k} 点")
ax.set_xlabel(XL); ax.set_ylabel(YL); ax.grid(ls="--", alpha=0.4); ax.legend()
fig.tight_layout(); p = os.path.join(C.FIGURES_DIR, f"pareto_{name}_all.png"); fig.savefig(p, dpi=130); print("図:", p)

# ---- seed ごとの図 ----
allF = np.vstack(list(F.values()))
pad = 0.03 * (allF.max(0) - allF.min(0))
fig, axes = plt.subplots(2, 5, figsize=(20, 8.5), sharex=True, sharey=True)
for ax, s in zip(axes.ravel(), seeds):
    ax.scatter(F[(args.methods[0], s)][:N0, 0], F[(args.methods[0], s)][:N0, 1], s=14, c="gray", marker="x", alpha=0.7)
    for i, m in enumerate(args.methods):
        ax.scatter(F[(m, s)][N0:, 0], F[(m, s)][N0:, 1], s=5, color=f"C{i}", alpha=0.18)
        draw_front(ax, F[(m, s)], f"C{i}", LABEL[m] if s == seeds[0] else None, lw=1.6)
    ax.set_title(f"seed {s}"); ax.grid(ls="--", alpha=0.4)
    ax.set_xlim(allF[:, 0].min() - pad[0], allF[:, 0].max() + pad[0]); ax.set_ylim(allF[:, 1].min() - pad[1], allF[:, 1].max() + pad[1])
for ax in axes[1]:
    ax.set_xlabel(XL)
for ax in axes[:, 0]:
    ax.set_ylabel(YL)
fig.legend(loc="upper center", ncol=len(args.methods), bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.96)); p = os.path.join(C.FIGURES_DIR, f"pareto_{name}_seeds.png"); fig.savefig(p, dpi=110); print("図:", p)
