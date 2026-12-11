"""結果の集計: HV（min-max 正規化、参照点 1.1 倍）、IGD+、修復・理想点の記録。

使い方:
  python scripts/evaluate.py                       # config の全手法
  python scripts/evaluate.py RS DDTS DDTS_fs       # 手法を指定（正規化もこの組で行う）
  SEEDS=0,1,2 python scripts/evaluate.py           # seed を指定

図の見た目のオプション:
  --label 手法=表示名   凡例の名前（何回でも指定できる）。例: --label RS=RandomSearch
  --no-ci               95% 信頼区間の帯を描かない
  --no-title            タイトルを描かない
  --ylim 下限 上限       縦軸の範囲。例: --ylim 0 1
  --shift-init          初期点を横軸のマイナス側（−n_init+1〜0）に置き、最適化の 1 回目を横軸 1 にする
  --generation 手法     その手法は世代ごと（集団サイズごと）の点を線でつなぐ。例: --generation NSGA2

出力:
  figures/hv_{手法をつないだ名前}.png    HV の推移（seed 平均と 95% 信頼区間）
  figures/summary_{...}.txt              表（HV、IGD+、修復の回数、理想点を越えた回数）
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ddts import config as C                               # noqa: E402
from ddts import metrics as M                              # noqa: E402

import matplotlib                                          # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                            # noqa: E402
plt.rcParams["font.family"] = ["Hiragino Sans", "Arial Unicode MS", "DejaVu Sans"]

exp = C.load_experiment()
import argparse                                            # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("methods", nargs="*")
ap.add_argument("--label", action="append", default=[], help="手法=表示名")
ap.add_argument("--no-ci", action="store_true")
ap.add_argument("--no-title", action="store_true")
ap.add_argument("--ylim", nargs=2, type=float, default=None)
ap.add_argument("--shift-init", action="store_true")
ap.add_argument("--generation", action="append", default=[])
ap.add_argument("--results_dir", default="results", help="結果のフォルダ名（例: results_1000）")
ap.add_argument("--n", type=int, default=None, help="評価回数（既定は config の n_total）")
args = ap.parse_args()
methods = args.methods or exp["methods"]
LABEL = {m: m for m in methods} | dict(kv.split("=", 1) for kv in args.label)
seeds = [int(s) for s in os.environ["SEEDS"].split(",")] if "SEEDS" in os.environ else exp["seeds"]
N = args.n or int(os.environ.get("N", exp["n_total"]))
RES_DIR = os.path.join(C.ROOT, args.results_dir)
FIG_DIR = C.FIGURES_DIR
TS = [t for t in (50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000) if t <= N] or [N]

# ---- 読み込み ----
df = {}
for m in methods:
    for s in seeds:
        p = C.result_path(m, s, RES_DIR)
        if not os.path.exists(p):
            sys.exit(f"結果がない: {p}")
        d = pd.read_csv(p)
        if len(d) < N:
            sys.exit(f"評価が {len(d)}/{N} 回で未完了: {p}")
        df[(m, s)] = d.iloc[:N]
raw = {k: d[["f1", "f2"]].to_numpy(float) for k, d in df.items()}

# ---- 正規化（比べる全手法 × 全 seed の min・max）と参照点 ----
lo, hi = M.minmax_bounds(list(raw.values()))
G = {k: M.normalize(v, lo, hi) for k, v in raw.items()}
ref = exp["hv"]["ref_scale"] * np.ones(2)                   # 最悪点 (1,1) の 1.1 倍
R = M.front_2d(np.vstack(list(G.values())))                 # IGD+ の基準の前線

H = {m: np.array([M.hv_curve(G[(m, s)], ref) for s in seeds]) for m in methods}
I = {m: np.array([[M.igd_plus(G[(m, s)][:t], R) for t in TS] for s in seeds]) for m in methods}

n = len(seeds)
tq = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
ci = lambda X: tq * X.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros(X.shape[1:])
fmt = lambda X: [f"{a:.4f} ± {b:.4f}" for a, b in zip(X.mean(axis=0), ci(X))]

lines = [f"手法: {methods}   seed: {seeds}",
         f"正規化 min = (f1 {lo[0]:.4f}, f2 {lo[1]:.4f})  max = (f1 {hi[0]:.4f}, f2 {hi[1]:.4f})   参照点 = {tuple(ref)}",
         f"（f1 = −平均車速 [m/s]、f2 = 道路ごとの平均車速の標準偏差）  基準の前線: {len(R)} 点", ""]
lines += ["=== HV（平均 ± 95% 信頼区間の半幅、大きいほど良い）===",
          pd.DataFrame({m: fmt(H[m][:, [t - 1 for t in TS]]) for m in methods}, index=TS).T.to_string(), ""]
lines += ["=== IGD+（平均 ± 95% 信頼区間の半幅、小さいほど良い）===",
          pd.DataFrame({m: fmt(I[m]) for m in methods}, index=TS).T.to_string(), ""]
lines += [f"=== t={N} の seed 別 HV ===", pd.DataFrame({m: H[m][:, -1] for m in methods}, index=seeds).round(4).to_string(), ""]

# ---- 修復と理想点の記録（初期点を除く）----
rec = []
for m in methods:
    o = pd.concat([df[(m, s)] for s in seeds]).query("phase == 'opt'")
    r = dict(手法=m, 評価=len(o), 制約違反=int(o.infeasible.sum()), 重複=int(o.duplicate.sum()),
             反転ビット平均=round(o.n_flip.mean(), 3))
    if "beyond_u1" in o:
        r.update(理想点越えf1=int(o.beyond_u1.sum()), 理想点越えf2=int(o.beyond_u2.sum()))
    if "fallback" in o:
        r.update(前線1点で代用=int(o.fallback.sum()))
    rec.append(r)
lines += ["=== 修復と理想点の記録（最適化中の評価のみ、全 seed の合計）===", pd.DataFrame(rec).fillna("-").to_string(index=False)]

# ---- 出力 ----
os.makedirs(FIG_DIR, exist_ok=True)
name = "_".join(methods) + ("" if N == exp["n_total"] else f"_n{N}")
text = "\n".join(lines)
print(text)
with open(os.path.join(FIG_DIR, f"summary_{name}.txt"), "w", encoding="utf-8") as f:
    f.write(text + "\n")

N0 = exp["n_init"]
x0 = N0 if args.shift_init else 0                          # 横軸 = 評価回数 − x0
x = np.arange(1, N + 1) - x0
fig, ax = plt.subplots(figsize=(10, 6.2))
for i, m in enumerate(methods):
    mu, h = H[m].mean(axis=0), ci(H[m])
    if m in args.generation:                               # 世代の終わり（初期集団 = 第 0 世代を含む）だけを点で描く
        P = exp["nsga2"]["pop_size"]
        idx = np.arange(N0, N + 1, P) - 1
        xs, mu, h = x[idx], mu[idx], h[idx]
        style = dict(marker="o", ms=3.5, lw=1.5)
    else:
        xs, style = x, dict(lw=2)
    if not args.no_ci:
        ax.fill_between(xs, mu - h, mu + h, color=f"C{i}", alpha=0.18)
    ax.plot(xs, mu, color=f"C{i}", label=LABEL[m], **style)
if args.shift_init:
    ax.axvline(0, color="gray", lw=1, ls=":")
ax.set_xlim(1 - x0 if args.shift_init else 0, N - x0)
ax.set_xlabel("Number of evaluations"); ax.set_ylabel("Hypervolume"); ax.grid(ls="--", alpha=0.4); ax.legend(loc="lower right")
if args.ylim:
    ax.set_ylim(*args.ylim)
if not args.no_title:
    ax.set_title(f"HV の推移（{n} seed 平均、帯は 95% 信頼区間）\n正規化: {'・'.join(methods)} の全評価点の min・max、参照点 (1.1, 1.1)")
fig.tight_layout()
out = os.path.join(FIG_DIR, f"hv_{name}" + ("_noci" if args.no_ci else "") + ("_shift" if args.shift_init else "") + ("_gen" if args.generation else "") + ".png")
fig.savefig(out, dpi=130)
print("\n図:", out)
