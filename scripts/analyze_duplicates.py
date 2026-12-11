"""重複の分析（理論.md 9 節 D）。results/ の CSV だけを使う（SUMO は回さない）。

調べること:
  1. いつ起きるか            反復の区間ごとの重複率
  2. どんな点と重複するか    重複先の点が何評価前のものか、その時点の非支配解か、直前の反復の提案と同じ解か
  3. 重みとの関係            w1 の区間ごとの重複率（カーネル QA 系）
  4. 修復した点は役に立つか  重複なしの提案と修復した点で、非支配解になる割合と HV の増え方を比べる

使い方: python scripts/analyze_duplicates.py
出力:   figures/duplicates.txt, figures/duplicates.png
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ddts import config as C                                # noqa: E402
from ddts import metrics as M                               # noqa: E402
from ddts.acquisition import nondominated_mask              # noqa: E402

import matplotlib                                           # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                             # noqa: E402
plt.rcParams["font.family"] = ["Hiragino Sans", "Arial Unicode MS", "DejaVu Sans"]

exp = C.load_experiment()
METHODS = [m for m in exp["methods"] if m != "RS"]          # RS は重複を作らない（修復前は一様ランダム）
SEEDS, N, N0 = exp["seeds"], exp["n_total"], exp["n_init"]
REF = exp["hv"]["ref_scale"] * np.ones(2)

D = {(m, s): pd.read_csv(C.result_path(m, s), dtype={"x": str, "x_before": str}).iloc[:N] for m in exp["methods"] for s in SEEDS}
lo, hi = M.minmax_bounds([d[["f1", "f2"]].to_numpy(float) for d in D.values()])   # evaluate.py と同じ正規化

rows = []
for (m, s), d in D.items():
    if m == "RS":
        continue
    F = M.normalize(d[["f1", "f2"]].to_numpy(float), lo, hi)
    pos = {x: i for i, x in enumerate(d.x)}                 # ビット列 → 評価番号（0 始まり）
    hv_prev = M.hypervolume(F[:N0], REF)
    prev_before = None
    for i in range(N0, len(d)):
        r = d.iloc[i]
        hv_now = M.hypervolume(F[:i + 1], REF)
        nd_now = not np.any(np.all(F[:i] <= F[i], axis=1) & np.any(F[:i] < F[i], axis=1))   # その時点で非支配解になったか
        row = dict(method=m, seed=s, t=i + 1, dup=int(r.duplicate), n_flip=int(r.n_flip),
                   hv_gain=hv_now - hv_prev, entered_front=int(nd_now),
                   w1=r.get("w1", np.nan), same_as_prev=int(r.x_before == prev_before))
        if r.duplicate:
            j = pos[r.x_before]                             # 重複先の評価番号
            row.update(dup_age=i - j, dup_was_front=int(nondominated_mask(F[:i])[j]), dup_was_initial=int(j < N0))
        rows.append(row)
        hv_prev, prev_before = hv_now, r.x_before
R = pd.DataFrame(rows)

# ---------------- 表 ----------------
out = []
pct = lambda v: f"{100 * v:.1f}%"

out.append("=== 1. 反復の区間ごとの重複率（全 seed）===")
bins = [N0, 100, 200, 300, 400, N]
R["区間"] = pd.cut(R.t, bins, labels=[f"{a + 1}-{b}" for a, b in zip(bins[:-1], bins[1:])])
out.append(R.pivot_table(index="method", columns="区間", values="dup", aggfunc="mean", observed=False).reindex(METHODS).map(pct).to_string())

out.append("\n=== 2. どんな点と重複したか（重複した提案のみ）===")
Dp = R[R.dup == 1]
t2 = pd.DataFrame({
    "重複数": Dp.groupby("method").size(),
    "直前の反復と同じ提案": Dp.groupby("method").same_as_prev.mean().map(pct),
    "重複先が非支配解": Dp.groupby("method").dup_was_front.mean().map(pct),
    "重複先が初期点": Dp.groupby("method").dup_was_initial.mean().map(pct),
    "何評価前の点か(中央値)": Dp.groupby("method").dup_age.median(),
    "1評価前の点": Dp.groupby("method").dup_age.apply(lambda a: (a == 1).mean()).map(pct),
}).reindex(METHODS)
out.append(t2.to_string())

out.append("\n=== 3. 重み w1 の区間ごとの重複率（カーネル QA 系）===")
K = R[R.w1.notna()].copy()
K["w1区間"] = pd.cut(K.w1, [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
out.append(K.pivot_table(index="method", columns="w1区間", values="dup", aggfunc="mean", observed=False)
           .reindex([m for m in METHODS if m != "NSGA2"]).map(pct).to_string())

out.append("\n=== 4. 修復した点は役に立ったか（重複なしの提案 vs 重複して修復した点）===")
g = R.groupby(["method", "dup"])
t4 = pd.DataFrame({"評価数": g.size(), "非支配解になった割合": g.entered_front.mean().map(pct),
                   "HV が増えた割合": g.hv_gain.apply(lambda v: (v > 1e-12).mean()).map(pct),
                   "HV の増分の合計(seed平均)": (g.hv_gain.sum() / len(SEEDS)).round(4)})
t4.index = t4.index.set_levels([t4.index.levels[0], ["重複なし", "修復した点"]])
out.append(t4.reindex(METHODS, level=0).to_string())
share = R.groupby("method").apply(lambda x: x.hv_gain[x.dup == 1].sum() / x.hv_gain.sum(), include_groups=False).reindex(METHODS)
out.append("\nHV の増分のうち、修復した点によるもの: " + ", ".join(f"{m} {pct(v)}" for m, v in share.items()))

out.append("\n=== 5. 修復で反転したビット数（重複した提案のみ）===")
out.append(Dp.groupby("method").n_flip.value_counts(normalize=True).unstack(fill_value=0).reindex(METHODS).map(pct).to_string())

text = "\n".join(out)
print(text)
os.makedirs(C.FIGURES_DIR, exist_ok=True)
with open(os.path.join(C.FIGURES_DIR, "duplicates.txt"), "w", encoding="utf-8") as f:
    f.write(text + "\n")

# ---------------- 図: 重複率の推移（50 反復の移動平均）----------------
fig, ax = plt.subplots(figsize=(10, 5))
for i, m in enumerate(METHODS):
    r = R[R.method == m].groupby("t").dup.mean().rolling(50, min_periods=10).mean()
    ax.plot(r.index, 100 * r.values, lw=2, color=f"C{i + 1}", label=m)
ax.set_xlim(N0, N); ax.set_ylim(0, 100); ax.set_xlabel("評価回数"); ax.set_ylabel("重複率 [%]（10 seed、50 反復の移動平均）")
ax.grid(ls="--", alpha=0.4); ax.legend(); ax.set_title("提案が既評価点と重複した割合の推移")
fig.tight_layout(); p = os.path.join(C.FIGURES_DIR, "duplicates.png"); fig.savefig(p, dpi=130)
print("\n図:", p)
