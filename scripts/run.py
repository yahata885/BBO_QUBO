"""1 手法 × 1 seed を実行する。

使い方:
  python scripts/run.py --method DDTS --seed 0
  python scripts/run.py --method DDTS --seed 0 --n_total 1000 --results_dir results_1000   # 保存先を変える
  AMPLIFY_TOKEN=... python scripts/run.py --method DDTS --seed 0 --solver amplify_ae      # Amplify AE で解く（results_ae/ に保存）

手法: RS, RWS, DDTS, DDTS_fs, DDTS_f3, DDTS_u2, NSGA2
ソルバー: classical（既定）/ amplify_ae。カーネル QA 系（RWS, DDTS 系）だけに効く。
         --solver を省くと config/experiment.json の solver.type
結果: results/{手法}/seed{S}.csv（評価のたびに上書き保存）。amplify_ae で --results_dir を省くと results_ae/
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ddts import config as C          # noqa: E402
from ddts.runner import METHODS, run  # noqa: E402
from ddts.solver import SOLVERS       # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n_total", type=int, default=None, help="総評価回数（既定は config/experiment.json）")
    ap.add_argument("--force", action="store_true", help="完了済みの結果があってもやり直す")
    ap.add_argument("--results_dir", default=None, help="保存先（DDTS検証/ の下のフォルダ名）。既定は results（amplify_ae なら results_ae）")
    ap.add_argument("--solver", choices=SOLVERS, default=None, help="ソルバー（既定は config/experiment.json の solver.type）")
    a = ap.parse_args()

    exp = C.load_experiment()
    solver = a.solver or exp["solver"].get("type", "classical")
    n_total = a.n_total or exp["n_total"]
    suffix = {"classical": "", "amplify_ae": "_ae"}[solver]        # ソルバーごとに保存先を分ける
    out_dir = os.path.join(C.ROOT, a.results_dir or "results" + suffix)
    path = C.result_path(a.method, a.seed, out_dir)
    if os.path.exists(path) and not a.force:
        import pandas as pd
        if len(pd.read_csv(path)) >= n_total:
            print(f"完了済みなので飛ばす: {path}"); sys.exit(0)

    t = time.perf_counter()
    h = run(a.method, a.seed, n_total, out_dir, solver=solver)
    print(f"{a.method} seed{a.seed} [{solver}]: 評価 {len(h)} 回, {time.perf_counter() - t:.0f} 秒 → {h.path}", flush=True)
