#!/bin/bash
# 全手法 × 全 seed を実行する。完了済みの組は飛ばす（途中で止めても、もう一度実行すれば続きから）。
#
# 使い方:
#   bash scripts/run_all.sh                    # 全手法 × seed 0〜9、同時に 1 本
#   JOBS=4 bash scripts/run_all.sh             # 同時に 4 本
#   METHODS="RS DDTS" SEEDS="0 1" bash scripts/run_all.sh
#   N_TOTAL=1000 RESULTS=results_1000 JOBS=4 bash scripts/run_all.sh   # 評価回数と保存先を変える
#   SOLVER=amplify_ae AMPLIFY_TOKEN=... bash scripts/run_all.sh   # Amplify AE で解く（カーネル QA 系のみ、results_ae/ と logs_results_ae/ に保存）
#
# ログ: logs/{手法}_seed{S}.log（RESULTS を変えたときは logs_{RESULTS}/）
cd "$(dirname "$0")/.."
PY=${PY:-/Users/yahatakensuke/Documents/python/.venv/bin/python}
SOLVER=${SOLVER:-}
if [ "$SOLVER" = "amplify_ae" ]; then
  # ソルバーが効くのはカーネル QA 系だけなので、既定ではそれだけ回し、保存先も分ける
  METHODS=${METHODS:-"RWS DDTS DDTS_fs DDTS_f3 DDTS_u2"}
  RESULTS=${RESULTS:-results_ae}
fi
METHODS=${METHODS:-"RS RWS DDTS DDTS_fs DDTS_f3 DDTS_u2 NSGA2"}
SEEDS=${SEEDS:-"0 1 2 3 4 5 6 7 8 9"}
JOBS=${JOBS:-1}
RESULTS=${RESULTS:-results}
N_TOTAL=${N_TOTAL:-}
if [ "$RESULTS" = "results" ]; then LOGS=logs; else LOGS="logs_$RESULTS"; fi
mkdir -p "$LOGS"
EXTRA="--results_dir $RESULTS"
[ -n "$N_TOTAL" ] && EXTRA="$EXTRA --n_total $N_TOTAL"
[ -n "$SOLVER" ] && EXTRA="$EXTRA --solver $SOLVER"
export LOGS EXTRA

# 初期点を先に seed ごとに 1 回だけ作る（並列実行で同じファイルを同時に書かないように）
for S in $SEEDS; do
  "$PY" -c "
import sys, os; sys.path.insert(0, 'src')
from ddts import config as C
from ddts.problem import TrafficProblem, initial_points
p, e = C.load_problem(), C.load_experiment()
initial_points(TrafficProblem(p, os.path.join(C.WORK_DIR, 'init_seed$S')), e['n_init'], $S, C.INIT_DIR)
print('初期点 seed$S: OK')
" || exit 1
done

for S in $SEEDS; do for M in $METHODS; do echo "$M $S"; done; done |
  xargs -P "$JOBS" -L 1 bash -c '"$0" scripts/run.py --method "$1" --seed "$2" $EXTRA > "$LOGS/$1_seed$2.log" 2>&1 && echo "完了 $1 seed$2" || echo "失敗 $1 seed$2（$LOGS/$1_seed$2.log を確認）"' "$PY"
