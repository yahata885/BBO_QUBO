# BBO_QUBO検証

信号制御（4×4 格子、信号機 16 基 × 3 ビット）の 2 目的最適化で、7 手法を比べる。

- f1 = −平均車速 [m/s]、f2 = 道路ごとの平均車速の標準偏差（どちらも最小化）
- 評価回数 500（初期 10 点を含む）× seed 0〜9

理論（各手法の式）は [docs/理論.md](docs/理論.md) を参照。

## 手法

| 名前 | 内容 |
|---|---|
| RS | ランダム探索 |
| RWS | ランダム重み付き和（目的ごとに学習し、Q を重みで足す） |
| DDTS | Chebyshev、理想点 1.1·min Z |
| DDTS_fs | Chebyshev、理想点 = 非支配解の平均 − 3·標準偏差（前線−3σ） |
| DDTS_f3 | Chebyshev、理想点 (−3, −3) 固定 |
| DDTS_u2 | Chebyshev、理想点 2·min Z（DDTS の理想点を 2 倍） |
| NSGA2 | NSGA-II（重複なし） |

## フォルダ

```
config/      problem.json（問題設定）、experiment.json（評価回数・seed・各手法のパラメータ）
docs/        理論.md
src/ddts/    コード本体（各ファイルの役割は src/ddts/__init__.py）
scripts/     run.py（1 手法 × 1 seed）、run_all.sh（全部）、evaluate.py（HV・IGD+・図）
data/init/   全手法で共通の初期点（自動で作られる）
results/     結果 CSV: results/{手法}/seed{S}.csv
figures/     evaluate.py が出す図と表
logs/        実行ログ
work/        SUMO の一時ファイル（消してよい）
```

## 準備（別の PC で動かすとき）

1. SUMO **1.26.0** を入れる（版が違うと結果が変わる）
2. `config/problem.json` の `sumo_home` を、その PC の SUMO の場所に書き換える（今は Mac の `/Library/Frameworks/EclipseSUMO.framework/Versions/1.26.0/EclipseSUMO`）
3. Python の環境を作る（作成時は Python 3.13.7）

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt          # Windows は .venv\Scripts\pip
```

4. `run_all.sh` は既定で Mac の Python を使うので、`PY=.venv/bin/python bash scripts/run_all.sh` のように指定する

結果（results/, figures/, logs/）と SUMO の一時ファイル（work/）は GitHub に上げていない（.gitignore）。

## 実行

```bash
PY=/Users/yahatakensuke/Documents/python/.venv/bin/python   # 別の PC では PY=.venv/bin/python
$PY scripts/run.py --method DDTS --seed 0          # 1 本
JOBS=4 bash scripts/run_all.sh                    # 全手法 × 全 seed（完了済みは飛ばす）
$PY scripts/evaluate.py                           # 集計と図
```

### ソルバーの切り替え（古典 / Amplify AE）

カーネル QA 系（RWS, DDTS 系）で xᵀQx を解くソルバーを選べる。RS と NSGA2 には関係しない。

| ソルバー | 内容 |
|---|---|
| `classical`（既定） | BlockSolver。信号機ごとのブロック座標降下 + 摂動。手元で動き、seed で再現できる |
| `amplify_ae` | Fixstars Amplify AE（クラウド）。制約（各信号機のビット和 1〜2）はペナルティ。seed では再現できない |

```bash
export AMPLIFY_TOKEN=...                                           # Amplify AE のトークン
$PY scripts/run.py --method DDTS --seed 0 --solver amplify_ae      # 結果は results_ae/
SOLVER=amplify_ae JOBS=4 bash scripts/run_all.sh                   # カーネル QA 系 × 全 seed → results_ae/
```

既定のソルバーは `config/experiment.json` の `solver.type` でも変えられる。AE の設定（`time_limit_ms` 既定 6000、ペナルティ重みの倍率 `penalty_scale`、トークンを読む環境変数 `token_env`）は同じファイルの `solver.amplify_ae`。`penalty_scale` を `null` にすると制約の重みは Amplify の既定（1）になり、過去コード（repo-yahata/標準化検証/qa_common.py）と同じ設定になる。
AE の結果の集計は `$PY scripts/evaluate.py --results_dir results_ae`（図は figures/ に上書きされるので注意）。

## 結果 CSV の主な列

| 列 | 意味 |
|---|---|
| f1, f2, avg_speed | 目的値（f1 = −avg_speed） |
| n_edges | f2 に使った道路の数 |
| infeasible, n_infeasible_tls | 修復前に制約違反だったか、違反した信号機の数 |
| duplicate | 修復前に既評価点と重複していたか |
| n_flip, x_before | 修復で反転したビット数、修復前の解 |
| w1 | 重み（カーネル QA 系） |
| u1, u2, zmin1, zmin2 | 理想点と min Z（DDTS 系） |
| beyond_u1, beyond_u2, n_beyond | 理想点を越えた点があるか（理論.md 9 節 A） |
| n_nd, fallback | 非支配解の数、前線が 1 点で 1.1·min Z を使ったか（DDTS_fs） |
| energy | ソルバーが返した解の xᵀQx |
| solver | 使ったソルバー（classical / amplify_ae） |
