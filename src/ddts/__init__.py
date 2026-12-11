"""DDTS 検証: 信号制御の 2 目的最適化で 7 手法（RS, RWS, DDTS, DDTS_fs, DDTS_f3, DDTS_u2, NSGA2）を比べる。

理論は docs/理論.md を参照。各モジュールの役割:
  config        設定ファイル（config/*.json）の読み込み
  problem       SUMO による目的関数、制約、修復、初期点
  history       評価履歴（1 手法 × 1 seed）と CSV 保存
  acquisition   Z スコア、理想点、Chebyshev スカラー化、y の標準化
  surrogate     KMTrainer で y を学習して QUBO 行列 Q を得る
  solver        ソルバー: 古典（信号機ごとのブロック座標降下 + 摂動）/ Amplify AE。make_solver で切り替え
  kernel_qa     カーネル QA 系の最適化ループ（RWS, DDTS, DDTS_fs, DDTS_f3, DDTS_u2）
  random_search RS
  nsga2         NSGA2（重複なし）
  metrics       HV, IGD+, min-max 正規化
"""
