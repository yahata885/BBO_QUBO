"""代理モデル: KMTrainer で y を学習し、予測値 xᵀQx の係数行列 Q を返す（理論.md 3 節）。

KMTrainer の性質（理論.md 9 節 B で数値確認済み）:
  - Q は対称行列（対称化は不要）
  - Q は y に線形: Q(a·y1 + b·y2) = a·Q(y1) + b·Q(y2)
  - 定数項がないので、y に定数を足すと最小解が変わる → 平均を引くことが必要
"""
import logging
import warnings

import numpy as np


def fit_Q(X, y, gamma=0.0, beta=0.0, reg_param=1.0):
    from amplify_bbopt import KMTrainer, Dataset
    logging.getLogger("amplify_bbopt").setLevel(logging.WARNING)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tr = KMTrainer()
        tr.gamma, tr.beta, tr.reg_param = gamma, beta, reg_param
        tr.train(Dataset(np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)))
    return np.array(tr.model.coef_matrix, dtype=float)
