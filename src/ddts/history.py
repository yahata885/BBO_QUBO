"""評価履歴（1 手法 × 1 seed）。評価のたびに 1 行を記録し、CSV に保存する。"""
import os
import time

import numpy as np
import pandas as pd

from .problem import bits_str


class History:
    def __init__(self, method, seed, path, verbose=True):
        self.method, self.seed, self.path, self.verbose = method, seed, path, verbose
        self.X, self.F, self.rows = [], [], []
        self.seen = set()            # 評価済みのビット列（重複の判定用）

    def __len__(self):
        return len(self.X)

    def add(self, x, result, phase, iter, **info):
        """result: problem.evaluate の戻り値。info: 手法ごとの記録（重み、理想点、修復の記録など）"""
        x = np.asarray(x, dtype=int)
        b = bits_str(x)
        assert b not in self.seen, "重複した点を評価しようとしている"
        self.X.append(x); self.F.append((result["f1"], result["f2"])); self.seen.add(b)
        self.rows.append(dict(seed=self.seed, method=self.method, eval=len(self.X), iter=iter, phase=phase, x=b, **result, **info))
        if self.verbose and phase != "initial":
            print(f"[{self.method} seed{self.seed}] {len(self.X):4d}  v̄={result['avg_speed']:.3f}  f2={result['f2']:.3f}", flush=True)

    def Xa(self):
        return np.array(self.X, dtype=float)

    def Fa(self):
        return np.array(self.F, dtype=float)

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        pd.DataFrame(self.rows).to_csv(tmp, index=False)
        os.replace(tmp, self.path)          # 途中で止まっても CSV が壊れないように置き換える


class Timer:
    def __enter__(self):
        self.t = time.perf_counter(); return self

    def __exit__(self, *a):
        self.sec = time.perf_counter() - self.t
