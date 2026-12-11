"""ソルバー: xᵀQx を最小にする x を探す（理論.md 3 節の 4.）。2 種類から選べる。

  classical   BlockSolver（下記）。手元で動き、seed で再現できる
  amplify_ae  AmplifyAESolver。Fixstars Amplify AE（クラウド）。制約はペナルティで課す
              → 返す解が制約を破ることがある（そのときは kernel_qa 側の修復で直る）。乱数 seed では再現できない

どちらも solve(Q, rng) → (x, xᵀQx) の形。make_solver(exp, problem, name) で作る。

BlockSolver: 変数を信号機ごとの 3 ビットのブロックに分け、各ブロックは実行可能な 6 通りの中から選ぶ。
そのため返す解は必ず制約を満たす。厳密解の保証はない（局所探索）。

  1. ランダムな初期解を n_restart 個作り、ブロック座標降下で局所最小まで下げる
  2. rounds 回: エネルギー上位 max(n_restart/6, 8) 個を 6 倍に複製し、2〜4 ブロックをランダムに置き換えて再降下、上位 n_restart 個を残す
  3. エネルギー最小の解を返す
"""
import datetime
import itertools
import os

import numpy as np

SOLVERS = ("classical", "amplify_ae")

# 1 信号機の実行可能な 6 通り（000 と 111 以外）
PATTERNS = np.array([p for p in itertools.product([0, 1], repeat=3) if 0 < sum(p) < 3], dtype=float)


def energy(Q, x):
    """x: (R, n)。各行の xᵀQx"""
    return np.einsum("ri,ij,rj->r", x, Q, x)


class BlockSolver:
    def __init__(self, n_blocks=16, block_size=3, n_restart=300, rounds=12, max_sweeps=60):
        assert block_size == 3, "PATTERNS は 3 ビット用"
        self.n_blocks, self.n_restart, self.rounds, self.max_sweeps = n_blocks, n_restart, rounds, max_sweeps
        self.blocks = [np.arange(block_size * b, block_size * (b + 1)) for b in range(n_blocks)]

    def _descend(self, Q, x):
        """ブロック座標降下: 各ブロックを、他のブロックを固定したまま 6 通りから最良のものに替える。変化がなくなるまで"""
        own = [np.einsum("pi,ij,pj->p", PATTERNS, Q[np.ix_(I, I)], PATTERNS) for I in self.blocks]   # ブロック内の項
        for _ in range(self.max_sweeps):
            changed = False
            for b, I in enumerate(self.blocks):
                g = x @ Q[:, I] - x[:, I] @ Q[np.ix_(I, I)]           # 他ブロックからの寄与 (R, 3)。Q が対称なので相互項は 2·g
                e = own[b][None, :] + 2 * g @ PATTERNS.T              # 6 通りそれぞれのエネルギー (R, 6)
                new = PATTERNS[np.argmin(e, axis=1)]
                if (new != x[:, I]).any():
                    changed = True
                    x[:, I] = new
            if not changed:
                break
        return x

    def solve(self, Q, rng):
        """戻り値: (x, エネルギー)"""
        Q = np.asarray(Q, dtype=float)
        assert np.allclose(Q, Q.T), "Q は対称行列である必要がある"
        R, nb = self.n_restart, self.n_blocks
        x = PATTERNS[rng.randint(0, 6, size=(R, nb))].reshape(R, -1)
        x = self._descend(Q, x)
        e = energy(Q, x)
        for _ in range(self.rounds):
            top = np.argsort(e)[:max(R // 6, 8)]
            y = np.repeat(x[top], 6, axis=0)
            for r in range(len(y)):
                for b in rng.choice(nb, size=rng.randint(2, 5), replace=False):
                    y[r, self.blocks[b]] = PATTERNS[rng.randint(0, 6)]
            y = self._descend(Q, y)
            x = np.vstack([x, y]); e = np.concatenate([e, energy(Q, y)])
            keep = np.argsort(e)[:R]
            x, e = x[keep], e[keep]
        j = int(np.argmin(e))
        return x[j].astype(int), float(e[j])


class AmplifyAESolver:
    """Fixstars Amplify AE で xᵀQx を最小化する。

    過去コード（repo-yahata/標準化検証/qa_common.py 等）と同じ Amplify AE サービスを使う。
    あちらは旧名の FixstarsClient + parameters.timeout、こちらは新しい AmplifyAEClient + time_limit_ms（送り先は同じ）。
    目的関数は KMTrainer.to_poly(x) と係数まで一致する（確認済み）。
    制約（各信号機の 3 ビットの和が 1〜2）は amplify.clamp でペナルティにする（greater_equal + less_equal と同じ範囲）。
    ペナルティの重み = penalty_scale · 2·max_i Σ_j |Q_ij|（1 ビット反転で目的が変わりうる量の上限）。
      penalty_scale=None なら重みを設定しない（Amplify の既定 1。過去コードと同じ）。
    返す解: 制約を満たす解のうち最小のもの。なければ制約違反を含めて最小のもの（修復は呼び出し側）。
    """

    def __init__(self, n_blocks=16, block_size=3, time_limit_ms=6000, penalty_scale=1.0,
                 token_env="AMPLIFY_TOKEN", num_gpus=None):
        import amplify
        token = os.environ.get(token_env)
        if not token:
            raise RuntimeError(f"Amplify AE のトークンを環境変数 {token_env} に入れてください")
        self.amplify, self.n_blocks, self.block_size = amplify, n_blocks, block_size
        self.penalty_scale = penalty_scale
        self.client = amplify.AmplifyAEClient()
        self.client.token = token
        self.client.parameters.time_limit_ms = datetime.timedelta(milliseconds=time_limit_ms)
        if num_gpus is not None:
            self.client.parameters.num_gpus = num_gpus

    def solve(self, Q, rng=None):
        """戻り値: (x, エネルギー xᵀQx)。rng は使わない（BlockSolver と同じ形にするための引数）"""
        am = self.amplify
        Q = np.asarray(Q, dtype=float)
        assert np.allclose(Q, Q.T), "Q は対称行列である必要がある"
        n = Q.shape[0]
        assert n == self.n_blocks * self.block_size, (n, self.n_blocks, self.block_size)
        M = am.VariableGenerator().matrix("Binary", n)
        M.quadratic = Q                                         # to_poly() は xᵀQx そのもの（確認済み）
        q = M.variable_array
        w = None if self.penalty_scale is None else self.penalty_scale * 2 * float(np.abs(Q).sum(axis=1).max())
        cons = am.ConstraintList()
        for b in range(self.n_blocks):
            c = am.clamp(am.sum(q[b * self.block_size:(b + 1) * self.block_size]), (1, self.block_size - 1))
            if w is not None:
                c.weight = w
            cons.append(c)
        res = am.solve(am.Model(M, cons), self.client, filter_solution=False)
        sols = list(res.solutions)
        if not sols:
            raise RuntimeError("Amplify AE が解を返さなかった")
        feas = [s for s in sols if s.feasible]
        best = min(feas or sols, key=lambda s: s.objective)
        x = np.array([int(round(best.values[q[i]])) for i in range(n)], dtype=int)
        return x, float(x @ Q @ x)


def make_solver(exp, problem, name=None):
    """exp: config/experiment.json。name を省くと exp["solver"]["type"]（既定 classical）"""
    sv = exp["solver"]
    name = name or sv.get("type", "classical")
    if name == "classical":
        return BlockSolver(problem.n_tls, problem.bits_per_tl, sv["n_restart"], sv["rounds"], sv["max_sweeps"])
    if name == "amplify_ae":
        return AmplifyAESolver(problem.n_tls, problem.bits_per_tl,
                               **{k: v for k, v in sv.get("amplify_ae", {}).items() if not k.startswith("_")})
    raise ValueError(f"ソルバーは {SOLVERS} のどれか: {name}")
