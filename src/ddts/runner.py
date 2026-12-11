"""1 手法 × 1 seed を実行する入口。scripts/run.py から呼ぶ。"""
import os

from . import config as C
from .history import History
from .kernel_qa import KQA_METHODS, run_kernel_qa
from .nsga2 import run_nsga2
from .problem import TrafficProblem, initial_points
from .random_search import run_random_search

METHODS = ("RS",) + KQA_METHODS + ("NSGA2",)


def run(method, seed, n_total=None, results_dir=C.RESULTS_DIR, verbose=True, solver=None):
    """solver: カーネル QA 系のソルバー（"classical" / "amplify_ae"、省くと config）。結果は results_dir/{method}/seed{seed}.csv。初期点は data/init/ に保存して全手法で共有する"""
    assert method in METHODS, f"手法は {METHODS} のどれか"
    pcfg, exp = C.load_problem(), C.load_experiment()
    n_total = n_total or exp["n_total"]
    solver = solver or exp["solver"].get("type", "classical")
    problem = TrafficProblem(pcfg, os.path.join(C.WORK_DIR, f"{method}_seed{seed}" + ("" if solver == "classical" else f"_{solver}")))
    init = initial_points(problem, exp["n_init"], seed, C.INIT_DIR)
    history = History(method, seed, C.result_path(method, seed, results_dir), verbose)

    if method == "RS":
        run_random_search(seed, problem, history, init, exp, n_total)
    elif method == "NSGA2":
        run_nsga2(seed, problem, history, init, exp, n_total)
    else:
        run_kernel_qa(method, seed, problem, history, init, exp, n_total, solver)
    return history
