"""設定ファイル（config/problem.json, config/experiment.json）の読み込みと、フォルダの場所。"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CONFIG_DIR = os.path.join(ROOT, "config")
RESULTS_DIR = os.path.join(ROOT, "results")
FIGURES_DIR = os.path.join(ROOT, "figures")
LOGS_DIR = os.path.join(ROOT, "logs")
INIT_DIR = os.path.join(ROOT, "data", "init")
WORK_DIR = os.path.join(ROOT, "work")          # SUMO の一時ファイル（消してよい）


def _load(name):
    with open(os.path.join(CONFIG_DIR, name), encoding="utf-8") as f:
        return json.load(f)


def load_problem():
    return _load("problem.json")


def load_experiment():
    return _load("experiment.json")


def result_path(method, seed, results_dir=RESULTS_DIR):
    return os.path.join(results_dir, method, f"seed{seed}.csv")
