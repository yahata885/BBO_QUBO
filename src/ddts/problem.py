"""問題: SUMO による目的関数、制約、修復、初期点（理論.md 1 節）。

  x ∈ {0,1}^48（信号機 16 基 × 3 ビット）。ビット 1 = 南北青、0 = 東西青、1 ビット 30 秒。
  制約: 各信号機の 3 ビットが 000 でも 111 でもない。
  f1 = −平均車速 v̄ [m/s]、f2 = 信号間の道路ごとの平均車速の標準偏差。どちらも最小化。
"""
import os
import subprocess
import xml.etree.ElementTree as ET
from itertools import groupby
from xml.dom import minidom

import numpy as np
import pandas as pd

# 信号の現示（南北・東西の 2 方向）
STATE_NS_GREEN = "GGgrrrGGgrrr"     # ビット 1
STATE_EW_GREEN = "rrrGGgrrrGGg"     # ビット 0
STATE_NS_YELLOW = "yyyrrryyyrrr"
STATE_EW_YELLOW = "rrryyyrrryyy"


def bits_str(x):
    return "".join(str(int(b)) for b in x)


# =========================================================
# 制約と修復（理論.md 1.4 節）
# =========================================================
def invalid_tls(x, n_tls):
    """制約違反（000 または 111）の信号機の番号の一覧"""
    p = np.asarray(x).reshape(n_tls, -1)
    return [i for i, row in enumerate(p) if np.all(row == 0) or np.all(row == 1)]


def is_feasible(x, n_tls):
    return len(invalid_tls(x, n_tls)) == 0


def repair(x, n_tls, seen, rng):
    """制約違反と重複の両方がなくなるまで 1 ビットずつ反転する。

    seen: 既評価点のビット列（str）の集合。重複の判定に使う。
    戻り値: (修復後の x, 記録用の dict)
      infeasible       修復前に制約違反だったか
      n_infeasible_tls 修復前に違反していた信号機の数
      duplicate        修復前に既評価点と重複していたか
      n_flip           反転したビットの数
      x_before         修復前の解
    """
    x = np.asarray(x, dtype=int).copy()
    k = len(x) // n_tls
    bad0 = invalid_tls(x, n_tls)
    info = dict(x_before=bits_str(x), infeasible=int(len(bad0) > 0), n_infeasible_tls=len(bad0),
                duplicate=int(bits_str(x) in seen), n_flip=0)
    while True:
        bad = invalid_tls(x, n_tls)
        dup = bits_str(x) in seen
        if not bad and not dup:
            return x, info
        if bad:
            j = int(rng.choice(bad)) * k + int(rng.randint(0, k))   # 違反している信号機の 1 ビット
        else:
            j = int(rng.randint(0, x.size))                         # 重複だけなら 48 ビットのどれか
        x[j] = 1 - x[j]
        info["n_flip"] += 1


def random_feasible(n_bits, n_tls, seen, rng):
    """一様ランダムな 48 ビット → 修復。修復後は実行可能解の上でほぼ一様（理論.md 1.4 節）"""
    return repair(rng.randint(0, 2, n_bits), n_tls, seen, rng)


# =========================================================
# SUMO シナリオ
# =========================================================
def _write_edge_pair(f, a, b, speed, lanes):
    for frm, to in ((a, b), (b, a)):
        f.write(f'    <edge id="edge_{frm}_{to}" from="{frm}" to="{to}" numLanes="{lanes}" speed="{speed}"/>\n')


def _write_routes(path, sc, v):
    """直進のみの交通需要"""
    gx, gy, T = sc["grid_x"], sc["grid_y"], sc["sim_duration"]
    routes = []
    for y in range(gy):
        lr = [f"edge_outer_L_{y}_node_0_{y}"] + [f"edge_node_{x}_{y}_node_{x+1}_{y}" for x in range(gx - 1)] + [f"edge_node_{gx-1}_{y}_outer_R_{y}"]
        rl = [f"edge_outer_R_{y}_node_{gx-1}_{y}"] + [f"edge_node_{x}_{y}_node_{x-1}_{y}" for x in range(gx - 1, 0, -1)] + [f"edge_node_0_{y}_outer_L_{y}"]
        routes += [(lr, sc["period_ew"]), (rl, sc["period_ew"])]
    for x in range(gx):
        td = [f"edge_outer_T_{x}_node_{x}_0"] + [f"edge_node_{x}_{y}_node_{x}_{y+1}" for y in range(gy - 1)] + [f"edge_node_{x}_{gy-1}_outer_B_{x}"]
        dt = [f"edge_outer_B_{x}_node_{x}_{gy-1}"] + [f"edge_node_{x}_{y}_node_{x}_{y-1}" for y in range(gy - 1, 0, -1)] + [f"edge_node_{x}_0_outer_T_{x}"]
        routes += [(td, sc["period_ns"]), (dt, sc["period_ns"])]
    with open(path, "w") as f:
        f.write("<routes>\n")
        f.write(f'    <vType id="car_type" length="{v["length"]}" minGap="{v["min_gap"]}" '
                f'maxSpeed="{v["max_speed"]}" accel="{v["accel"]}" decel="{v["decel"]}"/>\n\n')
        for i, (edges, period) in enumerate(routes):
            f.write(f'    <flow id="flow_{i}" type="car_type" begin="0" end="{T}" period="{period}">'
                    f'<route edges="{" ".join(edges)}"/></flow>\n')
        f.write("</routes>\n")


def generate_scenario(cfg, out_dir):
    """4×4 格子のシナリオ一式を out_dir に作り、sumocfg のパスを返す"""
    sc, v = cfg["scenario"], cfg["vehicle"]
    os.makedirs(out_dir, exist_ok=True)
    gx, gy, L = sc["grid_x"], sc["grid_y"], sc["road_length_m"]
    spd, lanes = sc["edge_speed"], sc["num_lanes"]
    nod, edg = os.path.join(out_dir, "town.nod.xml"), os.path.join(out_dir, "town.edg.xml")
    net, rou, sumocfg = (os.path.join(out_dir, n) for n in ("town.net.xml", "town.rou.xml", "town.sumocfg"))
    with open(nod, "w") as fn, open(edg, "w") as fe:
        fn.write("<nodes>\n"); fe.write("<edges>\n")
        for y in range(gy):
            for x in range(gx):
                nid = f"node_{x}_{y}"
                fn.write(f'    <node id="{nid}" x="{x*L}" y="{(gy-1-y)*L}" type="traffic_light"/>\n')
                if x < gx - 1:
                    _write_edge_pair(fe, nid, f"node_{x+1}_{y}", spd, lanes)
                if y < gy - 1:
                    _write_edge_pair(fe, nid, f"node_{x}_{y+1}", spd, lanes)
        for i in range(gx):
            fn.write(f'    <node id="outer_T_{i}" x="{i*L}" y="{gy*L}" type="priority"/>\n')
            _write_edge_pair(fe, f"outer_T_{i}", f"node_{i}_0", spd, lanes)
            fn.write(f'    <node id="outer_B_{i}" x="{i*L}" y="{-L}" type="priority"/>\n')
            _write_edge_pair(fe, f"outer_B_{i}", f"node_{i}_{gy-1}", spd, lanes)
        for i in range(gy):
            fn.write(f'    <node id="outer_L_{i}" x="{-L}" y="{(gy-1-i)*L}" type="priority"/>\n')
            _write_edge_pair(fe, f"outer_L_{i}", f"node_0_{i}", spd, lanes)
            fn.write(f'    <node id="outer_R_{i}" x="{gx*L}" y="{(gy-1-i)*L}" type="priority"/>\n')
            _write_edge_pair(fe, f"outer_R_{i}", f"node_{gx-1}_{i}", spd, lanes)
        fn.write("</nodes>\n"); fe.write("</edges>\n")
    subprocess.run(["netconvert", "-n", nod, "-e", edg, "-o", net, "--no-turnarounds", "--tls.default-type", "static"],
                   check=True, capture_output=True, text=True)
    _write_routes(rou, sc, v)
    with open(sumocfg, "w") as f:
        f.write(f"""<configuration>
    <input>
        <net-file value="{os.path.basename(net)}"/>
        <route-files value="{os.path.basename(rou)}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="{sc["sim_duration"]}"/>
    </time>
</configuration>""")
    return sumocfg


def bits_to_phases(bits, bit_duration, yellow_duration):
    """1 信号機分のビット列を現示の列に変換する。同じビットが続く部分は 1 つの青にまとめ、切り替わりに黄を入れる"""
    groups = [(b, len(list(g))) for b, g in groupby(bits)]
    phases = []
    for j, (b, cnt) in enumerate(groups):
        ns = b == "1"
        phases.append((STATE_NS_GREEN if ns else STATE_EW_GREEN, cnt * bit_duration))
        if b != groups[(j + 1) % len(groups)][0]:
            phases.append((STATE_NS_YELLOW if ns else STATE_EW_YELLOW, yellow_duration))
    return phases


# =========================================================
# 問題クラス
# =========================================================
class TrafficProblem:
    """1 回の SUMO 実行で (f1, f2) を返す。work_dir を分ければ並列に実行できる。"""

    def __init__(self, cfg, work_dir):
        self.cfg = cfg
        sc, sig = cfg["scenario"], cfg["signal"]
        self.tls_ids = [f"node_{x}_{y}" for y in range(sc["grid_y"]) for x in range(sc["grid_x"])]
        self.n_tls = len(self.tls_ids)
        self.bits_per_tl = sig["bits_per_tl"]
        self.n_bits = self.n_tls * self.bits_per_tl
        self.work_dir = os.path.abspath(work_dir)
        os.environ["SUMO_HOME"] = cfg["sumo_home"]
        os.environ["PATH"] = os.path.join(cfg["sumo_home"], "bin") + os.pathsep + os.environ["PATH"]
        self.sumocfg = generate_scenario(cfg, os.path.join(self.work_dir, "scenario"))

    def evaluate(self, x):
        """戻り値 dict: f1 = −v̄, f2 = 道路ごとの平均車速の標準偏差, avg_speed = v̄, n_edges = f2 に使った道路の数"""
        sc, sig = self.cfg["scenario"], self.cfg["signal"]
        bits, k, T = bits_str(x), self.bits_per_tl, sc["sim_duration"]
        add = os.path.join(self.work_dir, "tls.add.xml")
        edge_out = os.path.join(self.work_dir, "edgedata.xml")
        sum_out = os.path.join(self.work_dir, "summary.xml")

        root = ET.Element("additional")
        for i, tid in enumerate(self.tls_ids):
            tl = ET.SubElement(root, "tlLogic", id=tid, type="static", programID="opt_program", offset="0")
            for state, dur in bits_to_phases(bits[i * k:(i + 1) * k], sig["bit_duration"], sig["yellow_duration"]):
                ET.SubElement(tl, "phase", duration=str(dur), state=state)
        ET.SubElement(root, "edgeData", id="ed", file=edge_out, period=str(T))
        with open(add, "w") as f:
            f.write(minidom.parseString(ET.tostring(root)).toprettyxml(indent="    "))

        cmd = ["sumo", "-c", self.sumocfg, "--additional-files", add, "--summary-output", sum_out,
               "--time-to-teleport", str(self.cfg["sumo"]["time_to_teleport"]), "--end", str(T),
               "--no-warnings", "true", "--no-step-log", "true"]
        subprocess.run(cmd, check=True, capture_output=True, text=True)

        # f2: 信号間の道路（両端が信号機）の平均車速。車両が通らなかった道路は speed が出ないので除く
        speeds = [float(e.get("speed")) for e in ET.parse(edge_out).getroot().iter("edge")
                  if e.get("id").startswith("edge_node_") and e.get("id").count("node_") == 2 and e.get("speed") is not None]
        # f1: 走行中の車両がいる各時刻の平均車速を、時間で平均
        ms = [float(s.get("meanSpeed")) for s in ET.parse(sum_out).getroot().iter("step")
              if int(s.get("running")) > 0 and s.get("meanSpeed") is not None]
        v = float(np.mean(ms)) if ms else 0.0
        return dict(f1=-v, f2=float(np.std(speeds)), avg_speed=v, n_edges=len(speeds))


def initial_points(problem, n, seed, cache_dir):
    """全手法で共通の初期点 n 個（理論.md 1.3 節）。評価結果は cache_dir/init_seed{seed}.csv に保存して使い回す。

    戻り値: [(x, 評価結果 dict, 修復の記録 dict), ...]
    """
    rng = np.random.RandomState(seed)
    seen, pts = set(), []
    for _ in range(n):
        x, rinfo = random_feasible(problem.n_bits, problem.n_tls, seen, rng)
        seen.add(bits_str(x)); pts.append((x, rinfo))

    path = os.path.join(cache_dir, f"init_seed{seed}.csv")
    cache = {}
    if os.path.exists(path):
        c = pd.read_csv(path, dtype={"x": str})
        cache = {r.x: dict(f1=r.f1, f2=r.f2, avg_speed=r.avg_speed, n_edges=int(r.n_edges)) for r in c.itertuples()}
    out = [(x, cache.get(bits_str(x)) or problem.evaluate(x), rinfo) for x, rinfo in pts]
    if any(bits_str(x) not in cache for x, _ in pts):
        os.makedirs(cache_dir, exist_ok=True)
        pd.DataFrame([dict(x=bits_str(x), **r) for x, r, _ in out]).to_csv(path, index=False)
    return out
