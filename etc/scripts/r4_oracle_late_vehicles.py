"""Round 4 4.8(3): Oracle-pull(과 Oracle)의 늦은 진입을 차량 단위로 대조한다.

runs_r4, runs_r4_bh에서 OraclePull, Oracle 단위 중 늦음이 있는 것의 first_late.npz를 읽고, 엔진을 실행 없이 만들어
수요 번호 -> 방문 -> 차량을 찾는다. 경로 확인 시각(veh_t_known)과 진입 시각의 간격을 2 d_b(20 ms)와 견준다.
출력: data/summary/r4_oracle_late_vehicles.csv
  .venv/Scripts/python.exe etc/scripts/r4_oracle_late_vehicles.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from config import load_config  # noqa: E402
from engine import Engine  # noqa: E402
from ldm.layers import layers_from  # noqa: E402
from mobility.extract import load_zone_events  # noqa: E402
from policy.baselines import Oracle, OraclePull  # noqa: E402
from scenario import Scenario  # noqa: E402

LNAME = {2: "T3", 1: "T2"}
cfg = load_config().with_scope("l32")
L = layers_from(cfg)
out = []
for runs in ("runs_r4", "runs_r4_bh"):
    for d in sorted((ROOT / "data" / runs).glob("*__Oracle*__none__s*")):
        if not (d / "DONE").exists():
            continue
        with open(d / "row.csv", newline="", encoding="utf-8") as fh:
            r = next(csv.DictReader(fh))
        if int(float(r["n_late_T3"])) + int(float(r["n_late_T2"])) == 0:
            continue
        p = d.name.split("__")
        env, m, seed = p[0], p[1], int(p[3][1:])
        dist = p[4].split("_")[0][2:] if len(p) > 4 else "fixed"
        rows = np.load(d / "first_late.npz")["rows"]
        ze = load_zone_events(Scenario(cfg.mobility_root, env, seed).zone_file)
        cls = OraclePull if m == "OraclePull" else Oracle
        pol = cls(cfg, L, eps=None, knob=None, predictor=None, rng=np.random.default_rng(0))
        eng = Engine(cfg, L, ze, pol, None, seed)
        for row in rows:
            li, rsu, tid, dem, t_in, delay = int(row[0]), int(row[1]), int(row[2]), int(row[3]), row[4], row[5]
            vi = int(eng.dem_vis[dem])
            g = int(eng.vis_veh[vi])
            tk = float(ze["veh_t_known"][g])
            gap = t_in - tk
            out.append({"runs": runs, "bh_dist": dist, "method": m, "env": env, "seed": seed, "layer": LNAME.get(li, li),
                        "rsu": rsu, "tid": tid, "vid": int(eng.vis_vid[vi]), "t_known": tk, "t_in": t_in,
                        "gap_ms": 1000 * gap, "delay_ms": 1000 * delay, "gap_lt_2db": gap < 0.020,
                        "check_fixed": 1000 * (0.020 - gap) + 1000 * eng.radio[li] if dist == "fixed" else ""})
dst = ROOT / "data" / "summary" / "r4_oracle_late_vehicles.csv"
with open(dst, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
for o in out:
    print(o)
