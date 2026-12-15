"""real_road/check_lust.py: LuST 부분 시나리오 기록의 형식과 불변식을 확인한다.

check_real.check(adl과 같은 불변식: 격자 기록과 npz 키·dtype, meta 값 일치, 기록 길이, (step, 차량) 중복 없음,
step별 행 수 = stats.csv 주행 대수, teleport 0, 좌표가 망 안, 차량별 step 연속, 일반 edge 표본이 경로 위,
출발과 도착 사이)를 그대로 부른 뒤, 50 km/h로 고정된 두 한도만 영역의 최고 제한속도로 다시 판정한다.
LuST에만 더하는 검사
  - 모든 경로 edge가 모의 실험 영역 edge이다(잘라 낸 경로만 들어갔다).
  - 기록의 일반 edge 표본이 모두 영역 edge 위다.
  - 실제 출발 시각 >= 경로 파일의 출발 시각, 삽입 대기(pending) 최댓값과 평균 삽입 지연.
  - RSU 교차로가 meta의 graph와 rsu_layout.json에서 같다.
  - 기록 시작(LuST 08:00)과 끝의 주행 대수.

  .venv/Scripts/python.exe code/tools/real_road/check_lust.py SCN_DIR ... [--grid GRID_SCN_DIR]
결과: SCN_DIR/check.json(check_real 결과 + lust 항목). 하나라도 실패하면 종료 코드 1.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_real  # noqa: E402
import make_demand  # noqa: E402

SPEED_ERR = re.compile(r"^(speed above 50 km/h limit|step displacement too large)")


def check(d, grid=None, layout=None):
    r = check_real.check(d, grid)
    meta = json.load(open(os.path.join(d, "meta.json")))
    g = meta["graph"]
    edges = meta["edges"]
    errs = [e for e in r["errors"] if not SPEED_ERR.match(e)]
    lust = {}

    # 영역 edge(일반, 승용차)와 최고 제한속도: 경로에 쓰인 edge에서 읽는다
    veh = np.load(os.path.join(d, "vehicles.npz"))
    used = np.unique(veh["route_edges"].astype(np.int64))
    import sumolib
    net = sumolib.net.readNet(meta["net"], withInternal=False)
    vmax = max(net.getEdge(edges[k]).getSpeed() for k in used)
    lust["route_edges_used"] = int(len(used))
    lust["vmax_route_mps"] = round(vmax, 2)
    if r["speed_max_mps"] > vmax + 0.5:
        errs.append(f"speed above route limit {vmax:.2f}: {r['speed_max_mps']:.2f}")
    if r["step_disp_max_m"] > vmax + 0.5 + 3.2 + 1.0:
        errs.append(f"step displacement too large: {r['step_disp_max_m']:.2f}")

    import lust_cut
    area = lust_cut.area_edges(net, meta["rsu_rule"]["sim_area"])
    off_area = [edges[k] for k in used if edges[k] not in area]
    lust["route_edges_off_area"] = len(off_area)
    if off_area:
        errs.append(f"{len(off_area)} route edges outside sim area")

    # 기록 표본의 일반 edge가 영역 안
    tr, _ = check_real.load_traj(d)
    e_pass = np.asarray(g["edge_pass"], bool)
    rec_e = np.unique(tr["edge"].astype(np.int64)[e_pass[tr["edge"]]])
    bad = [edges[k] for k in rec_e if edges[k] not in area]
    lust["recorded_edges_off_area"] = len(bad)
    if bad:
        errs.append(f"{len(bad)} recorded normal edges outside sim area")

    # 출발 시각: 실제 >= 요청(경로 파일), 삽입 지연
    req = {int(v): t for t, v, _ in make_demand.read_routes(meta["demand"]["routes_file"])}
    dep = veh["depart"].astype(np.int64)
    rq = np.array([req[int(v)] for v in veh["vid"]])
    delay = dep - rq
    lust["insert_delay_mean_s"] = round(float(delay.mean()), 2)
    lust["insert_delay_p99_s"] = round(float(np.percentile(delay, 99)), 2)
    lust["insert_delay_max_s"] = round(float(delay.max()), 2)
    lust["not_inserted"] = int(len(req) - len(veh["vid"]))
    if (delay < -1.0).any():
        errs.append("vehicle departed before its requested time")

    if layout:
        lay = json.loads(Path(layout).read_text(encoding="utf-8"))
        names = [g["nodes"][k] for k in g["rsu_node"]]
        if names != [x["node"] for x in lay["rsus"]]:
            errs.append("RSU junctions differ from rsu_layout.json")
    lust["n_rsu"] = len(g["rsu_node"])
    r.update({"ok": not errs, "errors": errs, "lust": lust})
    with open(os.path.join(d, "check.json"), "w") as f:
        json.dump(r, f, indent=1)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--grid", default=None)
    ap.add_argument("--layout", default=None)
    a = ap.parse_args()
    nbad = 0
    for d in a.dirs:
        res = check(d, a.grid, a.layout)
        nbad += not res["ok"]
        print(d, json.dumps({k: res[k] for k in ("ok", "errors", "running_mean", "rec_mean_speed_mps",
                                                 "density_veh_per_km_lane", "teleports", "collisions", "lust")}))
    sys.exit(1 if nbad else 0)
