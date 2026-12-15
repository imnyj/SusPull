"""real_road/record_lust.py: 잘라 낸 LuST 수요로 부분 모의 실험을 돌려 궤적을 ReSwipe 기록 형식으로 남긴다.

record_real.py(adl)와 같은 기록 형식, 양자화, 차량 모형(Krauss sigma 0.5, 속도 계수 1, 편차 0), teleport 끔을 쓴다.
다른 점
  - 망: LuST lust.net.xml 전체를 그대로 읽고 정적 신호(tll.static.xml, LuST dua.static과 같음)를 함께 싣는다.
    차량은 잘라 낸 경로(영역 안)만 다니므로 영역 밖 edge는 비어 있다.
  - RSU: real_net.select_rsus 대신 lust_net.py가 고른 rsu_layout.json의 신호 교차로를 쓴다.
  - 기록 길이: 기본 예열 1800 s + 기록 3600 s(LuST 07:30 시작, 08:00~09:00 기록).
  - ignore_junction_blocker(기본 끔)는 교착이 생길 때만 켜는 선택지다(LuST 원 설정은 20 s).
meta.json의 graph 표는 real_net.graph_tables로 만든다(망 전체 edge 표, 내부 edge 포함).
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import record_real  # noqa: E402  (SUMO_HOME/tools를 sys.path에 넣고 traci, sumolib을 읽는다)
from record_real import SCALE, VARS, VTYPE, Recorder, traci  # noqa: E402
import lust_cut  # noqa: E402
import make_demand  # noqa: E402
import real_net  # noqa: E402

import sumolib  # noqa: E402

C = traci.constants
NO_WINDOW = 0x08000000 if os.name == "nt" else 0
ENTRY_CUT = 2      # 잘라 낸 경로의 진입(영역 경계 또는 영역 안 출발)
SOURCE = ("Road network and traffic demand: Luxembourg SUMO Traffic (LuST) Scenario, L. Codeca et al., "
          "IEEE ITS Magazine 9(2), 2017, MIT license (lust.net.xml, DUARoutes/local.0-1, transit, buslines, "
          "tll.static.xml); morning run of the full scenario cut to a city-centre area.")


def start_sumo(net, tll, seed, model, ijb):
    port = sumolib.miscutils.getFreeSocketPort()
    cmd = [make_demand.sumo_bin(), "-n", net, "-a", tll, "--step-length", "1", "--begin", "0",
           "--time-to-teleport", "-1", "--time-to-teleport.highways", "-1",
           "--collision.action", "warn", "--eager-insert", "true", "--carfollow.model", model,
           "--seed", str(seed), "--no-step-log", "true", "--no-warnings", "true",
           "--duration-log.disable", "true", "--default.speeddev", "0",
           "--remote-port", str(port), "--num-clients", "1"]
    if ijb:
        cmd += ["--ignore-junction-blocker", str(ijb)]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
    traci.init(port, numRetries=120)
    return proc


def code_hash():
    import hashlib
    h = hashlib.sha256()
    for name in (__file__, record_real.__file__, real_net.__file__):
        with open(name, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


def run(a):
    final_out = a.out
    if os.path.exists(final_out):
        raise FileExistsError(final_out)
    out = final_out + ".tmp"
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)

    lay = json.loads(Path(a.layout).read_text(encoding="utf-8"))
    net = real_net.load(a.net)
    rsus = lay["rsus"]
    tables = real_net.graph_tables(net, rsus)
    edges = tables["edges"]
    if len(edges) > np.iinfo(np.uint16).max:
        raise ValueError("edge table too large for uint16")
    edge_index = {e: k for k, e in enumerate(edges)}
    trips = make_demand.read_routes(a.routes)
    total_steps = a.warmup + a.record
    area_set = lust_cut.area_edges(net, lay["sim_area"])      # 잘라 낸 경로와 같은 영역 edge
    area_edges = [k for k, e in enumerate(edges) if e in area_set]
    area_names = [edges[k] for k in area_edges]

    proc = start_sumo(a.net, a.tll, a.seed, a.model, a.ijb)
    try:
        traci.vehicletype.copy("DEFAULT_VEHTYPE", VTYPE)
        traci.vehicletype.setSpeedFactor(VTYPE, 1.0)
        if a.model == "Krauss":
            traci.vehicletype.setImperfection(VTYPE, a.sigma)
        depart, arrive, route_of = {}, {}, {}
        rec = Recorder(out, edge_index, a.chunk)
        stats_f = open(os.path.join(out, "stats.csv"), "w", newline="")
        sw = csv.writer(stats_f)
        sw.writerow(["t", "running", "pending", "mean_speed", "halting_frac", "inserted", "interior", "arrived",
                     "teleports", "collisions", "initial_running", "edge_cv", "step_wall_s"])
        t0 = time.time()
        nxt = no_arrival = max_no_arrival = 0
        rec_rows = []
        for step in range(total_steps):
            ts = time.time()
            n_add = 0
            while nxt < len(trips) and trips[nxt][0] < step + 1:
                _, vid, path = trips[nxt]
                traci.route.add("r" + vid, path)
                traci.vehicle.add(vid, "r" + vid, typeID=VTYPE, depart="now", departLane="best",
                                  departPos="base", departSpeed="max")
                route_of[int(vid)] = [edge_index[e] for e in path]
                nxt += 1
                n_add += 1
            traci.simulationStep()
            now = int(traci.simulation.getTime())
            for v in traci.simulation.getDepartedIDList():
                depart[int(v)] = now
                traci.vehicle.subscribe(v, VARS)
            arrived = traci.simulation.getArrivedIDList()
            for v in arrived:
                arrive[int(v)] = now
            res = traci.vehicle.getAllSubscriptionResults()
            speeds = np.fromiter((r[C.VAR_SPEED] for r in res.values()), dtype=np.float64, count=len(res))
            cv = ""
            if now % 60 == 0:
                counts = Counter(r[C.VAR_ROAD_ID] for r in res.values())
                arr = np.array([counts.get(e, 0) for e in area_names], dtype=np.float64)
                cv = f"{arr.std() / max(arr.mean(), 1e-9):.4f}"
            if step >= a.warmup:
                rec.add_step(step - a.warmup, res)
                rec_rows.append((speeds.mean() if speeds.size else 0.0,
                                 float((speeds < 0.1).mean()) if speeds.size else 0.0, len(arrived), len(res)))
            no_arrival = 0 if arrived else no_arrival + 1
            max_no_arrival = max(max_no_arrival, no_arrival)
            sw.writerow([now, len(res), len(traci.simulation.getPendingVehicles()),
                         f"{speeds.mean() if speeds.size else 0:.3f}",
                         f"{(speeds < 0.1).mean() if speeds.size else 0:.4f}", n_add, 0, len(arrived),
                         traci.simulation.getStartingTeleportNumber(),
                         traci.simulation.getCollidingVehiclesNumber(), 0, cv, f"{time.time() - ts:.4f}"])
        rec.flush()
        stats_f.close()
        traci.close()
    finally:
        if proc.poll() is None:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()

    ids = np.array(sorted(v for v in route_of if v in depart), dtype=np.uint32)
    lens = np.array([len(route_of[int(i)]) for i in ids], dtype=np.uint32)
    np.savez_compressed(os.path.join(out, "vehicles.npz"), vid=ids,
                        depart=np.array([depart[int(i)] for i in ids], dtype=np.int32),
                        arrive=np.array([arrive.get(int(i), -1) for i in ids], dtype=np.int32),
                        entry=np.full(len(ids), ENTRY_CUT, dtype=np.uint8),
                        route_offsets=np.concatenate([[0], np.cumsum(lens)]).astype(np.uint32),
                        route_edges=np.concatenate([route_of[int(i)] for i in ids]).astype(np.uint16))
    demand = json.loads((Path(a.routes).parent / "demand.json").read_text(encoding="utf-8"))
    lane_km_area = sum(tables["graph"]["edge_len"][k] * net.getEdge(edges[k]).getLaneNumber() for k in area_edges) / 1000
    mean_running = float(np.mean([r[3] for r in rec_rows]))
    meta = {"env": a.env, "density_veh_per_km_lane": mean_running / lane_km_area,
            "speed_limit_kmh": a.speed_label, "seed": a.seed, "target_vehicles": None,
            "lane_km": lane_km_area, "lane_km_whole_net": tables["lane_km"],
            "warmup_s": a.warmup, "record_s": a.record, "step_s": 1.0,
            "status": "ok", "sigma": a.sigma, "max_no_arrival_s": max_no_arrival,
            "saturated": max_no_arrival >= a.saturated_s, "wall_s": round(time.time() - t0, 1),
            "traj_bytes_uncompressed": rec.bytes_raw, "n_chunks": rec.n_chunk, "scale": SCALE,
            "net": a.net, "tll": a.tll, "ignore_junction_blocker": a.ijb, "model": a.model,
            "traj_t0": a.warmup + 1,
            "rec_mean_speed": float(np.mean([r[0] for r in rec_rows])),
            "rec_halting_frac": float(np.mean([r[1] for r in rec_rows])),
            "rec_arrivals_per_s": float(np.mean([r[2] for r in rec_rows])),
            "rec_mean_running": mean_running, "code": code_hash(), "demand": demand,
            "rsu_rule": {"d_min_m": lay["d_min"], "candidates": lay["candidates_in_window"],
                         "window": lay["window"], "sim_area": lay["sim_area"],
                         "rule": "lust_net.py: signalized junctions with degree>=3 in the RSU window, pairwise >= d_min, "
                                 "no shared edge; greedy + restarts + 1-swap maximising (count, lanes)"},
            "source": SOURCE, "graph": tables["graph"], "edges": edges}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f)
    with open(os.path.join(out, "measured.json"), "w") as f:
        json.dump({"density": meta["density_veh_per_km_lane"], "speed_kmh": meta["rec_mean_speed"] * 3.6,
                   "note": "density = mean running vehicles / passenger lane-km of the sim area"}, f)
    for attempt in range(5):
        try:
            os.replace(out, final_out)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(2)
    return meta


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--net", required=True)
    p.add_argument("--tll", required=True)
    p.add_argument("--layout", required=True)
    p.add_argument("--routes", required=True)
    p.add_argument("--env", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--warmup", type=int, default=1800)
    p.add_argument("--record", type=int, default=3600)
    p.add_argument("--chunk", type=int, default=60)
    p.add_argument("--saturated-s", type=int, default=600)
    p.add_argument("--sigma", type=float, default=0.5)
    p.add_argument("--model", default="Krauss", choices=["Krauss", "IDM"])
    p.add_argument("--ijb", type=float, default=0.0, help="ignore-junction-blocker s(0 = 끔)")
    p.add_argument("--speed-label", type=float, default=50.0)
    p.add_argument("--out", required=True)
    return p


if __name__ == "__main__":
    m = run(parser().parse_args())
    print(json.dumps({k: m[k] for k in ("status", "rec_mean_running", "rec_mean_speed", "rec_halting_frac",
                                        "saturated", "wall_s", "n_chunks")}))
