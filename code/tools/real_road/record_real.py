"""real_road/record_real.py: 실제 도로망 시나리오 하나의 궤적을 ReSwipe 기록 형식으로 남긴다.

ReSwipe sim/mobility/record_mobility.py(읽기 전용 원본)를 옮겨 고친 것이다. 달라진 점:
  - 망: 격자를 만들지 않고 주어진 net.xml(실제 도로망)을 그대로 쓴다.
  - 수요: 밀도를 고정하는 경계 보충 대신 make_demand.py가 만든 경로 파일의 출발 시각대로 넣는다.
  - meta.json: "grid" 대신 "graph"(real_net.graph_tables: 교차로, edge 양 끝, 길이, 형상, RSU 교차로)를 둔다.
  - libsumo가 프로젝트 환경에 없어 traci(소켓)로 sumo.exe를 창 없이 띄운다.
같은 점: 1 s 간격, 예열 뒤 기록, 양자화 눈금, traj_XXXXX.npz/vehicles.npz/stats.csv 열, 시간 기준
(궤적 step k = 모의 시각 traj_t0 + k), teleport 끔, Krauss sigma, 속도 계수 1(편차 0),
out_dir + ".tmp"에 쓰고 끝나면 이름을 바꾼다.

  .venv/Scripts/python.exe code/tools/real_road/record_real.py --net NET --routes DIR/routes.rou.xml \
      --env adl_q1800 --seed 1 --warmup 1800 --record 1800 --out data/real_road/mobility/adl/adl_q1800/s1
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter

import numpy as np

SUMO_HOME = os.environ["SUMO_HOME"]
sys.path.insert(0, os.path.join(SUMO_HOME, "tools"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import traci  # noqa: E402
import sumolib  # noqa: E402

import make_demand  # noqa: E402
import real_net  # noqa: E402

C = traci.constants
VARS = [C.VAR_POSITION, C.VAR_SPEED, C.VAR_ANGLE, C.VAR_ACCELERATION,
        C.VAR_ROAD_ID, C.VAR_LANE_INDEX, C.VAR_LANEPOSITION]
SCALE = {"x": 0.25, "y": 0.25, "speed": 0.01, "angle": 0.01, "accel": 0.001, "lanepos": 0.1}   # ReSwipe와 같다
VTYPE = "car"
ENTRY_TRIP = 1          # ReSwipe의 ENTRY_BORDER 자리(경로 파일대로 출발)
NO_WINDOW = 0x08000000 if os.name == "nt" else 0
SOURCE = ("Road network: Eclipse SUMO 1.26.0 tools/game/DRT/osm.net.xml (Berlin-Adlershof), derived from "
          "OpenStreetMap data (c) OpenStreetMap contributors, ODbL 1.0; SUMO is distributed under EPL-2.0.")


def q(v, scale, dtype):
    info = np.iinfo(dtype)
    s = np.rint(np.asarray(v) / scale)
    if s.size and (s.min() < info.min or s.max() > info.max):
        raise ValueError(f"quantization overflow for {dtype} at scale {scale}: [{s.min()}, {s.max()}]")
    return s.astype(dtype)


class Recorder:
    def __init__(self, out_dir, edge_index, chunk_steps):
        self.out_dir, self.edge_index, self.chunk_steps = out_dir, edge_index, chunk_steps
        self.rows, self.n_chunk, self.steps_in_chunk, self.bytes_raw = [], 0, 0, 0

    def add_step(self, step, results):
        n = len(results)
        if n:
            vid = np.fromiter((int(k) for k in results), dtype=np.uint32, count=n)
            vals = list(results.values())
            P, S, A, G, R, L, O = VARS
            num = np.array([(r[P][0], r[P][1], r[S], r[A], r[G], r[L], r[O]) for r in vals], dtype=np.float64)
            edge = np.array([self.edge_index[r[R]] for r in vals], dtype=np.uint16)
            o = np.argsort(vid, kind="stable")
            self.rows.append({
                "step": np.full(n, step, dtype=np.uint32), "vid": vid[o],
                "x": q(num[o, 0] + real_net.XY_OFFSET, SCALE["x"], np.uint16),
                "y": q(num[o, 1] + real_net.XY_OFFSET, SCALE["y"], np.uint16),
                "speed": q(num[o, 2], SCALE["speed"], np.uint16), "angle": q(num[o, 3], SCALE["angle"], np.uint16),
                "accel": q(num[o, 4], SCALE["accel"], np.int16), "edge": edge[o],
                "lane": num[o, 5].astype(np.uint8), "lanepos": q(num[o, 6], SCALE["lanepos"], np.uint16),
            })
        self.steps_in_chunk += 1
        if self.steps_in_chunk >= self.chunk_steps:
            self.flush()

    def flush(self):
        if self.rows:
            arr = {k: np.concatenate([r[k] for r in self.rows]) for k in self.rows[0]}
            self.bytes_raw += sum(a.nbytes for a in arr.values())
            np.savez_compressed(os.path.join(self.out_dir, f"traj_{self.n_chunk:05d}.npz"), **arr)
            self.n_chunk += 1
        self.rows, self.steps_in_chunk = [], 0


def code_hash():
    h = hashlib.sha256()
    for name in (__file__, real_net.__file__, make_demand.__file__):
        with open(name, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


def start_sumo(net, seed, sigma_model):
    port = sumolib.miscutils.getFreeSocketPort()
    cmd = [make_demand.sumo_bin(), "-n", net, "--step-length", "1", "--begin", "0",
           "--time-to-teleport", "-1", "--time-to-teleport.highways", "-1",
           "--collision.action", "warn", "--eager-insert", "true", "--carfollow.model", sigma_model,
           "--seed", str(seed), "--no-step-log", "true", "--no-warnings", "true",
           "--duration-log.disable", "true", "--default.speeddev", "0",
           "--remote-port", str(port), "--num-clients", "1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
    traci.init(port, numRetries=60)
    return proc


def run(a):
    final_out = a.out
    if os.path.exists(final_out):
        raise FileExistsError(final_out)
    out = final_out + ".tmp"
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)

    net = real_net.load(a.net)
    rsus, n_cand = real_net.select_rsus(net, a.rsu_dmin)
    tables = real_net.graph_tables(net, rsus)
    edges = tables["edges"]
    if len(edges) > np.iinfo(np.uint16).max:
        raise ValueError("edge table too large for uint16")
    edge_index = {e: k for k, e in enumerate(edges)}
    normal = [e for k, e in enumerate(edges) if tables["graph"]["edge_pass"][k]]
    trips = make_demand.read_routes(a.routes)
    total_steps = a.warmup + a.record

    proc = start_sumo(a.net, a.seed, a.model)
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
                arr = np.array([counts.get(e, 0) for e in normal], dtype=np.float64)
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
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()

    ids = np.array(sorted(v for v in route_of if v in depart), dtype=np.uint32)
    lens = np.array([len(route_of[int(i)]) for i in ids], dtype=np.uint32)
    np.savez_compressed(os.path.join(out, "vehicles.npz"), vid=ids,
                        depart=np.array([depart[int(i)] for i in ids], dtype=np.int32),
                        arrive=np.array([arrive.get(int(i), -1) for i in ids], dtype=np.int32),
                        entry=np.full(len(ids), ENTRY_TRIP, dtype=np.uint8),
                        route_offsets=np.concatenate([[0], np.cumsum(lens)]).astype(np.uint32),
                        route_edges=np.concatenate([route_of[int(i)] for i in ids]).astype(np.uint16))
    demand = json.loads(open(os.path.join(os.path.dirname(a.routes), "demand.json"), encoding="utf-8").read())
    mean_running = float(np.mean([r[3] for r in rec_rows]))
    meta = {"env": a.env, "density_veh_per_km_lane": mean_running / tables["lane_km"],
            "speed_limit_kmh": a.speed_label, "seed": a.seed, "target_vehicles": None,
            "lane_km": tables["lane_km"], "warmup_s": a.warmup, "record_s": a.record, "step_s": 1.0,
            "status": "ok", "sigma": a.sigma, "max_no_arrival_s": max_no_arrival,
            "saturated": max_no_arrival >= a.saturated_s, "wall_s": round(time.time() - t0, 1),
            "traj_bytes_uncompressed": rec.bytes_raw, "n_chunks": rec.n_chunk, "scale": SCALE,
            "net": a.net, "model": a.model, "traj_t0": a.warmup + 1,
            "rec_mean_speed": float(np.mean([r[0] for r in rec_rows])),
            "rec_halting_frac": float(np.mean([r[1] for r in rec_rows])),
            "rec_arrivals_per_s": float(np.mean([r[2] for r in rec_rows])),
            "rec_mean_running": mean_running, "code": code_hash(), "demand": demand,
            "rsu_rule": {"d_min_m": a.rsu_dmin, "candidates": n_cand,
                         "rule": "max set of signalized or degree>=3 junctions in the largest SCC, pairwise >= d_min"},
            "source": SOURCE, "graph": tables["graph"], "edges": edges}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f)
    with open(os.path.join(out, "measured.json"), "w") as f:
        json.dump({"density": meta["density_veh_per_km_lane"], "speed_kmh": meta["rec_mean_speed"] * 3.6,
                   "note": "density = mean running vehicles / passenger lane-km (junction-internal included)"}, f)
    for attempt in range(5):
        try:
            os.replace(out, final_out)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(2)
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--net", required=True)
    p.add_argument("--routes", required=True)
    p.add_argument("--env", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--warmup", type=int, default=1800)
    p.add_argument("--record", type=int, default=1800)
    p.add_argument("--chunk", type=int, default=60)
    p.add_argument("--saturated-s", type=int, default=600)
    p.add_argument("--sigma", type=float, default=0.5)
    p.add_argument("--model", default="Krauss", choices=["Krauss", "IDM"])
    p.add_argument("--rsu-dmin", type=float, default=600.0, help="RSU 사이 최소 거리 m(2 x 반경 이상)")
    p.add_argument("--speed-label", type=float, default=50.0, help="환경 라벨용 대표 제한속도 km/h")
    p.add_argument("--out", required=True)
    meta = run(p.parse_args())
    print(json.dumps({k: meta[k] for k in ("status", "rec_mean_running", "rec_mean_speed", "rec_halting_frac",
                                           "saturated", "wall_s", "n_chunks")}))


if __name__ == "__main__":
    main()
