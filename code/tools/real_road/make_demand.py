"""real_road/make_demand.py: 실제 도로망의 수요(경로 파일)를 SUMO 설치본의 randomTrips.py로 만든다.

  .venv/Scripts/python.exe code/tools/real_road/make_demand.py --net NET --period 2.0 --seed 1 --end 3600 --out DIR
출력: DIR/trips.xml, DIR/routes.rou.xml(duarouter가 검증한 경로), DIR/demand.json(설정과 대수).
--probe를 주면 기록 없이 sumo만 돌려 주행 대수와 평균 속도의 시간 변화를 DIR/probe.json에 적는다(수요 수준 결정용).

수요 규칙: 출발, 도착 edge는 승용차 도로에서 차로 수에 비례해 뽑고(-L), 망 가장자리 edge에 FRINGE_FACTOR배
가중치를 준다(통과 교통). 출발과 도착은 직선 MIN_DISTANCE m 이상 떨어진다. 출발 시각은 [0, end)에 고르게 무작위다.
창을 띄우지 않도록 하위 프로세스는 CREATE_NO_WINDOW로 시작한다.
"""
import argparse
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SUMO_HOME = os.environ["SUMO_HOME"]
NO_WINDOW = 0x08000000 if os.name == "nt" else 0
FRINGE_FACTOR = 5
MIN_DISTANCE = 500


def sumo_bin(name="sumo"):
    return os.path.join(SUMO_HOME, "bin", name + (".exe" if os.name == "nt" else ""))


def make(net, period, seed, end, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trips, routes = out / "trips.xml", out / "routes.rou.xml"
    cmd = [sys.executable, os.path.join(SUMO_HOME, "tools", "randomTrips.py"), "-n", str(net),
           "-o", str(trips), "-r", str(routes), "--seed", str(seed), "-b", "0", "-e", str(end),
           "-p", str(period), "--random-depart", "-L", "--fringe-factor", str(FRINGE_FACTOR),
           "--min-distance", str(MIN_DISTANCE), "--edge-permission", "passenger", "--validate"]
    with open(out / "randomTrips.log", "w", encoding="utf-8") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
    n_trip = sum(1 for _ in ET.parse(trips).getroot().iter("trip"))
    n_route = sum(1 for _ in ET.parse(routes).getroot().iter("vehicle"))
    info = {"net": str(net), "period_s": period, "veh_per_h": 3600.0 / period, "seed": seed, "end_s": end,
            "fringe_factor": FRINGE_FACTOR, "min_distance_m": MIN_DISTANCE, "trips": n_trip, "routes": n_route,
            "tool": "randomTrips.py --random-depart -L --validate --edge-permission passenger"}
    (out / "demand.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def read_routes(path):
    """routes.rou.xml -> [(depart, id, [edge, ...])], 출발 시각 순."""
    out = []
    for v in ET.parse(path).getroot().iter("vehicle"):
        out.append((float(v.get("depart")), v.get("id"), v.find("route").get("edges").split()))
    out.sort(key=lambda r: (r[0], int(r[1])))
    return out


def probe(net, routes, seed, end, out_dir, sigma=0.5):
    """기록 없이 sumo를 돌려 60 s마다 주행 대수, 평균 속도, 대기(미삽입) 대수를 적는다."""
    out = Path(out_dir)
    summ = out / "probe_summary.xml"
    cmd = [sumo_bin(), "-n", str(net), "-r", str(routes), "--step-length", "1", "--begin", "0", "--end", str(end),
           "--time-to-teleport", "-1", "--seed", str(seed), "--no-step-log", "true", "--no-warnings", "true",
           "--default.speeddev", "0", "--summary-output", str(summ), "--duration-log.disable", "true"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
    rows = []
    for s in ET.parse(summ).getroot().iter("step"):
        t = float(s.get("time"))
        if t % 300 == 0 and t > 0:
            rows.append({"t": t, "running": int(s.get("running")), "waiting": int(s.get("waiting")),
                         "mean_speed": float(s.get("meanSpeed")), "halting": int(s.get("halting")),
                         "arrived": int(s.get("arrived"))})
    summ.unlink()
    (out / "probe.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True)
    ap.add_argument("--period", type=float, required=True, help="차량 한 대당 출발 간격 s(망 전체)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--end", type=int, default=3600)
    ap.add_argument("--out", required=True)
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    info = make(a.net, a.period, a.seed, a.end, a.out)
    print(json.dumps(info))
    if a.probe:
        for r in probe(a.net, Path(a.out) / "routes.rou.xml", a.seed, a.end, a.out):
            print(r)


if __name__ == "__main__":
    main()
