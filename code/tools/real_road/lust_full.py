"""real_road/lust_full.py: LuST 전체(시 전역) 수요를 오전 구간만 돌려 차량별 실제 경로와 edge 통과 시각을 남긴다.

LuST의 dua.static.sumocfg 설정(정적 신호 tll.static.xml, DUA 경로, 재경로 탐색 확률 0.7, 주기 300 s,
ignore-junction-blocker 20, time-to-teleport 600, max-depart-delay 600)을 명령행으로 옮겨 설치본 sumo로 돌린다.
LuST 폴더(외부 자료)의 xml은 읽기만 하고 그 안의 스크립트나 sumocfg는 실행하지 않는다. 출력은 OUT_DIR에만 쓴다.
local.2(17시 이후)와 검지기, 폴리곤 파일은 오전 구간에 필요 없어 읽지 않는다.

  .venv/Scripts/python.exe code/tools/real_road/lust_full.py --seed 1 --scale 1.0 --out data/real_road_lust/full/q100_s1
출력: vehroute.xml.gz(마지막 경로와 edge별 통과 시각, 끝나지 않은 차량 포함), summary.xml.gz, full.json(설정, 시간).
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

SUMO_HOME = os.environ["SUMO_HOME"]
NO_WINDOW = 0x08000000 if os.name == "nt" else 0
LUST = Path(os.environ.get("LUST_DIR", "LuSTScenario/scenario"))
ROUTES = ["buslines.rou.xml", "DUARoutes/local.0.rou.xml", "DUARoutes/local.1.rou.xml", "transit.rou.xml"]
ADDS = ["vtypes.add.xml", "busstops.add.xml", "tll.static.xml"]
BEGIN, END = 5 * 3600, 9 * 3600 + 1800      # 05:00 ~ 09:30 (기록 창 08:00~09:00보다 넉넉히)


def sumo_bin():
    return os.path.join(SUMO_HOME, "bin", "sumo.exe" if os.name == "nt" else "sumo")


def command(seed, scale, out, begin=BEGIN, end=END):
    return [sumo_bin(), "-n", str(LUST / "lust.net.xml"),
            "-r", ",".join(str(LUST / r) for r in ROUTES), "-a", ",".join(str(LUST / a) for a in ADDS),
            "--begin", str(begin), "--end", str(end), "--step-length", "1",
            "--ignore-junction-blocker", "20", "--time-to-teleport", "600", "--max-depart-delay", "600",
            "--routing-algorithm", "dijkstra", "--device.rerouting.probability", "0.70",
            "--device.rerouting.period", "300", "--device.rerouting.pre-period", "300",
            "--seed", str(seed), "--scale", str(scale),
            "--vehroute-output", str(out / "vehroute.xml.gz"), "--vehroute-output.exit-times", "true",
            "--vehroute-output.last-route", "true", "--vehroute-output.write-unfinished", "true",
            "--summary-output", str(out / "summary.xml.gz"),
            "--no-step-log", "true", "--no-warnings", "true", "--duration-log.statistics", "true",
            "--log", str(out / "sumo.log")]


def run(seed, scale, out_dir, begin=BEGIN, end=END):
    out = Path(out_dir)
    if (out / "full.json").exists():
        return json.loads((out / "full.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    cmd = command(seed, scale, out, begin, end)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
    info = {"seed": seed, "scale": scale, "begin": begin, "end": end, "wall_s": round(time.time() - t, 1),
            "routes": ROUTES, "additional": ADDS, "lust_dir": str(LUST), "cmd": cmd}
    (out / "full.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--begin", type=int, default=BEGIN)
    ap.add_argument("--end", type=int, default=END)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(json.dumps(run(a.seed, a.scale, a.out, a.begin, a.end)))


if __name__ == "__main__":
    main()
