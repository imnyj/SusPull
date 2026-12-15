"""real_road/build_lust.py: LuST 부분 시나리오(수요 수준 x seed)를 만든다(재개 가능, 창 없음).

단계(시나리오마다): lust_full(전체 오전 실행, --scale = 수준/100, --seed) -> lust_cut(영역으로 자르기, 07:30~09:00 진입)
-> record_lust(부분 모의 실험과 기록, --seed 같은 값) -> check_lust(검사).
  .venv/Scripts/python.exe code/tools/real_road/build_lust.py --levels 50,100 --seeds 1,2,3,11,12,13 --jobs 6
출력: data/real_road_lust/full/q<수준>_s<seed>/, demand/lux_q<수준>/s<seed>/, mobility/lux/lux_q<수준>/s<seed>/,
진행 기록 build.log, 끝나면 BUILD_DONE(실패가 있으면 BUILD_FAILED). 끝난 단계(full.json, demand.json,
meta.json)는 건너뛴다.
"""
import argparse
import json
import os
import sys
import time
import traceback
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[2]
LUSTD = ROOT / "data" / "real_road_lust"
LUST = Path(os.environ.get("LUST_DIR", "LuSTScenario/scenario"))
NET = str(LUST / "lust.net.xml")
TLL = str(LUST / "tll.static.xml")
LAYOUT = LUSTD / "rsu_layout.json"
T0 = 7 * 3600 + 1800          # 부분 모의 실험 시각 0 = LuST 07:30
WARMUP, RECORD = 1800, 3600   # 기록 = LuST 08:00~09:00
NET_TAG = "lux"


def env_name(level):
    return f"{NET_TAG}_q{level:g}"


def say(msg):
    with open(LUSTD / "build.log", "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}\n")


def lower():
    try:
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except psutil.Error:
        pass


def one(level, seed, ijb):
    lower()
    import check_lust
    import lust_cut
    import lust_full
    import real_net
    import record_lust
    env = env_name(level)
    full = LUSTD / "full" / f"q{level:g}_s{seed}"
    fi = lust_full.run(seed, level / 100.0, full)
    dem = LUSTD / "demand" / env / f"s{seed}"
    if not (dem / "demand.json").exists():
        lay = json.loads(LAYOUT.read_text(encoding="utf-8"))
        inside = lust_cut.area_edges(real_net.load(NET), lay["sim_area"])
        rows, st = lust_cut.cut(full / "vehroute.xml.gz", inside, T0, WARMUP + RECORD)
        lust_cut.write(rows, dem, {"source": "LuST full run cut to sim_area", "full_run": str(full),
                                   "scale": level / 100.0, "seed": seed, "sim_area": lay["sim_area"],
                                   "area_edges": len(inside), "t0_lust_s": T0, "span_s": WARMUP + RECORD,
                                   "routes": len(rows), "full_wall_s": fi["wall_s"], **st})
    out = LUSTD / "mobility" / NET_TAG / env / f"s{seed}"
    if not (out / "meta.json").exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        a = Namespace(net=NET, tll=TLL, layout=str(LAYOUT), routes=str(dem / "routes.rou.xml"), env=env, seed=seed,
                      warmup=WARMUP, record=RECORD, chunk=60, saturated_s=600, sigma=0.5, model="Krauss",
                      ijb=ijb, speed_label=50.0, out=str(out))
        record_lust.run(a)
    r = check_lust.check(str(out), None, str(LAYOUT))
    m = json.loads((out / "meta.json").read_text())
    return (f"{env} s{seed} ok={r['ok']} errors={r['errors']} running={m['rec_mean_running']:.1f} "
            f"v={m['rec_mean_speed']:.2f} halt={m['rec_halting_frac']:.3f} dens={m['density_veh_per_km_lane']:.2f} "
            f"maxNoArr={m['max_no_arrival_s']} full_wall={fi['wall_s']} rec_wall={m['wall_s']} "
            f"ins_delay={r['lust']['insert_delay_mean_s']}"), r["ok"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="100")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--ijb", type=float, default=0.0)
    a = ap.parse_args()
    lower()
    LUSTD.mkdir(parents=True, exist_ok=True)
    for f in ("BUILD_DONE", "BUILD_FAILED"):
        (LUSTD / f).unlink(missing_ok=True)
    tasks = [(float(lv), int(s)) for lv in a.levels.split(",") for s in a.seeds.split(",")]
    say(f"start levels={a.levels} seeds={a.seeds} jobs={a.jobs} ijb={a.ijb}")
    bad = 0
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(one, lv, s, a.ijb): (lv, s) for lv, s in tasks}
        for fu in as_completed(futs):
            lv, s = futs[fu]
            try:
                msg, ok = fu.result()
                bad += not ok
                say(msg)
            except Exception:
                bad += 1
                say(f"FAIL q{lv:g} s{s}\n{traceback.format_exc()}")
    mark = "BUILD_FAILED" if bad else "BUILD_DONE"
    (LUSTD / mark).write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} bad={bad}", encoding="utf-8")
    say(f"end bad={bad}")


if __name__ == "__main__":
    main()
