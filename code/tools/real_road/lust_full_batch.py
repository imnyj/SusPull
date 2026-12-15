"""real_road/lust_full_batch.py: lust_full.run을 (수준, seed) 여러 개에 병렬로 돌린다(창 없음, 끝난 것은 건너뜀).

  .venv/Scripts/python.exe code/tools/real_road/lust_full_batch.py --levels 50,100 --seeds 1,2,3,11,12,13 --jobs 5
진행 기록 data/real_road_lust/full_batch.log, 끝나면 FULL_DONE. 수준 L은 sumo --scale L/100이다.
"""
import argparse
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
LUSTD = HERE.parents[2] / "data" / "real_road_lust"


def say(m):
    with open(LUSTD / "full_batch.log", "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {m}\n")


def one(level, seed):
    import build_lust
    import lust_full
    build_lust.lower()
    info = lust_full.run(seed, level / 100.0, LUSTD / "full" / f"q{level:g}_s{seed}")
    return f"q{level:g} s{seed} scale={info['scale']} wall={info['wall_s']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    (LUSTD / "FULL_DONE").unlink(missing_ok=True)
    tasks = [(float(lv), int(s)) for lv in a.levels.split(",") for s in a.seeds.split(",")]
    say(f"start {tasks}")
    bad = 0
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(one, lv, s): (lv, s) for lv, s in tasks}
        for fu in as_completed(futs):
            try:
                say(fu.result())
            except Exception:
                bad += 1
                say(f"FAIL {futs[fu]}\n{traceback.format_exc()}")
    (LUSTD / "FULL_DONE").write_text(f"bad={bad}", encoding="utf-8")
    say(f"end bad={bad}")


if __name__ == "__main__":
    main()
