"""real_road/run_lust.py: LuST 부분 시나리오에서 기존 run.main()을 그대로 돌린다(덧씌움만, 기존 code/ 파일은 그대로).

  .venv/Scripts/python.exe code/tools/real_road/run_lust.py --envs lux_q50,lux_q100 --scope l32 \
      --methods PullOnly,EarlySub,Oracle --seeds 11,12,13 --eps 0.01 --workers 8

바꾸는 것(모두 실행 시점)
  - overlay.install: 15번 문서 6절 변경(scenario 환경 이름, extract의 실제 도로망 배치)을 덧씌운다.
  - 환경 변수: LAYEREDAOI_DATA/RUNS/CALIB = data/real_road_lust/{.,runs,calib}, LAYEREDAOI_CALIB_METRIC = late32,
    LAYEREDAOI_PRIO = belownormal, LAYEREDAOI_OPTUNA_TRIALS = 16(이미 정해져 있으면 그 값).
  - 설정: mobility_root = data/real_road_lust/mobility/lux, seeds_fit = calib.seeds = FIT_SEEDS,
    sim_s = RECORD_S(기록 3600 s). run.load_config를 이 함수로 바꿔 run.main이 그대로 읽게 한다.
  - run.LOGS = data/real_road_lust/logs(격자 실행의 etc/logs와 섞이지 않게).
작업 프로세스(Windows spawn)는 이 파일을 다시 읽으므로 맨 위의 덧씌움이 작업 프로세스에도 똑같이 적용된다.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LUSTD = ROOT / "data" / "real_road_lust"
FIT_SEEDS = [1, 2, 3]
EVAL_SEEDS = [11, 12, 13]
RECORD_S = 3600.0

os.environ["LAYEREDAOI_DATA"] = str(LUSTD)
os.environ["LAYEREDAOI_RUNS"] = str(LUSTD / "runs")
os.environ["LAYEREDAOI_CALIB"] = str(LUSTD / "calib")
os.environ["LAYEREDAOI_CALIB_METRIC"] = "late32"
os.environ["LAYEREDAOI_PRIO"] = "belownormal"
os.environ.setdefault("LAYEREDAOI_OPTUNA_TRIALS", "16")
os.environ.pop("LAYEREDAOI_CPUS", None)

sys.path.insert(0, str(HERE))
import overlay  # noqa: E402

overlay.install(LUSTD)
import config  # noqa: E402
import run  # noqa: E402


def lust_config():
    cfg = config.load_config()
    cfg.mobility_root = str(LUSTD / "mobility" / "lux")
    cfg.seeds_fit = list(FIT_SEEDS)
    cfg.seeds_eval = list(EVAL_SEEDS)
    cfg.calib["seeds"] = list(FIT_SEEDS)
    cfg.sim_s = RECORD_S
    return cfg


run.load_config = lust_config
run.LOGS = LUSTD / "logs"


def main(argv):
    seeds = None
    if "--seeds" in argv:
        seeds = [int(s) for s in argv[argv.index("--seeds") + 1].split(",")]
    if seeds and set(seeds) & set(FIT_SEEDS):
        raise SystemExit("평가 seed와 추정 seed가 겹친다(누수)")
    return run.main(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
