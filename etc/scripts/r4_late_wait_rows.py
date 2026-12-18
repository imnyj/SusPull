"""Round 4 B-3(기존 산출물로 가능한 부분): runs_v5 기본 단위의 row.csv만으로 계층 3 늦은 진입의 평균 대기를 구한다.

근거: 늦지 않은 진입의 첫 수신 지연은 언제나 d_r이다(r4_probe 기록에서 확인, 계층 3 면제 0건). 따라서
  늦은 진입 평균 지연 = (first_ms x 받은 진입 수 - (받은 진입 수 - 늦은 진입 중 받은 수) x d_r) / 늦은 진입 중 받은 수.
미수신(norecv)은 늦은 진입이므로 받은 수에서 뺀다(norecv x n_first, 반올림). p95, p99, 최댓값은 행에 없으므로 구하지 않는다
(B-3 기록 실행이 필요). 이동 거리(열 이름 dist_ub) = 평균 지연 x 환경 제한속도. 실제 진입 속도가 아니고, SUMO
speedFactor로 제한속도를 넘을 수 있으므로 상한이 아니라 제한속도 기준 근사다(critic 경미-5).
계층 3 제외 0건 전제는 단위별로 세어 n_units_exempt 열로 남긴다(critic 경미-4). 0이 아니면 경고를 출력한다.
출력: data/summary/r4_late_wait_rows.csv(방안 x eps 합계), r4_late_wait_rows_units.csv(단위별).
  .venv/Scripts/python.exe etc/scripts/r4_late_wait_rows.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from config import load_config  # noqa: E402

cfg = load_config()
li = 2                                     # T3
DR = cfg.radio_delay(li)
RT = 2 * cfg.backhaul["delay_s"] + DR
cols = ["env", "speed_kmh", "method", "eps", "seed", "first_ms_T3", "n_first_T3", "n_late_T3", "n_exempt_T3", "norecv_T3"]
rows = []
for d in (ROOT / "data" / "runs_v5").iterdir():
    p = d.name.split("__")
    if len(p) != 4 or not (d / "DONE").exists() or p[2] not in ("0.01", "0.005", "0.001", "none"):
        continue
    r = pd.read_csv(d / "row.csv", usecols=cols).iloc[0]
    n, nl, nx = int(r["n_first_T3"]), int(r["n_late_T3"]), int(r["n_exempt_T3"])
    nr = int(round(float(r["norecv_T3"]) * n)) if np.isfinite(r["norecv_T3"]) else 0
    got = n - nr
    late_got = nl - nr
    sum_d = float(r["first_ms_T3"]) / 1000.0 * got
    late_sum = sum_d - (got - late_got) * DR
    rows.append({"env": r["env"], "v_kmh": r["speed_kmh"], "method": r["method"], "eps": p[2], "seed": r["seed"],
                 "n_first": n, "n_late": nl, "n_exempt": nx, "n_norecv": nr, "late_sum_s": late_sum,
                 "late_mean_ms": 1000 * late_sum / late_got if late_got > 0 else np.nan})
u = pd.DataFrame(rows)
u.to_csv(ROOT / "data" / "summary" / "r4_late_wait_rows_units.csv", index=False)
u["dist_ub_m"] = u["late_sum_s"] * u["v_kmh"] / 3.6
g = u.groupby(["method", "eps"]).agg(n_units=("env", "size"), n_first=("n_first", "sum"), n_late=("n_late", "sum"),
                                     n_norecv=("n_norecv", "sum"), late_sum_s=("late_sum_s", "sum"),
                                     dist_ub_sum_m=("dist_ub_m", "sum"),
                                     unit_late_mean_max_ms=("late_mean_ms", "max"),
                                     n_units_exempt=("n_exempt", lambda x: int((x > 0).sum()))).reset_index()
if (g["n_units_exempt"] > 0).any():
    print("WARNING: 계층 3 제외가 있는 단위가 있다. 늦지 않은 진입 지연 = d_r 전제를 다시 확인할 것")
lg = (g["n_late"] - g["n_norecv"]).clip(lower=1)
g["late_mean_ms"] = 1000 * g["late_sum_s"] / lg
g["late_dist_ub_mean_m"] = g["dist_ub_sum_m"] / lg
g["d_r_ms"], g["2db_dr_ms"] = 1000 * DR, 1000 * RT
g = g.drop(columns=["late_sum_s", "dist_ub_sum_m"])
g.to_csv(ROOT / "data" / "summary" / "r4_late_wait_rows.csv", index=False)
pd.set_option("display.width", 220)
print(g.to_string(index=False))
