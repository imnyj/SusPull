"""Round 4 A-3 보충: 경로 확인(차량 등장)부터 구역 진입까지가 2 d_b(20 ms)보다 짧은 실제 진입 수(격자 평가 seed, 읽기 전용).
이런 진입은 RSU에 신선한 사본이 미리 없으면 어떤 방안도(Oracle 포함) d_r 안에 줄 수 없다.
출력: data/summary/r4_route_gap.csv
  .venv/Scripts/python.exe etc/scripts/r4_route_gap.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ZE = ROOT / "data" / "zone_events"
T0, T1, LIM = 300.0, 1800.0, 2 * 0.010 + 1e-6
rows = []
for f in sorted(ZE.glob("d*_v*_s1?.npz")):
    env, s = f.stem.rsplit("_s", 1)
    if int(s) not in (11, 12, 13, 14, 15):
        continue
    z = np.load(f, allow_pickle=True)
    m = (z["vis_c_in"] == 0) & (z["vis_t_in"] >= T0) & (z["vis_t_in"] < T1)
    gap = z["vis_t_in"][m] - z["veh_t_known"][z["vis_veh"][m]]
    rows.append({"env": env, "seed": int(s), "n_visits": int(m.sum()), "n_gap_lt_2db": int((gap < LIM).sum()),
                 "n_gap_lt_1s": int((gap < 1.0).sum()), "min_gap_s": float(gap.min()) if len(gap) else np.nan})
d = pd.DataFrame(rows)
d.to_csv(ROOT / "data" / "summary" / "r4_route_gap.csv", index=False)
print(d[["n_visits", "n_gap_lt_2db", "n_gap_lt_1s"]].sum().to_string())
print(d[d.n_gap_lt_2db > 0].to_string(index=False))
