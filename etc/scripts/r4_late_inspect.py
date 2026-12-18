"""Round 4 A-1, A-3: 시험 단위의 늦은 첫 수신 기록(first_late.npz)을 읽어 지연을 나눈다(읽기 전용).
  .venv/Scripts/python.exe etc/scripts/r4_late_inspect.py data/r4_probe/runs/<단위> [...]
늦은 진입의 지연을 d_r(사본을 바로 받음), 2d_b + d_r(왕복 한 번), 그 밖(진행 중 pull에 합침, 걸어 둔 요청 등), 미수신으로
나누고, 행의 평균 첫 수신 지연을 (늦지 않은 진입 수 x d_r + 늦은 진입 지연 합) / 받은 진입 수로 재구성해 대조한다.
늦은 진입이 10건 이하이면 각 건과 그 차량의 경로 확인 시각(차량 등장)을 함께 보인다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from config import load_config  # noqa: E402
from mobility.extract import load_zone_events  # noqa: E402
from scenario import Scenario  # noqa: E402

cfg = load_config()
DB = cfg.backhaul["delay_s"]
NAMES = ("T1", "T2", "T3", "T4")


def radio(li):
    return cfg.radio_delay(li)


for u in sys.argv[1:]:
    u = Path(u)
    z = np.load(u / "first_late.npz")
    rows, cnt = z["rows"], z["cnt"]
    row = pd.read_csv(u / "row.csv").iloc[0]
    print(f"== {u.name}")
    for c in cnt:
        li = int(c[0])
        n, nl, nx = int(c[1]), int(c[2]), int(c[3])
        x = rows[rows[:, 0] == li]
        d = x[:, 5]
        rd = radio(li)
        fin = np.isfinite(d)
        b_dr = fin & (np.abs(d - rd) < 1e-6)
        b_rt = fin & (np.abs(d - (2 * DB + rd)) < 1e-6)
        b_mid = fin & ~b_dr & ~b_rt
        n_got = n - int((~fin).sum())                     # 늦지 않은 진입은 모두 받았다(nonlate는 d_r)
        recon = ((n - nl) * rd + d[fin].sum()) / n_got if n_got else float("nan")
        print(f"  {NAMES[li]}: n_first={n} late={nl} exempt={nx} | late delay: =d_r {b_dr.sum()}, =2db+d_r {b_rt.sum()}, "
              f"other {b_mid.sum()} (min {1000 * d[b_mid].min() if b_mid.any() else float('nan'):.3f} ms, "
              f"max {1000 * d[b_mid].max() if b_mid.any() else float('nan'):.3f} ms), norecv {(~fin).sum()} | "
              f"nonlate delay range [{1000 * c[4]:.4f}, {1000 * c[5]:.4f}] ms | mean recon {1000 * recon:.4f} ms "
              f"vs row first_ms {row[f'first_ms_{NAMES[li]}']:.4f} | late/(n-exempt) {nl / max(n - nx, 1):.6f} "
              f"vs row latec {row[f'latec_{NAMES[li]}']:.6f}")
        w = x[:, 6]
        stale_dr = b_dr & (w > d + 1e-9)
        print(f"     late with delay d_r whose first version was stale (valid version later): {stale_dr.sum()}")
        if 0 < len(x) <= 10:
            env, _, _, s = u.name.split("__")[:4]
            ze = load_zone_events(Scenario(cfg.mobility_root, env, int(s[1:])).zone_file)
            for r in x:
                dem = int(r[3])
                # 수요 번호 -> 방문 번호는 엔진에서만 알 수 있으므로 진입 시각과 RSU로 방문을 찾는다
                vi = np.flatnonzero((np.abs(ze["vis_t_in"] - r[4]) < 1e-9) & (ze["vis_rsu"] == int(r[1])))
                info = []
                for v in vi:
                    g = int(ze["vis_veh"][v])
                    info.append(f"vis {v} veh {g} vid {int(ze['veh_vid'][g])} t_known {ze['veh_t_known'][g]:.6f} "
                                f"t_in {ze['vis_t_in'][v]:.6f} gap {ze['vis_t_in'][v] - ze['veh_t_known'][g]:.6f} s "
                                f"c_in {int(ze['vis_c_in'][v])} k {int(ze['vis_k'][v])}")
                print(f"     late entry: rsu {int(r[1])} tid {int(r[2])} dem {dem} t_in {r[4]:.6f} delay {1000 * r[5]:.4f} ms "
                      f"valid_wait {1000 * r[6]:.4f} ms v_in {r[7]:.2f} m/s :: {' | '.join(info)}")
