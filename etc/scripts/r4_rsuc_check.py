"""Round 4 A-6: RSUC가 새 판이 없어도 매 주기 Data를 받는지 확인하고, Notify 규칙(새 판이 있을 때만 Data, 없으면
Notify 100 B)을 적용했을 때의 계층 3, 2 백홀을 같은 주기 배열로 계산한다(모의 실험을 다시 돌리지 않는 사후 계산, 읽기 전용).

엔진 생성자와 RSUC.setup만 부른다(knob = runs_v5 단위 행의 knob). setup이 만든 주기 갱신 배열(per_t, per_g)에서
  현재 규칙 Data 수 = 창 안 서버 응답 수, Notify 규칙 Data 수 = 그 가운데 직전 응답보다 새 판인 수.
현재 규칙 값이 행의 bh_bytes_T2, bh_bytes_T3과 같은지 대조한다. Notify 규칙에서는 첫 수신과 늦음도 달라지지 않는다
(사본 시간표가 같다. 새 판이 없으면 RSU 사본이 그대로다).
출력: data/summary/r4_rsuc_check.csv
  .venv/Scripts/python.exe etc/scripts/r4_rsuc_check.py [--seeds 11]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from config import load_config  # noqa: E402
from engine import Engine  # noqa: E402
from ldm.layers import layers_from  # noqa: E402
from mobility.extract import load_zone_events  # noqa: E402
from mobility.predictor import ArrivalPredictor, load_topic_stats  # noqa: E402
from policy.baselines import RSUC  # noqa: E402
from scenario import DATA, Scenario  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="11")
    a = ap.parse_args(argv)
    cfg = load_config().with_scope("l32")
    layers = layers_from(cfg)
    names = [L.name for L in layers]
    out = []
    for d in sorted((DATA / "runs_v5").glob("*__RSUC__0.01__s*")):
        env, _, _, s = d.name.split("__")
        seed = int(s[1:])
        if str(seed) not in a.seeds.split(",") or not (d / "DONE").exists():
            continue
        row = pd.read_csv(d / "row.csv").iloc[0]
        ze = load_zone_events(Scenario(cfg.mobility_root, env, seed).zone_file)
        pred = ArrivalPredictor.load(DATA / "predictor" / f"{env}.npz")
        stats = load_topic_stats(DATA / "stats" / f"{env}.npz")
        rng = np.random.default_rng([seed, 3, 99])         # run.make_policy와 같은 난수(RSUC 첨자 3)
        pol = RSUC(cfg, layers, eps=0.01, knob=float(row["knob"]), predictor=pred, rng=rng)
        eng = Engine(cfg, layers, ze, pol, pred, seed, stats=stats)
        pol.setup(eng)
        rec = {"env": env, "seed": seed, "knob": float(row["knob"])}
        for ln in ("T2", "T3"):
            li = names.index(ln)
            n_all = n_new = 0
            for rsu in eng.rsus:
                for tid in range(rsu.n_topics):
                    tp = rsu.topics[tid, li]
                    if tp.per_t is None:
                        continue
                    srv = tp.per_t - rsu.db
                    w = (srv >= cfg.warmup_s) & (srv < eng.t_end)
                    g = tp.per_g
                    new = np.r_[True, g[1:] > g[:-1]]
                    n_all += int(w.sum())
                    n_new += int((w & new).sum())
            size = layers[li].size_bytes
            rec.update({f"n_fetch_{ln}": n_all, f"n_new_{ln}": n_new,
                        f"data_now_GB_{ln}": n_all * size / 1e9, f"row_bh_GB_{ln}": float(row[f"bh_bytes_{ln}"]) / 1e9,
                        f"data_notify_GB_{ln}": n_new * size / 1e9,
                        f"notify_ctrl_GB_{ln}": (n_all - n_new) * cfg.ctrl_B / 1e9})
        rec["row_bh32_GB"] = float(row["bh32_bytes"]) / 1e9
        rec["bh32_notify_rule_GB"] = (rec["row_bh32_GB"] - rec["data_now_GB_T2"] - rec["data_now_GB_T3"]
                                      + rec["data_notify_GB_T2"] + rec["data_notify_GB_T3"]
                                      + rec["notify_ctrl_GB_T2"] + rec["notify_ctrl_GB_T3"])
        out.append(rec)
        print(rec, flush=True)
    df = pd.DataFrame(out)
    df.to_csv(DATA / "summary" / "r4_rsuc_check.csv", index=False)
    print(df[["row_bh32_GB", "bh32_notify_rule_GB", "data_now_GB_T2", "row_bh_GB_T2", "data_now_GB_T3", "row_bh_GB_T3"]].sum())


if __name__ == "__main__":
    main()
