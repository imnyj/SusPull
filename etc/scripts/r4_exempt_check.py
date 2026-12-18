"""Round 4 A-2: 계층 2 제외(exempt) 비율 1.96%가 이론값 e^{-A2/T2} = e^{-3}(4.98%)와 다른 이유를 확인한다(읽기 전용).

(a) runs_v5 기본 단위(PullKeepE, eps 0.01)의 n_exempt_T2 / n_first_T2 합계, seed별 값.
(b) 같은 진입(엔진 생성자로 만든 수요 배열)에 engine.finalize와 같은 제외 판정을 다시 적용해 (a)를 재현한다.
(c) 진입은 그대로 두고 발행 난수(seed)만 바꿔 같은 판정을 반복한다(발행 seed 1000개 묶음). 평균이 e^{-3}에
    가까우면 1.96%는 판정 코드의 오류가 아니라 평가 seed 5개에 고정된 발행 실현값의 표본 변동이다.
(d) 발행 과정 자체: 토픽 하나의 시간 평균 제외 비율을 많은 seed로 구해 e^{-3}과 비교한다.
출력: data/summary/r4_exempt_check.csv, 표준 출력.
  .venv/Scripts/python.exe etc/scripts/r4_exempt_check.py [--envs d10_v50,...] [--alt 200]
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from config import load_config  # noqa: E402
from engine import Engine  # noqa: E402
from ldm.layers import layers_from  # noqa: E402
from ldm.publisher import Publisher  # noqa: E402
from mobility.extract import load_zone_events  # noqa: E402
from mobility.predictor import ArrivalPredictor, load_topic_stats  # noqa: E402
from policy.baselines import PullOnly  # noqa: E402
from scenario import DATA, Scenario  # noqa: E402

RUNS = DATA / "runs_v5"


def entries(cfg, layers, env, seed):
    """(RSU, tid, t_in) of real in-window entries, as engine.finalize sees them."""
    ze = load_zone_events(Scenario(cfg.mobility_root, env, seed).zone_file)
    pred = ArrivalPredictor.load(DATA / "predictor" / f"{env}.npz")
    stats = load_topic_stats(DATA / "stats" / f"{env}.npz")
    eng = Engine(cfg, layers, ze, PullOnly(cfg, layers), pred, seed, stats=stats)
    real = eng.vis_c_in[eng.dem_vis] == 0
    t_in = eng.vis_t_in[eng.dem_vis]
    m = real & (t_in >= cfg.warmup_s) & (t_in < eng.t_end)
    rsu = eng.vis_rsu[eng.dem_vis]
    return rsu[m], eng.dem_tid[m], t_in[m], eng


def exempt_count(pub, rsu, tid, t_in, li, A, db):
    n = 0
    for (r, k) in set(zip(rsu.tolist(), tid.tolist())):
        sel = (rsu == r) & (tid == k)
        pubs = pub.times(int(r), int(k), li)
        j = np.searchsorted(pubs, t_in[sel] - db, side="right") - 1
        p_star = np.where(j >= 0, pubs[np.maximum(j, 0)], -np.inf)
        n += int(((t_in[sel] - p_star) > A).sum())
    return n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", default="d2.5_v50,d10_v50,d25_v50,d50_v50,d10_v10,d50_v70")
    ap.add_argument("--alt", type=int, default=200, help="발행 seed를 바꿔 반복할 횟수(c)")
    a = ap.parse_args(argv)
    cfg = load_config().with_scope("l32")
    layers = layers_from(cfg)
    li = [L.name for L in layers].index("T2")
    A, T, db = layers[li].a_max, layers[li].period_s, cfg.backhaul["delay_s"]
    theory = math.exp(-A / T)
    rows = []

    # (a) runs_v5 전체
    tot_x = tot_n = 0
    per_seed = {}
    for d in RUNS.glob("*__PullKeepE__0.01__s1?"):
        if not (d / "DONE").exists():
            continue
        r = pd.read_csv(d / "row.csv").iloc[0]
        tot_x += int(r["n_exempt_T2"]); tot_n += int(r["n_first_T2"])
        s = int(r["seed"])
        x, n = per_seed.get(s, (0, 0))
        per_seed[s] = (x + int(r["n_exempt_T2"]), n + int(r["n_first_T2"]))
    rows.append({"check": "a_runs_v5_all", "env": "all98", "seed": "11-15", "n_first": tot_n, "n_exempt": tot_x,
                 "frac": tot_x / tot_n, "theory": theory})
    for s, (x, n) in sorted(per_seed.items()):
        rows.append({"check": "a_runs_v5_seed", "env": "all98", "seed": s, "n_first": n, "n_exempt": x,
                     "frac": x / n, "theory": theory})

    # (b), (c) 선택 환경
    for env in [e.strip() for e in a.envs.split(",") if e.strip()]:
        for seed in cfg.seeds_eval:
            rsu, tid, t_in, eng = entries(cfg, layers, env, seed)
            n = len(t_in)
            x = exempt_count(eng.publisher, rsu, tid, t_in, li, A, db)
            ref = pd.read_csv(RUNS / f"{env}__PullKeepE__0.01__s{seed}" / "row.csv").iloc[0]
            rows.append({"check": "b_recompute", "env": env, "seed": seed, "n_first": n, "n_exempt": x, "frac": x / n,
                         "theory": theory, "row_n_first": int(ref["n_first_T2"]), "row_n_exempt": int(ref["n_exempt_T2"])})
            alt = []
            for k in range(a.alt):
                pub = Publisher(layers, 1000 + 7919 * k + seed, eng.t_end, cfg.jitter_frac)
                alt.append(exempt_count(pub, rsu, tid, t_in, li, A, db) / n)
            alt = np.asarray(alt)
            rows.append({"check": "c_alt_pub_seeds", "env": env, "seed": seed, "n_first": n, "n_exempt": float("nan"),
                         "frac": float(alt.mean()), "theory": theory, "alt_sd": float(alt.std()),
                         "alt_p_le_obs": float((alt <= x / n).mean()), "n_topics_used": len(set(zip(rsu.tolist(), tid.tolist())))})

    # (d) 발행 과정: 토픽 하나, 시간 평균(창 [warmup, sim_s), 1 s 눈금)
    tg = np.arange(cfg.warmup_s, cfg.sim_s, 1.0)
    fr = []
    for k in range(4000):
        pubs = Publisher(layers, 50000 + k, cfg.sim_s, cfg.jitter_frac).times(0, 0, li)
        j = np.searchsorted(pubs, tg - db, side="right") - 1
        fr.append(float(((tg - pubs[np.maximum(j, 0)]) > A).mean()))
    fr = np.asarray(fr)
    rows.append({"check": "d_process_time_avg", "env": "-", "seed": "50000-53999", "n_first": len(fr), "n_exempt": float("nan"),
                 "frac": float(fr.mean()), "theory": theory, "alt_sd": float(fr.std()),
                 "frac_topics_any_exempt": float((fr > 0).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(DATA / "summary" / "r4_exempt_check.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
