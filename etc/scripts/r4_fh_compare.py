"""Round 4 B-4: 도착 예측 상대 오차 분포 F_h(추정 seed)를 격자 98환경과 LuST 2환경에서 견준다(읽기 전용).

(1) 저장된 분위수(data/predictor/<env>.npz, data/real_road_lust/predictor/lux_q*.npz의 arr_q)에서 홉 묶음별
    q(0.0025), q(0.005), q(0.5), q(0.995), q(0.9975)와 폭 W = q(1-l) - q(l)(l = 0.005, 0.0025).
(2) 추정 seed 구역 사건에서 예측 표본(경로 확인, 구역 진입, 이탈 시점)을 다시 만들어 홉 1 표본의 예측 소요 시간과
    유지 구간 길이 근사 tau_hat x W + 2 d_b(시작 수준 l, 취소 수준 1 - l로 고정한 PullKeepE의 유지 길이)의 분포.
    실제 유지 길이(요청이 유효했던 시간)는 실행 기록에 없으므로 이 근사로 대신한다(INFERRED).
출력: data/summary/r4_fh_compare.csv(환경 x 홉), r4_fh_keep.csv(환경별 유지 길이 근사 분위수).
  .venv/Scripts/python.exe etc/scripts/r4_fh_compare.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from mobility.extract import load_zone_events  # noqa: E402
from mobility.predictor import LEVELS, ArrivalPredictor, _decision_samples  # noqa: E402

DB = 0.010
LV = (0.0025, 0.005, 0.5, 0.995, 0.9975)


def envs():
    for f in sorted((ROOT / "data" / "predictor").glob("d*_v*.npz")):
        yield "grid", f.stem, f, [ROOT / "data" / "zone_events" / f"{f.stem}_s{s}.npz" for s in (1, 2, 3, 4, 5)]
    L = ROOT / "data" / "real_road_lust"
    for e in ("lux_q50", "lux_q100"):
        yield "lust", e, L / "predictor" / f"{e}.npz", [L / "zone_events" / f"{e}_s{s}.npz" for s in (1, 2, 3)]


rows, keep = [], []
for kind, env, pf, zfs in envs():
    P = ArrivalPredictor.load(pf)
    for b in range(P.arr_q.shape[0]):
        q = {f"q{lv:g}": float(np.interp(lv, LEVELS, P.arr_q[b])) for lv in LV}
        rows.append({"set": kind, "env": env, "hop": b + 1, "n": P.info.get("n_arr", [None] * 4)[b], **q,
                     "W_0.005": q["q0.995"] - q["q0.005"], "W_0.0025": q["q0.9975"] - q["q0.0025"]})
    hs, ps, acts = [], [], []
    for zf in zfs:
        if not zf.exists():
            continue
        h, p, act, _, _ = _decision_samples(load_zone_events(zf), P.v_fallback, P.v_floor, P.arr_q.shape[0])
        hs.append(h); ps.append(p); acts.append(act)
    if not hs:
        continue
    h, p, act = np.concatenate(hs), np.concatenate(ps), np.concatenate(acts)
    m = h == 1
    for lv in (0.005, 0.0025):
        W = float(np.interp(1 - lv, LEVELS, P.arr_q[0]) - np.interp(lv, LEVELS, P.arr_q[0]))
        # 유지 길이 근사: 유지 pull(종류 3)은 시작 s = tau_hat(1 + q_h(l)) - 2 d_b부터 실제 도착까지(도착 뒤에는
        # 진입한 차량의 만료 재요청이 잇는다). 홉별 분위수로 표본마다 계산한다. 시작을 정하는 예측은 표본 시점의 예측이다.
        qh = np.array([np.interp(lv, LEVELS, P.arr_q[min(b, P.arr_q.shape[0]) - 1]) for b in range(1, P.arr_q.shape[0] + 1)])
        s = p * (1.0 + qh[np.clip(h, 1, len(qh)) - 1]) - 2 * DB
        k = np.maximum(act - np.maximum(s, 0.0), 0.0)
        keep.append({"set": kind, "env": env, "level": lv, "n_hop1": int(m.sum()), "W_hop1": W,
                     "tau_hat_med_s": float(np.median(p[m])), "tau_hat_mean_s": float(p[m].mean()),
                     "rel_err_hop1_iqr": float(np.subtract(*np.percentile(act[m] / p[m] - 1, [75, 25]))),
                     "keep_med_s": float(np.median(k)), "keep_mean_s": float(k.mean()),
                     "keep_p90_s": float(np.percentile(k, 90)), "keep_hop1_mean_s": float(k[m].mean())})
r = pd.DataFrame(rows)
k = pd.DataFrame(keep)
r.to_csv(ROOT / "data" / "summary" / "r4_fh_compare.csv", index=False)
k.to_csv(ROOT / "data" / "summary" / "r4_fh_keep.csv", index=False)
pd.set_option("display.width", 220)
s = r.groupby(["set", "hop"])[["q0.005", "q0.5", "q0.995", "W_0.005"]].describe(percentiles=[0.5]).round(3)
print(r[r.set == "lust"].round(3).to_string(index=False))
print(r[r.set == "grid"].groupby("hop")[["q0.005", "q0.5", "q0.995", "W_0.005"]].agg(["min", "median", "max"]).round(3).to_string())
cols = ["W_hop1", "rel_err_hop1_iqr", "tau_hat_med_s", "keep_med_s", "keep_mean_s", "keep_hop1_mean_s"]
print(k[k.level == 0.005].groupby("set")[cols].agg(["min", "median", "max"]).round(3).to_string())
k["dens"] = [float(e.split("_")[0][1:]) if s == "grid" else np.nan for s, e in zip(k.set, k.env)]
low = k[(k.level == 0.005) & ((k.set == "lust") | (k.dens <= 5))]
print(low[["set", "env"] + cols].round(3).to_string(index=False))
