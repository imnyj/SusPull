"""Round 4 4.9(1): 확률 지연 Oracle(구독) 늦은 진입 분류(critic 2차 중요-1 확인). 결과 폴더에는 쓰지 않는다.

runs_r4_bh에서 Oracle 늦음이 있는 단위(기본 sgamma, --dist로 바꿈)를 같은 코드로 다시 돌리며 Subscribe 송신 기록
(RSU, 토픽, 계층, 송신 시각, 서버 도착, 첫 답 도착)과 쓰이지 않은 투시 지연 항목(force)을 남긴다. 다시 돈 늦은 진입이
저장된 first_late.npz와 같은지 확인한 뒤, 늦은 진입마다 분류한다.
  merged_late_reply : 자기 Subscribe를 보내지 않았고(자기 force 항목이 남음), 진입 때 토픽이 이미 구독 중이며
                      그 구독의 첫 답이 진입 뒤에 닿는다(critic 기제)
  route_gap         : 경로 확인이 늦어 자기 Subscribe를 확인 즉시(t_known) 보냈고 답이 진입 뒤에 닿는다
  other             : 그 밖
주의: 수정 전 코드(force 값 = (du, dd))에서 돌린 분류다(12-18, backup/code_20261218_round4b). 수정 뒤 코드에서는
force 값이 [(du, dd, tau), ...] 목록이고 합침 경로가 바뀌어 같은 분류가 나오지 않는다.
출력: data/summary/r4_oracle_classify_<dist>.csv
  .venv/Scripts/python.exe etc/scripts/r4_oracle_classify.py [--dist sgamma] [--workers 10]
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

BH = {"exp": {"dist": "exp", "base_s": 0.005, "shape": 0.5}, "sgamma": {"dist": "sgamma", "base_s": 0.002, "shape": 0.5}}


def one(args):
    env, seed, dist, unit_dir = args
    import run
    from net.rsu import RsuBroker
    cfg = run.load_config().with_scope("l32")
    cfg.backhaul.update(BH[dist])
    subs, unused = [], []
    orig_sub = RsuBroker.subscribe

    def sub(self, tid, li, t):
        n0 = len(self.topics[tid, li].intervals)
        orig_sub(self, tid, li, t)
        tp = self.topics[tid, li]
        if len(tp.intervals) > n0:
            subs.append((self.rid, tid, li, t, tp.intervals[-1][0], tp.pending))
    RsuBroker.subscribe = sub
    try:
        import engine as E
        orig_fin = E.Engine.finalize

        def fin(self):
            for r in self.rsus:
                for (tid, li, s), (du, dd) in r.force.items():
                    unused.append((r.rid, tid, li, s, du + dd))
            return orig_fin(self)
        E.Engine.finalize = fin
        os.environ["LAYEREDAOI_FIRST_DUMP"] = "1"
        run.FIRST_DUMP = True
        res = run.simulate(cfg, env, seed, "Oracle")
    finally:
        RsuBroker.subscribe = orig_sub
        E.Engine.finalize = orig_fin
    rows = res["_first_late"]["rows"]
    saved = np.load(Path(unit_dir) / "first_late.npz")["rows"]
    same = rows.shape == saved.shape and np.allclose(rows, saved, equal_nan=True)
    subs = np.array(subs, float).reshape(-1, 6)
    unused = np.array(unused, float).reshape(-1, 5)
    from mobility.extract import load_zone_events
    from scenario import Scenario
    ze = load_zone_events(Scenario(cfg.mobility_root, env, seed).zone_file)
    from ldm.layers import layers_from
    from policy.baselines import Oracle
    L = layers_from(cfg)
    eng = E.Engine(cfg, L, ze, Oracle(cfg, L, eps=None, knob=None, predictor=None, rng=np.random.default_rng(0)),
                   None, seed)
    out = []
    for row in rows:
        li, rid, tid, dem, t_in, delay = int(row[0]), int(row[1]), int(row[2]), int(row[3]), row[4], row[5]
        g = int(eng.vis_veh[int(eng.dem_vis[dem])])
        tk = float(ze["veh_t_known"][g])
        m = (subs[:, 0] == rid) & (subs[:, 1] == tid) & (subs[:, 2] == li) & (subs[:, 3] <= t_in)
        last = subs[m][-1] if m.any() else None
        u = (unused[:, 0] == rid) & (unused[:, 1] == tid) & (unused[:, 2] == li) & \
            (unused[:, 3] <= t_in) & (unused[:, 3] >= t_in - 1.0) if len(unused) else np.zeros(0, bool)
        own_unused = bool(u.any())
        own_sent = last is not None and t_in - 1.0 <= last[3] <= t_in and not own_unused
        if own_unused and last is not None and last[5] > t_in:
            cls = "merged_late_reply"
        elif own_sent and abs(last[3] - tk) < 1e-9 and last[5] > t_in:
            cls = "route_gap"
        else:
            cls = "other"
        out.append({"env": env, "seed": seed, "dist": dist, "layer": li, "rsu": rid, "tid": tid, "t_in": t_in,
                    "delay_ms": 1000 * delay, "route_gap_ms": 1000 * (t_in - tk), "own_force_unused": own_unused,
                    "cover_sub_sent": last[3] if last is not None else "",
                    "cover_first_reply": last[5] if last is not None else "",
                    "class": cls, "rerun_matches_saved": same})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist", default="sgamma")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    tag = "__bhexp_b5" if a.dist == "exp" else "__bhsgamma_b2_k0.5"
    jobs = []
    for d in sorted((ROOT / "data" / "runs_r4_bh").glob(f"*__Oracle__none__s*{tag}")):
        with open(d / "row.csv", newline="", encoding="utf-8") as fh:
            r = next(csv.DictReader(fh))
        if float(r["n_late_T3"]) + float(r["n_late_T2"]) > 0:
            p = d.name.split("__")
            jobs.append((p[0], int(p[3][1:]), a.dist, str(d)))
    print(f"units with late: {len(jobs)}", flush=True)
    with Pool(min(a.workers, 10)) as pool:
        res = [x for part in pool.imap_unordered(one, jobs) for x in part]
    dst = ROOT / "data" / "summary" / f"r4_oracle_classify_{a.dist}.csv"
    with open(dst, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)
    from collections import Counter
    print(Counter(x["class"] for x in res), "rerun matches:", Counter(x["rerun_matches_saved"] for x in res))


if __name__ == "__main__":
    main()
