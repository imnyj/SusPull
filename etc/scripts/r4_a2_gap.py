"""Round 4 4.10(1)(2): critic_vc_round4_check R3 (d)와 (A2) 점검. SusPull(PullKeepE 수준 0.005 = 목표 0.01) 격자 기본 실행
490단위를 같은 코드로 다시 돌리며 기록만 더한다(결과 폴더에는 쓰지 않는다. 실행 결과 열은 runs_v5와 같은지 대조한다).

(2) (A2) "시작 시각이 현재 시각으로 바뀌지 않는다": 유지 pull 요구(종류 3)의 시작 s = q(level) - 2 d_b가 요구를 낸 시각 t보다
    이르면 정책이 s = t로 자른다(policy/proposed.py on_prediction_update의 max(..., t)). 요구가 유효해지기 전 마지막 설정
    (net/rsu.py set_claim은 아직 유효하지 않은 요구의 시작만 바꾼다)이 잘렸는지를 (RSU, 토픽, 계층, 요구 키)마다 남기고,
    진입(수요 x 계층)마다 그 요구의 잘림 여부, 경로상 홉 h, 늦음 여부를 센다.
(1) R3 (d) "요청이 다른 차량 때문에 쉬었다가 다시 유효해질 때의 사본 공백": rsu._keep_start(first=False)(다른 차량이 떠나
    뒤늦게 유효해진 유지 요구)마다 그 시각 사본 나이, 문턱(A - lead), 재개 뒤 관찰 구간에서 사본 나이가 A를 넘은 구간의
    길이, 그 구간에 들어온 진입(실제 진입, 예열 뒤)과 늦은 진입 수를 센다.
    12-18 critic 3차 중요-1 반영: 관찰 구간을 실행 끝 t_end에서 자르고(t >= t_end - 1e-6인 재개는 따로 세고 뺀다),
    계층 3은 2A(6 s)로 늘렸다. 계층 2(A = 1800 s)는 재개 뒤 첫 사본 갱신까지(최대 A, t_end)만 본다.
(3) 늦은 진입 원인 분류(critic 3차 지침 3): 늦은 진입마다 그 차량의 요구(시작 ts, 도착 기한 te)로 나눈다.
    no_request / withdrawn_before_arrival(te < t_in, Proposition 1의 q_c) / arrived_before_first_reply(t_in < ts + 2 d_b, q_s)
    / resume_gap(재개 공백 구간 안) / other.
출력: data/summary/r4_a2_gap_units.csv(단위별), r4_a2_gap.csv(합), r4_a2_gap_resume.csv(공백이 있었던 재개 기록),
      r4_a2_gap_late.csv(늦은 진입 원인)
  .venv/Scripts/python.exe etc/scripts/r4_a2_gap.py [--eps 0.005] [--workers 10] [--max-units N] [--dry-run]
12-19: --eps로 수준을 고른다(기본 0.005, 출력 이름 그대로). 다른 수준은 출력 이름에 _eps<수준에서 점을 뺀 값>을 붙인다
  (0.01 -> r4_a2_gap_late_eps001.csv 등).
"""
import argparse
import csv
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
EPS = 0.005
WIN_A = 2.0        # 계층 3 관찰 구간 = WIN_A x A(6 s). 계층 2는 첫 사본 갱신까지(최대 A)
CMP = ("bh32_bytes", "n_late_T3", "n_late_T2", "n_first_T3", "n_first_T2", "n_events")


def gap_in(rsu, tid, li, t0, t1, A):
    """[t0, t1]에서 사본 나이 x - copy_gen(x) > A인 구간 목록. 나이는 갱신 사이에서 선형으로 늘어난다."""
    tl_t, _ = rsu.forward(tid, li, 0.0)
    cuts = [x for x in tl_t if t0 < x <= t1] + [t1]
    out, a = [], t0
    for b in cuts:
        g = rsu.copy_gen(tid, li, a)          # [a, b) 동안의 판
        s = max(a, g + A) if math.isfinite(g) else a
        if s < b:
            out.append((s, b))
        a = b
    return out


def one(args):
    env, seed, EPS = args
    import engine as E
    import run
    from net.rsu import RsuBroker
    from policy.proposed import PullKeepE
    cfg = run.load_config().with_scope("l32")
    RAW, flags, resumes, holder, claim = {}, {}, [], {}, {}
    o_pu, o_sc, o_ks, o_fin = PullKeepE.on_prediction_update, RsuBroker.set_claim, RsuBroker._keep_start, E.Engine.finalize

    def pu(self, veh, t, preds, eng):
        for p in preds:
            RAW[veh.vid, int(p["j"]), int(p["rsu"])] = (float(p["q"](self.level) - 2.0 * self.db), t, int(p["hop"]))
        return o_pu(self, veh, t, preds, eng)

    def sc(self, tid, li, key, ts, te, t, arrive_end=0):
        if int(arrive_end) == 3:
            old = self.topics[tid, li].claims.get(key)
            if old is None or not old[3]:
                r = RAW.get((key[0], key[1], self.rid))
                if r is not None and r[1] == t:
                    flags[self.rid, tid, li, key] = (r[0] < t, r[2], t - r[0])
        out = o_sc(self, tid, li, key, ts, te, t, arrive_end)
        c = self.topics[tid, li].claims.get(key)
        if c is not None:
            claim[self.rid, tid, li, key] = (c[0], c[1])       # 저장된 시작(유효하면 이전 값 유지)과 도착 기한
        return out

    def ks(self, tid, li, t, first):
        if not first:
            g = self.copy_gen(tid, li, t)
            resumes.append([self.rid, tid, li, t, t - g, self.layers[li].a_max, self.eng.lead[li]])
        return o_ks(self, tid, li, t, first)

    def fin(self):
        holder["eng"] = self
        return o_fin(self)
    PullKeepE.on_prediction_update, RsuBroker.set_claim, RsuBroker._keep_start, E.Engine.finalize = pu, sc, ks, fin
    run.FIRST_DUMP = True
    try:
        res = run.simulate(cfg, env, seed, "PullKeepE", eps=EPS)
    finally:
        PullKeepE.on_prediction_update, RsuBroker.set_claim, RsuBroker._keep_start, E.Engine.finalize = o_pu, o_sc, o_ks, o_fin
    eng = holder["eng"]
    rows = res["_first_late"]["rows"]
    late = {(int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in rows}
    real = eng.vis_c_in[eng.dem_vis] == 0
    t_in = eng.vis_t_in[eng.dem_vis]
    win = real & (t_in >= eng.book.t0)                       # 집계 창(예열 뒤) 진입(critic 3차 경미-6)
    out = {"env": env, "seed": seed}
    # 단위 결과가 runs_v5와 같은지(기록만 더했는지) 확인한다
    ref = ROOT / "data" / "runs_v5" / f"{env}__PullKeepE__{EPS}__s{seed}" / "row.csv"
    with open(ref, newline="", encoding="utf-8") as fh:
        rv = next(csv.DictReader(fh))
    out["same_as_runs_v5"] = all(math.isclose(float(res[k]), float(rv[k]), rel_tol=1e-12) for k in CMP)
    for li, L in ((2, "T3"), (1, "T2")):
        n = nk = nc = nl = nlc = 0
        nc_h = {}
        for d in np.flatnonzero(real):
            key = (int(eng.dem_vid[d]), int(eng.dem_plan[d]))
            r, tid = int(eng.vis_rsu[eng.dem_vis[d]]), int(eng.dem_tid[d])
            f = flags.get((r, tid, li, key))
            is_late = (li, r, tid, int(d)) in late
            n += 1
            nl += is_late
            if f is None:
                continue
            nk += 1
            h = f[1] if f[1] < 3 else 3
            nc_h.setdefault(h, [0, 0])
            nc_h[h][0] += 1
            if f[0]:
                nc += 1
                nlc += is_late
                nc_h[h][1] += 1
        out.update({f"n_entry_{L}": n, f"n_entry_keyed_{L}": nk, f"n_clamped_{L}": nc, f"n_late_{L}": nl,
                    f"n_late_clamped_{L}": nlc})
        for h in (1, 2, 3):
            a, b = nc_h.get(h, [0, 0])
            out[f"n_keyed_h{h}_{L}"], out[f"n_clamped_h{h}_{L}"] = a, b
    gaps, gap_iv = [], {}
    t_end = eng.t_end
    for li, L in ((2, "T3"), (1, "T2")):
        rs = [x for x in resumes if x[2] == li]
        ng = nin = nlin = n_end = 0
        glen = 0.0
        for rid, tid, _, t, age, A, lead in rs:
            if t >= t_end - 1e-6:
                n_end += 1                                  # 실행 끝의 재개: 사슬이 돌 수 없으므로 뺀다
                continue
            rsu = eng.rsus[rid]
            if li == 2:
                t1 = min(t + WIN_A * A, t_end)
            else:
                tl_t, _ = rsu.forward(tid, li, 0.0)
                nxt = [x for x in tl_t if x > t]
                t1 = min(nxt[0] if nxt else t_end, t + A, t_end)
            gs = gap_in(rsu, tid, li, t, t1, A)
            if not gs:
                continue
            ng += 1
            glen += sum(b - a for a, b in gs)
            gap_iv.setdefault((li, rid, tid), []).extend(gs)
            m = (eng.vis_rsu[eng.dem_vis] == rid) & (eng.dem_tid == tid) & win
            ent = [d for d in np.flatnonzero(m) if any(a <= t_in[d] < b for a, b in gs)]
            nin += len(ent)
            nlin += sum((li, rid, tid, int(d)) in late for d in ent)
            gaps.append({"env": env, "seed": seed, "layer": L, "rsu": rid, "tid": tid, "t": t, "age_s": age,
                         "thr_s": A - lead, "t_obs_end": t1, "gap_start": gs[0][0], "gap_s": sum(b - a for a, b in gs),
                         "n_entry_in_gap": len(ent)})
        out.update({f"n_resume_{L}": len(rs), f"n_resume_at_end_{L}": n_end,
                    f"n_resume_needpull_{L}": sum(x[4] >= x[5] - x[6] - 1e-9 for x in rs),
                    f"n_resume_gap_{L}": ng, f"gap_s_{L}": glen, f"n_entry_in_gap_{L}": nin,
                    f"n_late_in_gap_{L}": nlin})
    lates = []
    db = eng.backhaul.delay_s
    for r in rows:
        li, rid, tid, d = int(r[0]), int(r[1]), int(r[2]), int(r[3])
        key = (int(eng.dem_vid[d]), int(eng.dem_plan[d]))
        c = claim.get((rid, tid, li, key))
        ti = float(r[4])
        if c is None:
            cause = "no_request"
        elif c[1] is not None and c[1] < ti:
            cause = "withdrawn_before_arrival"
        elif ti < c[0] + 2 * db:
            cause = "arrived_before_first_reply"
        elif any(a <= ti < b for a, b in gap_iv.get((li, rid, tid), [])):
            cause = "resume_gap"
        else:
            cause = "other"
        lates.append({"env": env, "seed": seed, "layer": {2: "T3", 1: "T2"}.get(li, li), "rsu": rid, "tid": tid,
                      "dem": d, "vid": key[0], "t_in": ti, "delay_ms": 1000 * float(r[5]),
                      "claim_ts": c[0] if c else "", "claim_te": c[1] if c else "", "cause": cause})
    return out, gaps, lates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-units", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--eps", type=float, default=0.005)
    a = ap.parse_args()
    EPS = a.eps
    import run
    cfg = run.load_config()
    envs = sorted({d.name.split("__")[0] for d in (ROOT / "data" / "runs_v5").glob(f"*__PullKeepE__{EPS}__s11")})
    jobs = [(e, s, EPS) for e in envs for s in (11, 12, 13, 14, 15)][: a.max_units]
    print(f"units {len(jobs)} (envs {len(envs)}), method PullKeepE eps {EPS}, workers {min(a.workers, 10)}, "
          f"first {jobs[:2]}, last {jobs[-1:]}", flush=True)
    del cfg
    if a.dry_run:
        return
    units, gaps, lates = [], [], []
    with Pool(min(a.workers, 10)) as pool:
        for u, g, lt in pool.imap_unordered(one, jobs):
            units.append(u)
            gaps += g
            lates += lt
    units.sort(key=lambda r: (r["env"], r["seed"]))
    S = ROOT / "data" / "summary"
    tag = ("" if EPS == 0.005 else f"_eps{EPS:g}".replace(".", "")) + ("" if a.max_units is None else f"_test{a.max_units}")
    for name, rs in ((f"r4_a2_gap_units{tag}.csv", units), (f"r4_a2_gap_resume{tag}.csv", gaps),
                     (f"r4_a2_gap_late{tag}.csv", lates)):
        if rs:
            with open(S / name, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rs[0]))
                w.writeheader()
                w.writerows(rs)
    tot = {"n_units": len(units), "n_same_as_runs_v5": sum(u["same_as_runs_v5"] for u in units)}
    for k in units[0]:
        if k.startswith(("n_", "gap_")) and k != "n_units":
            tot[k] = sum(u[k] for u in units)
    for L in ("T3", "T2"):
        tot[f"clamped_frac_{L}"] = tot[f"n_clamped_{L}"] / max(tot[f"n_entry_keyed_{L}"], 1)
        for h in (1, 2, 3):
            tot[f"clamped_frac_h{h}_{L}"] = tot[f"n_clamped_h{h}_{L}"] / max(tot[f"n_keyed_h{h}_{L}"], 1)
    with open(S / f"r4_a2_gap{tag}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tot))
        w.writeheader()
        w.writerow(tot)
    for k, v in tot.items():
        print(k, v)
    from collections import Counter
    print("late causes", Counter((x["layer"], x["cause"]) for x in lates))


if __name__ == "__main__":
    main()
