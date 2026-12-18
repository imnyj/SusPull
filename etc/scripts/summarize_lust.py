"""LuST 부분 시나리오(실제 도로망 보조 실험) 결과 집계: data/real_road_lust/runs의 단위별 row.csv -> data/summary/lust_*.csv.

summarize_v5.py와 같은 정의를 쓴다. 다른 점은 읽는 폴더, 출력 이름(lust_*), 환경(env)별 묶음을 기본으로 한다는 것이다.
  .venv/Scripts/python.exe etc/scripts/summarize_lust.py
출력
  lust_summary.csv  (환경 | all) x 방안 x eps: 계층 3·2 백홀(GB), 계층 3·2 늦은 첫 수신(seed 합 건수, 비율, Wilson 95%),
                    eps 초과 여부(late32_max_pooled > eps; 환경 all 행은 초과 환경 수), 위반 시간 비율(단위 평균),
                    첫 수신 지연 평균(ms, 첫 수신 건수 가중), 조절 값(knob) 평균
  lust_pairs.csv    eps별 SusPull(PullKeepE) 대 다른 방안의 계층 3·2 백홀 차이(같은 (환경, seed) 짝의 합 비율, 짝 수)
  lust_calib.csv    조절 기준선의 optuna 기록(환경, 방안별 trial 수, 탐색 공간, eps 0.01 선택값과 추정 seed 지표)
12-18 --r4: 평가 seed 11~20만 읽어 lust_summary_r4.csv, lust_pairs_r4.csv를 쓴다(기존 lust_*.csv는 그대로 둔다).
  OraclePull 포함, 목표 eps 열(PullKeepE 계열 = 2 x 수준), seed 간 평균과 t 기반 95% 신뢰구간(seedmean_*, seedci_*).
  .venv/Scripts/python.exe etc/scripts/summarize_lust.py --r4
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LUSTD = ROOT / "data" / "real_road_lust"
RUNS = LUSTD / "runs"
CALIB = LUSTD / "calib"
OUT = ROOT / "data" / "summary"
BASE = "PullKeepE"
RENAME = {"PullKeepE": "SusPull", "PullKeepEMean": "SusPull-mean", "ProposedDK": "SusPull-sel"}
ORDER = ["PullKeepE", "PullKeepEMean", "ProposedDK", "PullKeepQ", "PullQ", "EarlySubQ", "PullOnly", "EarlySub",
         "Oracle"]
OPTUNA_SPACE = {"PullQ": (0.0005, 0.9), "EarlySubQ": (0.0005, 0.5), "PullKeepQ": (0.0005, 0.5)}   # run.py와 같다
LAYERS = ("T3", "T2")
Z = 1.959963984540054


def wilson(k, n):
    if n <= 0:
        return math.nan, math.nan
    p = k / n
    den = 1.0 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / den
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def f(r, k):
    try:
        return float(r[k])
    except (KeyError, ValueError, TypeError):
        return math.nan


def load_rows(runs=RUNS):
    rows = []
    for d in sorted(Path(runs).glob("*__*")):
        if (d / "DONE").exists() and (d / "row.csv").exists():
            with open(d / "row.csv", newline="", encoding="utf-8") as fh:
                rows += list(csv.DictReader(fh))
    return rows


def write(name, rows, out=OUT):
    if not rows:
        return
    out.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    tmp = out / (name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out / name)
    print(f"wrote {name} ({len(rows)} rows)")


def pooled(rs):
    """단위 묶음의 합계 지표(seed 합)."""
    o = {"n_units": len(rs), "seeds": ";".join(sorted({r["seed"] for r in rs}, key=int)),
         "bh32_GB": sum(f(r, "bh32_bytes") for r in rs) / 1e9}
    worst = 0.0
    for L in LAYERS:
        n = sum(f(r, f"n_first_{L}") for r in rs)
        k = sum(f(r, f"n_late_{L}") for r in rs)
        x = sum(f(r, f"n_exempt_{L}") for r in rs)
        lo, hi = wilson(k, n - x)
        p = k / (n - x) if n - x > 0 else math.nan
        o.update({f"n_first_{L}": int(n), f"n_exempt_{L}": int(x), f"n_late_{L}": int(k), f"latec_{L}": p,
                  f"latec_lo_{L}": lo, f"latec_hi_{L}": hi})
        if p == p:
            worst = max(worst, p)
        v = [f(r, f"viol_{L}") for r in rs]
        v = [a for a in v if a == a]
        o[f"viol_{L}_mean"] = sum(v) / len(v) if v else math.nan
        w = [(f(r, f"first_ms_{L}"), f(r, f"n_first_{L}")) for r in rs]
        w = [(a, b) for a, b in w if a == a and b == b and b > 0]
        o[f"first_ms_{L}"] = sum(a * b for a, b in w) / sum(b for _, b in w) if w else math.nan
    o["late32_max_pooled"] = worst
    kn = [f(r, "knob") for r in rs]
    kn = [a for a in kn if a == a]
    o["knob_mean"] = sum(kn) / len(kn) if kn else ""
    return o


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["env"], r["method"], r["eps"]].append(r)
        groups["all", r["method"], r["eps"]].append(r)
    out = []
    envs = sorted({k[0] for k in groups if k[0] != "all"}, key=lambda e: float(e.split("_q")[1])) + ["all"]
    for env in envs:
        for m in ORDER + sorted({k[1] for k in groups} - set(ORDER)):
            for eps in sorted({k[2] for k in groups if k[0] == env and k[1] == m}, key=lambda e: float(e or -1)):
                rs = groups[env, m, eps]
                o = {"env": env, "method": RENAME.get(m, m), "code_name": m, "eps": eps, **pooled(rs)}
                if eps not in ("", None):
                    e = float(eps)
                    if env == "all":
                        per = defaultdict(list)
                        for r in rs:
                            per[r["env"]].append(r)
                        over = [en for en, er in per.items() if pooled(er)["late32_max_pooled"] > e]
                        o["exceeds_eps"] = ""
                        o["n_env_over_eps"] = len(over)
                        o["env_over_eps"] = ";".join(sorted(over))
                    else:
                        o["exceeds_eps"] = o["late32_max_pooled"] > e
                out.append(o)
    return out


def pairs(rows):
    by = defaultdict(dict)
    for r in rows:
        by[r["method"], r["eps"]][r["env"], r["seed"]] = r
    out = []
    for (m, eps), d in sorted(by.items()):
        if m != BASE:
            continue
        for (m2, eps2), d2 in sorted(by.items()):
            if m2 == BASE or eps2 not in ("", eps):
                continue
            keys = sorted(set(d) & set(d2))
            if not keys:
                continue
            a = sum(f(d[k], "bh32_bytes") for k in keys)
            b = sum(f(d2[k], "bh32_bytes") for k in keys)
            envs = sorted({k[0] for k in keys})
            per_env = {}
            for e in envs:
                ks = [k for k in keys if k[0] == e]
                per_env[e] = sum(f(d[k], "bh32_bytes") for k in ks) / sum(f(d2[k], "bh32_bytes") for k in ks) - 1
            out.append({"eps": eps, "vs": RENAME.get(m2, m2), "vs_code_name": m2, "n_pairs": len(keys),
                        "bh32_rel_diff": a / b - 1.0,
                        **{f"bh32_rel_diff_{e}": v for e, v in per_env.items()}})
    return out


def calib_rows(calib=CALIB):
    out = []
    for p in sorted(Path(calib).glob("*_grid.csv")):
        env, m = p.name.split("__")[0], p.name.split("__")[1].replace("_grid.csv", "")
        with open(p, newline="", encoding="utf-8") as fh:
            rs = list(csv.DictReader(fh))
        if not rs:
            continue
        ok = [r for r in rs if f(r, "late32_max") <= 0.01]
        best = min(ok, key=lambda r: (f(r, "bh32_bytes"), f(r, "knob"))) if ok else \
            min(rs, key=lambda r: (f(r, "late32_max"), f(r, "bh32_bytes")))
        lo, hi = OPTUNA_SPACE.get(m, ("", ""))
        out.append({"env": env, "method": m, "optuna": "TPE (seed 20261208), log-uniform", "space_lo": lo,
                    "space_hi": hi, "n_trials": len(rs), "fit_seeds": "1;2;3",
                    "best_knob_eps0.01": f(best, "knob"), "best_meets_eps0.01": bool(ok),
                    "best_fit_late32_max": f(best, "late32_max"), "best_fit_bh32_GB": f(best, "bh32_bytes") / 1e9,
                    "knob_min_tried": min(f(r, "knob") for r in rs), "knob_max_tried": max(f(r, "knob") for r in rs)})
    return out


# ---------- 12-18 Round 4(paper_design/20 4.8): 평가 seed 11~20, seed 간 95% 신뢰구간, OraclePull, 목표 eps ----------
LEVEL_METHODS = ("PullKeepE", "PullKeepEMean")     # eps 열 = 분위수 수준, 목표 eps = 2 x 수준(4.1절 결정 3)
R4_SEEDS = tuple(range(11, 21))
T975 = {2: 4.302652729749464, 3: 3.182446305284263, 4: 2.7764451051977987, 5: 2.5705818366147395,
        6: 2.4469118487916806, 7: 2.3646242510102993, 8: 2.306004135204166, 9: 2.2621571627982053,
        10: 2.2281388519649385}                 # t 분포 0.975 분위수(자유도 = seed 수 - 1)


def target_of(m, eps):
    if eps in ("", None):
        return ""
    return 2.0 * float(eps) if m in LEVEL_METHODS else float(eps)


def mean_ci(v):
    """seed 값 목록의 평균과 t 기반 95% 신뢰구간(반폭). seed 1개면 구간 없음."""
    v = [x for x in v if x == x]
    n = len(v)
    if n == 0:
        return math.nan, math.nan, math.nan
    m = sum(v) / n
    if n < 2:
        return m, math.nan, math.nan
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1))
    h = T975.get(n - 1, Z) * sd / math.sqrt(n)
    return m, m - h, m + h


def per_seed_metrics(rs):
    """같은 seed의 단위(환경 all이면 두 수준)를 합친 seed별 지표: 백홀 GB, 계층 3·2 조건부 늦음, 그 최댓값,
    첫 수신 지연(첫 수신 건수 가중, ms)."""
    by = defaultdict(list)
    for r in rs:
        by[int(r["seed"])].append(r)
    out = {}
    for s, g in sorted(by.items()):
        o = {"bh32_GB": sum(f(r, "bh32_bytes") for r in g) / 1e9}
        worst = 0.0
        for L in LAYERS:
            n = sum(f(r, f"n_first_{L}") - f(r, f"n_exempt_{L}") for r in g)
            k = sum(f(r, f"n_late_{L}") for r in g)
            o[f"latec_{L}"] = k / n if n > 0 else math.nan
            worst = max(worst, o[f"latec_{L}"]) if n > 0 else worst
            w = [(f(r, f"first_ms_{L}"), f(r, f"n_first_{L}")) for r in g]
            w = [(a, b) for a, b in w if a == a and b > 0]
            o[f"first_ms_{L}"] = sum(a * b for a, b in w) / sum(b for _, b in w) if w else math.nan
        o["late32_max"] = worst
        out[s] = o
    return out


def summary_r4(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["env"], r["method"], r["eps"]].append(r)
        groups["all", r["method"], r["eps"]].append(r)
    order = ORDER + ["OraclePull"]
    out = []
    envs = sorted({k[0] for k in groups if k[0] != "all"}, key=lambda e: float(e.split("_q")[1])) + ["all"]
    for env in envs:
        for m in order + sorted({k[1] for k in groups} - set(order)):
            for eps in sorted({k[2] for k in groups if k[0] == env and k[1] == m}, key=lambda e: float(e or -1)):
                rs = groups[env, m, eps]
                te = target_of(m, eps)
                o = {"env": env, "method": RENAME.get(m, m), "code_name": m, "eps_level_or_knob_eps": eps,
                     "target_eps": te, "n_seeds": len({r["seed"] for r in rs}), **pooled(rs)}
                ps = per_seed_metrics(rs)
                for c in ("bh32_GB", "latec_T3", "latec_T2", "late32_max", "first_ms_T3", "first_ms_T2"):
                    mu, lo, hi = mean_ci([v[c] for v in ps.values()])
                    o[f"seedmean_{c}"], o[f"seedci_lo_{c}"], o[f"seedci_hi_{c}"] = mu, lo, hi
                if te != "":
                    o["n_seed_over_target"] = sum(v["late32_max"] > te for v in ps.values())
                    if env != "all":
                        o["exceeds_target_pooled"] = o["late32_max_pooled"] > te
                out.append(o)
    return out


def pairs_r4(rows):
    """목표 eps마다 SusPull(수준 = 목표/2) 대 다른 방안(조절 방안은 eps = 목표, 수준 방안은 같은 수준, 조절 없는
    방안은 eps 없음)의 계층 3·2 백홀 상대 차이. 같은 (환경, seed) 짝의 합 비율과, seed별 비율(두 수준 합)의
    평균과 95% 신뢰구간."""
    by = defaultdict(dict)
    for r in rows:
        by[r["method"], r["eps"]][r["env"], r["seed"]] = r
    out = []
    for (m, eps), d in sorted(by.items()):
        if m != BASE:
            continue
        te = target_of(m, eps)
        for (m2, eps2), d2 in sorted(by.items()):
            if m2 == BASE:
                continue
            if not (eps2 == "" or (m2 in LEVEL_METHODS and eps2 == eps)
                    or (m2 not in LEVEL_METHODS and eps2 != "" and abs(float(eps2) - te) < 1e-12)):
                continue
            keys = sorted(set(d) & set(d2))
            if not keys:
                continue
            a = sum(f(d[k], "bh32_bytes") for k in keys)
            b = sum(f(d2[k], "bh32_bytes") for k in keys)
            seeds = sorted({k[1] for k in keys}, key=int)
            per = [sum(f(d[k], "bh32_bytes") for k in keys if k[1] == s)
                   / sum(f(d2[k], "bh32_bytes") for k in keys if k[1] == s) - 1 for s in seeds]
            mu, lo, hi = mean_ci(per)
            o = {"target_eps": te, "suspull_level": eps, "vs": RENAME.get(m2, m2), "vs_code_name": m2,
                 "vs_eps": eps2, "n_pairs": len(keys), "n_seeds": len(seeds),
                 "bh32_rel_diff_pooled": a / b - 1.0, "bh32_rel_diff_seedmean": mu,
                 "bh32_rel_diff_seedci_lo": lo, "bh32_rel_diff_seedci_hi": hi}
            for e in sorted({k[0] for k in keys}):
                ks = [k for k in keys if k[0] == e]
                o[f"bh32_rel_diff_pooled_{e}"] = (sum(f(d[k], "bh32_bytes") for k in ks)
                                                  / sum(f(d2[k], "bh32_bytes") for k in ks) - 1)
            out.append(o)
    return out


def main():
    if "--r4" in sys.argv:
        # 기존 lust_*.csv(seed 11~13 원고 표)는 덮어쓰지 않는다
        rows = [r for r in load_rows() if int(r["seed"]) in R4_SEEDS]
        print(f"rows {len(rows)} (seeds 11-20)")
        write("lust_summary_r4.csv", summary_r4(rows))
        write("lust_pairs_r4.csv", pairs_r4(rows))
        return 0
    rows = load_rows()
    print(f"rows {len(rows)}")
    if not rows:
        return 1
    write("lust_summary.csv", summary(rows))
    write("lust_pairs.csv", pairs(rows))
    write("lust_calib.csv", calib_rows())
    return 0


if __name__ == "__main__":
    sys.exit(main())
