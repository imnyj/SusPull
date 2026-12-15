"""LuST 부분 시나리오(실제 도로망 보조 실험) 결과 집계: data/real_road_lust/runs의 단위별 row.csv -> data/summary/lust_*.csv.

summarize_v5.py와 같은 정의를 쓴다. 다른 점은 읽는 폴더, 출력 이름(lust_*), 환경(env)별 묶음을 기본으로 한다는 것이다.
  .venv/Scripts/python.exe etc/scripts/summarize_lust.py
출력
  lust_summary.csv  (환경 | all) x 방안 x eps: 계층 3·2 백홀(GB), 계층 3·2 늦은 첫 수신(seed 합 건수, 비율, Wilson 95%),
                    eps 초과 여부(late32_max_pooled > eps; 환경 all 행은 초과 환경 수), 위반 시간 비율(단위 평균),
                    첫 수신 지연 평균(ms, 첫 수신 건수 가중), 조절 값(knob) 평균
  lust_pairs.csv    eps별 SusPull(PullKeepE) 대 다른 방안의 계층 3·2 백홀 차이(같은 (환경, seed) 짝의 합 비율, 짝 수)
  lust_calib.csv    조절 기준선의 optuna 기록(환경, 방안별 trial 수, 탐색 공간, eps 0.01 선택값과 추정 seed 지표)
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


def main():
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
