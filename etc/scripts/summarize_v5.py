"""12-11 재실행(계층 2 되풀이 수정 뒤, paper_design/17) 결과 집계: data/runs_v5의 단위별 row.csv -> data/summary/v5_*.csv.
summarize_v4.py의 복사본이다. 다른 점: 읽는 폴더(runs_v5), 출력 이름(v5_*), 논문 이름 대응, 짝 비교의 기준 방안(ProposedDK).

지표: bh32_bytes(계층 3·2 백홀), 늦은 첫 수신(계층 3, 2의 조건부 확률과 둘 중 최댓값). 건수를 합쳐 Wilson 구간을 내고,
방안 사이 차이는 환경 단위(같은 환경의 seed를 한 묶음) 부트스트랩으로 구간을 낸다.
  uv run python etc/scripts/summarize_v5.py            # 있는 결과만으로 집계(진행 중에도 실행 가능)
  uv run python etc/scripts/summarize_v5.py --runs data/runs_v4 --out <임시 폴더>   # 점검용: 다른 폴더를 읽고 쓴다
"""
import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "data" / "runs_v5"
OUT = ROOT / "data" / "summary"
PREFIX = "v5"
BASE = "PullKeepE"           # 짝 비교의 기준 방안(논문 이름 SusPull). 12-14 LP1-25 (나): 제안 방안 = 항상 유지
RENAME = {"PullKeepE": "SusPull", "PullKeepEMean": "SusPull-mean", "ProposedDK": "SusPull-sel",
          "ProposedD": "SusPull-sel-sub", "ProposedDKMean": "SusPull-sel-mean", "ProposedDKHold": "SusPull-sel-hold",
          # 이전 제안 방안(첫 수신 전용 구독)의 변형
          "Proposed": "SusPull-sub-hold", "ProposedHo": "SusPull-sub-arrive", "ProposedDMean": "SusPull-sub-mean"}
LAYERS = ("T3", "T2")
Z = 1.959963984540054


def load_rows():
    rows = []
    for d in sorted(RUNS.glob("*__*")):
        if (d / "DONE").exists() and (d / "row.csv").exists():
            with open(d / "row.csv", newline="", encoding="utf-8") as fh:
                rows += list(csv.DictReader(fh))
    return rows


def variant(key):
    """단위 키의 실행 변형 꼬리표(없으면 base)."""
    parts = key.split("__")
    return "__".join(parts[4:]) if len(parts) > 4 else "base"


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
    except (KeyError, ValueError):
        return math.nan


def write(name, rows):
    if not rows:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    tmp = OUT / (name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(OUT / name)
    print(f"wrote {name} ({len(rows)} rows)")


def boot_ratio(a, b, env, n_boot=4000, seed=20261208):
    """sum(a)/sum(b) - 1의 환경 블록 부트스트랩 95% 구간(a, b는 같은 (환경, seed) 순서)."""
    envs = sorted(set(env))
    idx = {e: np.flatnonzero(np.asarray(env) == e) for e in envs}
    sa = np.array([a[idx[e]].sum() for e in envs])
    sb = np.array([b[idx[e]].sum() for e in envs])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(envs), (n_boot, len(envs)))
    v = sa[pick].sum(1) / sb[pick].sum(1) - 1.0
    return float(sa.sum() / sb.sum() - 1.0), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main():
    global RUNS, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=None, help="읽을 runs 폴더(기본 data/runs_v5)")
    ap.add_argument("--out", default=None, help="쓸 폴더(기본 data/summary). 파일 이름은 v5_*.csv")
    a = ap.parse_args()
    if a.runs:
        RUNS = Path(a.runs).resolve()
    if a.out:
        OUT = Path(a.out).resolve()
    rows = load_rows()
    print(f"rows {len(rows)}")
    if not rows:
        return 1
    groups = defaultdict(list)
    for r in rows:
        groups[variant(r["key"]), r["method"], r["eps"]].append(r)
    # 1) 방안별 합계
    summ = []
    for (var, m, eps), rs in sorted(groups.items()):
        o = {"variant": var, "method": RENAME.get(m, m), "code_name": m, "eps": eps, "n_units": len(rs),
             "n_envs": len({r["env"] for r in rs}),
             "bh32_GB": sum(f(r, "bh32_bytes") for r in rs) / 1e9,
             "bh32_data_GB": sum(f(r, "bh32_data") for r in rs) / 1e9,
             "bh32_ctrl_GB": sum(f(r, "bh32_ctrl") for r in rs) / 1e9,
             "bh32_route_GB": sum(f(r, "bh32_route") for r in rs) / 1e9}
        worst = 0.0
        for L in LAYERS:
            n = sum(f(r, f"n_first_{L}") for r in rs)
            k = sum(f(r, f"n_late_{L}") for r in rs)
            x = sum(f(r, f"n_exempt_{L}") for r in rs)
            lo, hi = wilson(k, n - x)
            o.update({f"n_first_{L}": int(n), f"n_late_{L}": int(k), f"n_exempt_{L}": int(x),
                      f"exempt_frac_{L}": x / n if n else math.nan,
                      f"late_uncond_{L}": k / n if n else math.nan,
                      f"latec_{L}": k / (n - x) if n - x > 0 else math.nan, f"latec_lo_{L}": lo, f"latec_hi_{L}": hi})
            if n - x > 0:
                worst = max(worst, k / (n - x))
        o["late32_max_pooled"] = worst
        # 환경별(같은 환경의 seed 합) 최댓값이 eps를 넘는 환경 수
        if eps not in ("", None):
            e = float(eps)
            by_env = defaultdict(lambda: defaultdict(float))
            for r in rs:
                for L in LAYERS:
                    by_env[r["env"]][f"k{L}"] += f(r, f"n_late_{L}")
                    by_env[r["env"]][f"n{L}"] += f(r, f"n_first_{L}") - f(r, f"n_exempt_{L}")
            over = [env for env, d in by_env.items()
                    if max((d[f"k{L}"] / d[f"n{L}"]) if d[f"n{L}"] > 0 else 0.0 for L in LAYERS) > e]
            o["n_env_over_eps"] = len(over)
            o["env_over_eps"] = ";".join(sorted(over)[:10])
        for k2 in ("sig_Subscribe_T3", "sig_PullReq_T3", "sig_Notify_T3", "sig_RouteReport", "sig_PredUpdate",
                   "push_frac_T3", "push_frac_T2", "first_ms_T3"):
            v = [f(r, k2) for r in rs]
            v = [x for x in v if not math.isnan(x)]
            if v:
                o[k2 + ("_mean" if k2.startswith(("push", "first")) else "_sum")] = (
                    float(np.mean(v)) if k2.startswith(("push", "first")) else float(np.sum(v)))
        summ.append(o)
    write(f"{PREFIX}_summary.csv", summ)

    # 2) 짝 비교: 같은 변형, 같은 (환경, seed)에서 SusPull(BASE = PullKeepE, eps) 대 다른 방안
    pairs = []
    by = defaultdict(dict)
    for r in rows:
        by[variant(r["key"]), r["method"], r["eps"]][r["env"], r["seed"]] = r
    for (var, m, eps), d in sorted(by.items()):
        if m != BASE:
            continue
        for (var2, m2, eps2), d2 in sorted(by.items()):
            if var2 != var or m2 == BASE or eps2 not in ("", eps):
                continue
            keys = sorted(set(d) & set(d2))
            if len(keys) < 10:
                continue
            a = np.array([f(d[k], "bh32_bytes") for k in keys])
            b = np.array([f(d2[k], "bh32_bytes") for k in keys])
            env = [k[0] for k in keys]
            est, lo, hi = boot_ratio(a, b, env)
            o = {"variant": var, "eps": eps, "vs": RENAME.get(m2, m2), "n_pairs": len(keys),
                 "n_envs": len(set(env)), "bh32_rel_diff": est, "bh32_rel_lo": lo, "bh32_rel_hi": hi}
            for L in LAYERS:
                k1 = sum(f(d[k], f"n_late_{L}") for k in keys)
                n1 = sum(f(d[k], f"n_first_{L}") - f(d[k], f"n_exempt_{L}") for k in keys)
                k2 = sum(f(d2[k], f"n_late_{L}") for k in keys)
                n2 = sum(f(d2[k], f"n_first_{L}") - f(d2[k], f"n_exempt_{L}") for k in keys)
                o[f"latec_{L}_laps"] = k1 / n1 if n1 else math.nan
                o[f"latec_{L}_vs"] = k2 / n2 if n2 else math.nan
            pairs.append(o)
    write(f"{PREFIX}_pairs_vs_laps.csv", pairs)

    # 3) 환경별(기본 변형): 그림용
    envrows = []
    for (var, m, eps), rs in sorted(groups.items()):
        if var != "base":
            continue
        be = defaultdict(list)
        for r in rs:
            be[r["env"]].append(r)
        for env, er in sorted(be.items()):
            o = {"method": RENAME.get(m, m), "eps": eps, "env": env, "density": er[0]["density"],
                 "speed_kmh": er[0]["speed_kmh"], "n_seeds": len(er),
                 "bh32_GB": sum(f(r, "bh32_bytes") for r in er) / 1e9}
            for L in LAYERS:
                k = sum(f(r, f"n_late_{L}") for r in er)
                n = sum(f(r, f"n_first_{L}") - f(r, f"n_exempt_{L}") for r in er)
                o[f"latec_{L}"] = k / n if n > 0 else math.nan
            o["knob_mean"] = float(np.nanmean([f(r, "knob") for r in er])) if er[0].get("knob") else ""
            for c in ("push_frac_T3", "push_frac_T2"):
                v = [f(r, c) for r in er if r.get(c) not in (None, "")]
                o[c] = float(np.nanmean(v)) if v else ""
            envrows.append(o)
    write(f"{PREFIX}_by_env.csv", envrows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
