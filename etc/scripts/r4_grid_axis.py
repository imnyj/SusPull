"""Round 4 2단계 격자 집계(paper_design/20 4.1 결정 3, critic 경미-7, 중요-1).

(1) r4_grid_axis.csv: SusPull(PullKeepE)의 목표 eps 축. target_eps = 2 x 분위수 수준(eps 열).
    수준 0.0005, 0.0025, 0.025는 data/runs_r4, 0.005, 0.01, 0.05는 data/runs_v5(기본 변형, 꼬리표 없는 키)에서 읽는다.
    열: 계층 3·2 백홀(GB, 데이터/제어/경로), 조건부 늦음(합산, Wilson 95%), 합산 최댓값, 환경 단위(seed 합) 늦음이
    목표 eps를 넘는 환경 수. 비교로 OraclePull(runs_r4)과 PullOnly(runs_v5)를 같은 표에 둔다(target_eps 빈칸).
(2) r4_oraclepull_vs_pullonly.csv: 같은 (환경, seed)에서 OraclePull 백홀 - PullOnly 백홀. 비율이 0 이상인 단위 수(critic 중요-1).
  .venv/Scripts/python.exe etc/scripts/r4_grid_axis.py
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R4, V5 = ROOT / "data" / "runs_r4", ROOT / "data" / "runs_v5"
OUT = ROOT / "data" / "summary"
Z = 1.959963984540054
LAYERS = ("T3", "T2")
LEVEL_SRC = {"0.0005": R4, "0.0025": R4, "0.025": R4, "0.005": V5, "0.01": V5, "0.05": V5}


def rows_of(runs, method, eps):
    out = []
    for d in sorted(runs.glob(f"*__{method}__{eps}__s*")):
        if len(d.name.split("__")) == 4 and (d / "DONE").exists():
            with open(d / "row.csv", newline="", encoding="utf-8") as fh:
                out += list(csv.DictReader(fh))
    return out


def f(r, k):
    try:
        return float(r[k])
    except (KeyError, ValueError):
        return math.nan


def wilson(k, n):
    if n <= 0:
        return math.nan, math.nan
    p = k / n
    den = 1.0 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / den
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def summarize(rs, name, level, target, src):
    o = {"method": name, "code_name": rs[0]["method"] if rs else "", "eps_level": level, "target_eps": target,
         "source": src, "n_units": len(rs), "n_envs": len({r["env"] for r in rs})}
    for c in ("bh32_bytes", "bh32_data", "bh32_ctrl", "bh32_route"):
        o[c.replace("_bytes", "") + "_GB"] = sum(f(r, c) for r in rs) / 1e9
    worst = 0.0
    for L in LAYERS:
        n = sum(f(r, f"n_first_{L}") for r in rs)
        k = sum(f(r, f"n_late_{L}") for r in rs)
        x = sum(f(r, f"n_exempt_{L}") for r in rs)
        lo, hi = wilson(k, n - x)
        o.update({f"n_late_{L}": int(k), f"latec_{L}": k / (n - x) if n - x > 0 else math.nan,
                  f"latec_lo_{L}": lo, f"latec_hi_{L}": hi})
        if n - x > 0:
            worst = max(worst, k / (n - x))
    o["late32_max_pooled"] = worst
    if target not in ("", None):
        by_env = defaultdict(lambda: defaultdict(float))
        for r in rs:
            for L in LAYERS:
                by_env[r["env"]][f"k{L}"] += f(r, f"n_late_{L}")
                by_env[r["env"]][f"n{L}"] += f(r, f"n_first_{L}") - f(r, f"n_exempt_{L}")
        over = [e for e, d in by_env.items()
                if max((d[f"k{L}"] / d[f"n{L}"]) if d[f"n{L}"] > 0 else 0.0 for L in LAYERS) > float(target)]
        o["n_env_over_target"] = len(over)
        o["env_over_target"] = ";".join(sorted(over)[:10])
    o["first_ms_T3_mean_units"] = float(np.nanmean([f(r, "first_ms_T3") for r in rs])) if rs else math.nan
    return o


def write(name, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / (name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(OUT / name)
    print(f"wrote {name} ({len(rows)} rows)")


def main():
    table = []
    for lv in sorted(LEVEL_SRC, key=float):
        src = LEVEL_SRC[lv]
        rs = rows_of(src, "PullKeepE", lv)
        table.append(summarize(rs, "SusPull", lv, f"{2 * float(lv):g}", src.name))
    op = rows_of(R4, "OraclePull", "none")
    po = rows_of(V5, "PullOnly", "none")
    table.append(summarize(op, "Oracle-pull", "", "", R4.name))
    table.append(summarize(po, "PullOnly", "", "", V5.name))
    write("r4_grid_axis.csv", table)
    # OraclePull - PullOnly(같은 단위)
    pmap = {(r["env"], r["seed"]): r for r in po}
    pr = []
    for r in op:
        q = pmap.get((r["env"], r["seed"]))
        if q is None:
            continue
        a, b = f(r, "bh32_bytes"), f(q, "bh32_bytes")
        pr.append({"env": r["env"], "seed": r["seed"], "bh32_oraclepull": a, "bh32_pullonly": b,
                   "rel_diff": a / b - 1.0, "late_T3_oraclepull": int(f(r, "n_late_T3")),
                   "late_T2_oraclepull": int(f(r, "n_late_T2")), "late_T3_pullonly": int(f(q, "n_late_T3"))})
    write("r4_oraclepull_vs_pullonly.csv", pr)
    if pr:
        d = np.array([x["rel_diff"] for x in pr])
        print(f"OraclePull vs PullOnly: units {len(d)}, rel_diff >= 0: {(d >= 0).sum()}, "
              f"min {d.min():.6f}, median {np.median(d):.6f}, max {d.max():.6f}, "
              f"pooled {sum(x['bh32_oraclepull'] for x in pr) / sum(x['bh32_pullonly'] for x in pr) - 1:.6f}")
    for o in table:
        print({k: o[k] for k in ("method", "eps_level", "target_eps", "n_units", "bh32_GB", "latec_T3", "latec_T2",
                                 "late32_max_pooled") if k in o}, "over", o.get("n_env_over_target", ""))


if __name__ == "__main__":
    main()
