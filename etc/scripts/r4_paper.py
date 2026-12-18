"""Round 4 4.8(2): 원고용 격자 요약 data/summary/r4_paper.csv(numcheck용 백분율 사본 포함).

읽는 곳: data/runs_v5(기본 변형, 키 4부분)의 모든 방안, data/runs_r4(OraclePull, PullKeepE 수준 0.0005, 0.0025, 0.025).
target_eps: PullKeepE, PullKeepEMean은 2 x 수준(eps 열), 다른 조절 방안은 eps 그대로, 조절 없는 방안은 빈칸.
열 이름 규칙(원고 수치와 맞추기 위해 평균 방식을 밝힌다):
  *_pooled   = 490단위 건수 합의 비율 또는 바이트 합(합산 기준)
  *_unitmean = 단위(환경 x seed) 값의 단순 평균(예전 viol_v5.py, 원고 15.079 ms 등의 방식)
  *_pct      = 같은 값 x 100(백분율 사본)
첫 수신 지연 first_ms_{L}_pooled = sum(first_ms x 받은 진입 수) / sum(받은 진입 수), 받은 진입 수 = n_first x (1 - norecv).
  .venv/Scripts/python.exe etc/scripts/r4_paper.py
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V5, R4 = ROOT / "data" / "runs_v5", ROOT / "data" / "runs_r4"
OUT = ROOT / "data" / "summary" / "r4_paper.csv"
LEVEL_METHODS = ("PullKeepE", "PullKeepEMean")
RENAME = {"PullKeepE": "SusPull", "PullKeepEMean": "SusPull-mean", "ProposedDK": "SusPull-sel",
          "OraclePull": "Oracle-pull"}
LAYERS = ("T3", "T2")


def f(r, k):
    try:
        return float(r[k])
    except (KeyError, ValueError, TypeError):
        return math.nan


def load(runs, want=None):
    g = defaultdict(list)
    for d in sorted(runs.glob("*__*")):
        p = d.name.split("__")
        if len(p) != 4 or not (d / "DONE").exists():
            continue
        if want is not None and (p[1], p[2]) not in want and (p[1], "*") not in want:
            continue
        with open(d / "row.csv", newline="", encoding="utf-8") as fh:
            g[p[1], p[2], runs.name].append(next(csv.DictReader(fh)))
    return g


groups = load(V5)
groups.update(load(R4, {("OraclePull", "none"), ("PullKeepE", "0.0005"), ("PullKeepE", "0.0025"),
                        ("PullKeepE", "0.025")}))
out = []
for (m, eps, src), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], float(kv[0][1]) if kv[0][1] != "none" else -1)):
    te = "" if eps == "none" else (2 * float(eps) if m in LEVEL_METHODS else float(eps))
    o = {"method": RENAME.get(m, m), "code_name": m, "eps_col": "" if eps == "none" else eps,
         "eps_col_meaning": "quantile_level" if m in LEVEL_METHODS else ("target" if eps != "none" else ""),
         "target_eps": te, "source": src, "n_units": len(rs), "n_envs": len({r["env"] for r in rs}),
         "bh32_GB_pooled": sum(f(r, "bh32_bytes") for r in rs) / 1e9,
         "bh32_route_GB_pooled": sum(f(r, "bh32_route") for r in rs) / 1e9}
    worst = 0.0
    for L in LAYERS:
        n = sum(f(r, f"n_first_{L}") for r in rs)
        x = sum(f(r, f"n_exempt_{L}") for r in rs)
        k = sum(f(r, f"n_late_{L}") for r in rs)
        got = sum(f(r, f"n_first_{L}") * (1 - (f(r, f"norecv_{L}") if f(r, f"norecv_{L}") == f(r, f"norecv_{L}") else 0))
                  for r in rs)
        fm = [(f(r, f"first_ms_{L}"), f(r, f"n_first_{L}") * (1 - (f(r, f"norecv_{L}")
                                                                    if f(r, f"norecv_{L}") == f(r, f"norecv_{L}") else 0)))
              for r in rs]
        fm = [(a, b) for a, b in fm if a == a and b > 0]
        lc = k / (n - x) if n - x > 0 else math.nan
        lu = k / n if n else math.nan
        unit_lc = [f(r, f"latec_{L}") for r in rs]
        unit_lc = [v for v in unit_lc if v == v]
        o.update({
            f"n_first_{L}": int(n), f"n_late_{L}": int(k), f"n_exempt_{L}": int(x), f"n_received_{L}": round(got),
            f"latec_{L}_pooled": lc, f"latec_{L}_pooled_pct": 100 * lc,
            f"late_uncond_{L}_pooled": lu, f"late_uncond_{L}_pooled_pct": 100 * lu,
            f"latec_{L}_unitmean": sum(unit_lc) / len(unit_lc) if unit_lc else math.nan,
            f"latec_{L}_unitmean_pct": 100 * sum(unit_lc) / len(unit_lc) if unit_lc else math.nan,
            f"first_ms_{L}_pooled": sum(a * b for a, b in fm) / sum(b for _, b in fm) if fm else math.nan,
            f"first_ms_{L}_unitmean": sum(a for a, _ in fm) / len(fm) if fm else math.nan})
        if lc == lc:
            worst = max(worst, lc)
    o["late32_max_pooled"] = worst
    o["late32_max_pooled_pct"] = 100 * worst
    if te != "":
        by = defaultdict(lambda: defaultdict(float))
        for r in rs:
            for L in LAYERS:
                by[r["env"]][f"k{L}"] += f(r, f"n_late_{L}")
                by[r["env"]][f"n{L}"] += f(r, f"n_first_{L}") - f(r, f"n_exempt_{L}")
        o["n_env_over_target"] = sum(max((d[f"k{L}"] / d[f"n{L}"]) if d[f"n{L}"] > 0 else 0.0 for L in LAYERS) > te
                                     for d in by.values())
    out.append(o)
keys = []
for o in out:
    keys += [k for k in o if k not in keys]
with open(OUT, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(out)
print("wrote", OUT.name, len(out))
for o in out:
    if o["code_name"] in ("ReA", "PullOnly", "EarlySub", "OraclePull", "Oracle") or (
            o["code_name"] == "PullKeepE") or o["target_eps"] == 0.01:
        print(f"{o['method']:14s} {o['eps_col']:7s} te={o['target_eps']!s:6s} bh={o['bh32_GB_pooled']:.3f} "
              f"latecT3={o['latec_T3_pooled_pct']:.5g}% firstT3 pooled={o['first_ms_T3_pooled']:.4f} "
              f"unitmean={o['first_ms_T3_unitmean']:.4f} over={o.get('n_env_over_target', '')}")
