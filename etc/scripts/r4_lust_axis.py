"""Round 4 LuST 집계(paper_design/20 4.1 결정 3, critic 경미-7): data/real_road_lust/runs, seed 11~20.

방안 x 수준(lux_q50, lux_q100) x eps마다 seed 합의 계층 3·2 백홀(GB), 조건부 늦음, seed별 늦음 최댓값과
목표 eps 초과 seed 수. 목표 eps 열: PullKeepE, PullKeepEMean은 target_eps = 2 x eps(분위수 수준), 조절 방안은 eps.
seed 11~13(이전 보고 범위)과 11~20을 함께 낸다.
출력: data/summary/r4_lust_axis.csv
  .venv/Scripts/python.exe etc/scripts/r4_lust_axis.py
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "data" / "real_road_lust" / "runs"
OUT = ROOT / "data" / "summary" / "r4_lust_axis.csv"
LEVEL_METHODS = ("PullKeepE", "PullKeepEMean")
RENAME = {"PullKeepE": "SusPull", "PullKeepEMean": "SusPull-mean", "ProposedDK": "SusPull-sel", "OraclePull": "Oracle-pull"}


def f(r, k):
    try:
        return float(r[k])
    except (KeyError, ValueError):
        return math.nan


groups = defaultdict(list)
for d in sorted(RUNS.glob("*__*")):
    p = d.name.split("__")
    if len(p) != 4 or not (d / "DONE").exists():
        continue
    with open(d / "row.csv", newline="", encoding="utf-8") as fh:
        r = next(csv.DictReader(fh))
    groups[p[0], p[1], p[2]].append((int(p[3][1:]), r))

out = []
for (envn, m, eps), rs in sorted(groups.items()):
    for label, seeds in (("s11-13", range(11, 14)), ("s11-20", range(11, 21))):
        sel = [r for s, r in rs if s in seeds]
        if not sel:
            continue
        target = "" if eps == "none" else (2 * float(eps) if m in LEVEL_METHODS else float(eps))
        o = {"env": envn, "method": RENAME.get(m, m), "code_name": m, "eps_level": "" if eps == "none" else eps,
             "target_eps": target, "seeds": label, "n_units": len(sel),
             "bh32_GB": sum(f(r, "bh32_bytes") for r in sel) / 1e9}
        per_seed = []
        for L in ("T3", "T2"):
            n = sum(f(r, f"n_first_{L}") - f(r, f"n_exempt_{L}") for r in sel)
            k = sum(f(r, f"n_late_{L}") for r in sel)
            o[f"n_late_{L}"] = int(k)
            o[f"latec_{L}"] = k / n if n > 0 else math.nan
        for r in sel:
            v = []
            for L in ("T3", "T2"):
                n = f(r, f"n_first_{L}") - f(r, f"n_exempt_{L}")
                v.append(f(r, f"n_late_{L}") / n if n > 0 else 0.0)
            per_seed.append(max(v))
        o["seed_latec32_max"] = max(per_seed)
        o["n_seed_over_target"] = sum(x > target for x in per_seed) if target != "" else ""
        out.append(o)

keys = list(out[0])
with open(OUT, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(out)
print("wrote", OUT.name, len(out))
for o in out:
    if o["seeds"] == "s11-20" and (o["code_name"] in ("PullKeepE", "OraclePull", "PullOnly", "EarlySub", "Oracle")
                                   or o["target_eps"] in (0.01,)):
        print(o["env"], o["method"], o["eps_level"], o["target_eps"], o["n_units"], f"{o['bh32_GB']:.3f}",
              f"{o['latec_T3']:.3g}", f"{o['latec_T2']:.3g}", f"{o['seed_latec32_max']:.3g}", o["n_seed_over_target"])
