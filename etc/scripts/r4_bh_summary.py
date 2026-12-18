"""Round 4 확률 백홀 지연 실험 집계(paper_design/20 4.1 결정 4, 4.2 정의).

runs 폴더(기본 data/runs_r4_bh)의 row.csv를 읽어 방안 x 지연 분포마다 계층 3, 2의 첫 수신 지연(평균, p95, p99는
단위값의 첫 수신 건수 가중 평균, 최댓값은 최대), 늦음 비율(합산 n_late / n_first, 조건부 latec), 백홀 GB를 낸다.
p95, p99의 단위 가중 평균은 합친 분포의 분위수와 같지 않다(INFERRED 근사). 목표 eps 열: PullKeepE 계열은
target_eps = 2 x eps(분위수 수준), 그 밖은 eps 그대로(critic 경미-7).
  .venv/Scripts/python.exe etc/scripts/r4_bh_summary.py [runs 폴더] [출력 csv]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
runs = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "runs_r4_bh"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "summary" / "r4_bh_delay.csv"
LEVEL_METHODS = ("PullKeepE", "PullKeepEMean")

rows = [pd.read_csv(d / "row.csv") for d in sorted(runs.glob("*__*")) if (d / "DONE").exists()]
u = pd.concat(rows, ignore_index=True)
u["bh_dist"] = u["bh_dist"].fillna("fixed")
u["eps_level"] = u["eps"]
u["target_eps"] = np.where(u["method"].isin(LEVEL_METHODS), 2 * u["eps"], u["eps"])
recs = []
for (m, dist, te), g in u.groupby(["method", "bh_dist", "target_eps"], dropna=False):
    r = {"method": m, "bh_dist": dist, "target_eps": te, "eps_level": g["eps_level"].iloc[0], "n_units": len(g)}
    for L in ("T3", "T2"):
        n, nl, nx = g[f"n_first_{L}"], g[f"n_late_{L}"], g[f"n_exempt_{L}"]
        w = n * (1 - g[f"norecv_{L}"].fillna(0))
        r[f"first_mean_ms_{L}"] = float((g[f"first_ms_{L}"] * w).sum() / w.sum())
        for q in ("p50", "p95", "p99", "p99.9"):
            r[f"first_{q}_ms_{L}_wavg"] = float((g[f"first_{q}_ms_{L}"] * w).sum() / w.sum())
        r[f"first_max_ms_{L}"] = float(g[f"first_max_ms_{L}"].max())
        r[f"late_{L}"] = float(nl.sum() / n.sum())
        r[f"latec_{L}"] = float(nl.sum() / (n - nx).sum())
        r[f"n_late_{L}"] = int(nl.sum())
        r[f"n_exempt_{L}"] = int(nx.sum())
    r["bh32_GB"] = float(g["bh32_bytes"].sum() / 1e9)
    recs.append(r)
s = pd.DataFrame(recs).sort_values(["method", "target_eps", "bh_dist"])
out.parent.mkdir(parents=True, exist_ok=True)
s.to_csv(out, index=False)
pd.set_option("display.width", 250)
print(s[["method", "bh_dist", "target_eps", "n_units", "first_mean_ms_T3", "first_p95_ms_T3_wavg",
         "first_p99_ms_T3_wavg", "first_max_ms_T3", "late_T3", "latec_T3", "late_T2", "bh32_GB"]].to_string(index=False))
