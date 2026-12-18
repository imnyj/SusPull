"""Round 4 4.10(3): Oracle-pull 대비 추가 백홀의 환경 블록 부트스트랩 95% 구간(critic_vc_round4_check R12). 새 실행 없음.

원고 4절과 같은 방법(etc/scripts/summarize_v5.boot_ratio): 같은 (환경, seed) 짝 490개, 환경마다 seed 5개를 합하고
98환경을 복원 추출 4000회, sum(a)/sum(b) - 1의 백분위 구간. b = OraclePull(data/runs_r4), a = SusPull(PullKeepE)의
각 수준(runs_v5 0.005, 0.01, 0.05 / runs_r4 0.0005, 0.0025, 0.025)과 그 밖의 기본 변형 방안(runs_v5, eps 없음 또는 0.01).
출력: data/summary/r4_boot_vs_oraclepull.csv
  .venv/Scripts/python.exe etc/scripts/r4_boot_oraclepull.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_v5 import boot_ratio  # noqa: E402

D = ROOT / "data"
LEVEL = ("PullKeepE", "PullKeepEMean")


def load(folder):
    """기본 변형 단위(키 꼬리표 없음)의 (방안, eps) -> {(환경, seed): bh32_bytes}."""
    out = {}
    for d in folder.iterdir():
        p = d.name.split("__")
        if len(p) != 4 or not (d / "DONE").exists():
            continue
        with open(d / "row.csv", newline="", encoding="utf-8") as fh:
            r = next(csv.DictReader(fh))
        out.setdefault((p[1], p[2]), {})[p[0], p[3]] = float(r["bh32_bytes"])
    return out


def main():
    v5, r4 = load(D / "runs_v5"), load(D / "runs_r4")
    ref = r4[("OraclePull", "none")]
    groups = dict(v5)
    groups.update({k: v for k, v in r4.items() if k[0] != "OraclePull"})
    recs = []
    for (m, eps), d in sorted(groups.items()):
        if m not in LEVEL and eps not in ("none", "0.01"):
            continue
        keys = sorted(set(d) & set(ref))
        if len(keys) != 490:
            print(f"SKIP {m} {eps}: 짝 {len(keys)}개(490 아님)")
            continue
        a = np.array([d[k] for k in keys])
        b = np.array([ref[k] for k in keys])
        est, lo, hi = boot_ratio(a, b, [k[0] for k in keys])
        recs.append({"method": m, "eps_col": eps,
                     "target_eps": (2 * float(eps)) if m in LEVEL else (float(eps) if eps != "none" else float("nan")),
                     "n_pairs": len(keys), "n_envs": len({k[0] for k in keys}),
                     "bh32_GB": a.sum() / 1e9, "bh32_GB_oraclepull": b.sum() / 1e9,
                     "extra_vs_oraclepull_pct": 100 * est, "ci_lo_pct": 100 * lo, "ci_hi_pct": 100 * hi,
                     "method_note": "n_boot 4000, env block, seed 20261208"})
    dst = D / "summary" / "r4_boot_vs_oraclepull.csv"
    with open(dst, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    for r in recs:
        print(f"{r['method']:16s} {r['eps_col']:7s} {r['extra_vs_oraclepull_pct']:+8.3f}% "
              f"[{r['ci_lo_pct']:+.3f}, {r['ci_hi_pct']:+.3f}]")


if __name__ == "__main__":
    main()
