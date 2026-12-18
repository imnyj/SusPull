"""Round 4 확률 백홀 지연: 늦은 진입의 지연 꼬리와 환경별 목표 초과(paper_design/20 4.6).

data/runs_r4_bh 단위 폴더의 first_late.npz(늦은 진입 기록)를 합쳐 방안 x 지연 분포 x 계층마다 늦은 진입의
첫 수신 지연과 유효 판까지 대기(ms)의 평균, p50, p95, p99, 최댓값을 낸다(합친 분포의 분위수, 미수신은 뺀다).
환경별(seed 5개 합) 조건부 늦음 최댓값과 0.01 초과 환경 수도 낸다(row.csv).
출력: data/summary/r4_bh_late_tail.csv, r4_bh_env_max.csv
  .venv/Scripts/python.exe etc/scripts/r4_bh_late_tail.py [runs 폴더] [출력 접두어]
12-18: 인자로 runs 폴더(기본 data/runs_r4_bh)와 출력 접두어(기본 r4_bh)를 받는다. 오라클 수정 뒤 재실행은
  data/runs_r4_bh2 r4_bh2 -> r4_bh2_late_tail.csv, r4_bh2_env_max.csv
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "data" / "runs_r4_bh"
PREFIX = sys.argv[2] if len(sys.argv) > 2 else "r4_bh"
OUT = ROOT / "data" / "summary"
LNAME = {2: "T3", 1: "T2"}


def dist_of(name):
    p = name.split("__")
    return p[4].split("_")[0][2:] if len(p) > 4 else "fixed"


delays = defaultdict(list)
waits = defaultdict(list)
env = defaultdict(lambda: defaultdict(float))
for d in sorted(RUNS.glob("*__*")):
    if not (d / "DONE").exists():
        continue
    p = d.name.split("__")
    m, dist = p[1], dist_of(d.name)
    with open(d / "row.csv", newline="", encoding="utf-8") as fh:
        r = next(csv.DictReader(fh))
    for L in ("T3", "T2"):
        env[m, dist, p[0]][f"k{L}"] += float(r[f"n_late_{L}"])
        env[m, dist, p[0]][f"n{L}"] += float(r[f"n_first_{L}"]) - float(r[f"n_exempt_{L}"])
    f = d / "first_late.npz"
    if f.exists():
        z = np.load(f)
        rows = z["rows"]
        for li, L in LNAME.items():
            x = rows[rows[:, 0] == li] if len(rows) else rows
            if len(x):
                delays[m, dist, L].append(x[:, 5])
                waits[m, dist, L].append(x[:, 6])

out = []
for key in sorted(set(delays) | {(m, dd, L) for (m, dd, _) in env for L in ("T3", "T2")}):
    m, dist, L = key
    o = {"method": m, "bh_dist": dist, "layer": L}
    for nm, src in (("delay", delays), ("vwait", waits)):
        a = np.concatenate(src[key]) * 1000.0 if src.get(key) else np.zeros(0)
        a = a[np.isfinite(a)]
        o[f"n_late_recv_{nm}"] = len(a)
        for q, v in (("mean", None), ("p50", 50), ("p95", 95), ("p99", 99), ("max", 100)):
            o[f"{nm}_{q}_ms"] = (float(a.mean()) if v is None else float(np.percentile(a, v))) if len(a) else ""
    out.append(o)
envrows = []
agg = defaultdict(lambda: {"max": 0.0, "over": 0, "worst": ""})
for (m, dist, e), d in env.items():
    v = max((d[f"k{L}"] / d[f"n{L}"]) if d[f"n{L}"] > 0 else 0.0 for L in ("T3", "T2"))
    a = agg[m, dist]
    if v > a["max"]:
        a["max"], a["worst"] = v, e
    a["over"] += int(v > 0.01)
for (m, dist), a in sorted(agg.items()):
    envrows.append({"method": m, "bh_dist": dist, "env_latec32_max": a["max"], "worst_env": a["worst"],
                    "n_env_over_0.01": a["over"]})


def write(name, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", name, len(rows))


write(f"{PREFIX}_late_tail.csv", out)
write(f"{PREFIX}_env_max.csv", envrows)
for o in out:
    if o["layer"] == "T3":
        print(o["method"], o["bh_dist"], o["n_late_recv_delay"], *(f"{o[f'delay_{q}_ms']:.2f}" if o[f"delay_{q}_ms"] != ""
              else "-" for q in ("mean", "p50", "p95", "p99", "max")))
for r in envrows:
    print(r)
