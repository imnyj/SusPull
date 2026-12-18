"""critic 2차 반영 재실행 대조(paper_design/20 4.9절). chain_r4b.ps1이 마지막에 부른다. 기존 결과는 읽기만 한다.

(1) R2 재확인: data/r4_r2check의 10단위를 data/runs_r4의 같은 단위와 대조한다. 시간 열(wall_s 등 실행 환경 열)을
    뺀 모든 열과 first_late.npz 배열이 같은지 본다 -> data/summary/r4_r2_recheck.csv
(2) Oracle, OraclePull 수정 전후: data/runs_r4_bh(수정 전)와 data/runs_r4_bh2(수정 뒤)를 방안 x 지연마다 합산한다.
    늦음(n_late, latec), 제외 수, 백홀 GB, 단위별로 달라진 단위 수 -> data/summary/r4_bh2_oracle.csv
    fixed 지연은 수정이 경로를 바꾸지 않으므로 모든 열이 같아야 한다(n_units_diff = 0).
  .venv/Scripts/python.exe etc/scripts/r4b_compare.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data"
SKIP = ("wall", "cpu", "host", "pid", "time_s", "rss", "peak_MB")     # 실행 환경 열(시간, 메모리)


def same_rows(a, b):
    cols = [c for c in a.columns if c in b.columns and not any(s in c for s in SKIP)]
    diff = []
    for c in cols:
        x, y = a[c].iloc[0], b[c].iloc[0]
        if pd.isna(x) and pd.isna(y):
            continue
        if isinstance(x, (float, np.floating, int, np.integer)) and isinstance(y, (float, np.floating, int, np.integer)):
            if not np.isclose(float(x), float(y), rtol=1e-12, atol=0.0):
                diff.append(c)
        elif str(x) != str(y):
            diff.append(c)
    return cols, diff


def npz_same(p, q):
    if not p.exists() and not q.exists():
        return True
    if not (p.exists() and q.exists()):
        return False
    a, b = np.load(p), np.load(q)
    return all(k in b and np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f") for k in a.files)


def r2check():
    recs = []
    for d in sorted((D / "r4_r2check").glob("*__PullKeepE__0.0005__s*")):
        if not (d / "DONE").exists():
            continue
        o = D / "runs_r4" / d.name
        a, b = pd.read_csv(d / "row.csv"), pd.read_csv(o / "row.csv")
        cols, diff = same_rows(a, b)
        recs.append({"unit": d.name, "n_cols_compared": len(cols), "n_cols_diff": len(diff),
                     "diff_cols": ";".join(diff), "first_late_npz_equal": npz_same(d / "first_late.npz",
                                                                                   o / "first_late.npz"),
                     "bh32_bytes_old": b["bh32_bytes"].iloc[0], "bh32_bytes_new": a["bh32_bytes"].iloc[0]})
    out = pd.DataFrame(recs)
    out.to_csv(D / "summary" / "r4_r2_recheck.csv", index=False)
    print(out[["unit", "n_cols_compared", "n_cols_diff", "first_late_npz_equal"]].to_string())


def add_delay(out):
    """12-18 코디네이터 요청(원고 tab:bhdelay): 수정 뒤 재실행(runs_r4_bh2)의 첫 수신 지연 열을 r4_bh_delay.csv,
    r4_bh_late_tail.csv와 같은 계산으로 붙인다. 입력은 r4_bh_summary.py data/runs_r4_bh2 data/summary/r4_bh2_delay.csv와
    r4_bh_late_tail.py data/runs_r4_bh2 r4_bh2가 만든 파일이다(없으면 만든다). 열 이름: new_<원래 열>, late_<계층>_<원래 열>."""
    import subprocess
    import sys
    S = D / "summary"
    py, sc = sys.executable, ROOT / "etc" / "scripts"
    subprocess.run([py, str(sc / "r4_bh_summary.py"), str(D / "runs_r4_bh2"), str(S / "r4_bh2_delay.csv")], check=True,
                   stdout=subprocess.DEVNULL)
    subprocess.run([py, str(sc / "r4_bh_late_tail.py"), str(D / "runs_r4_bh2"), "r4_bh2"], check=True,
                   stdout=subprocess.DEVNULL)
    dl = pd.read_csv(S / "r4_bh2_delay.csv")
    cols = [c for c in dl.columns if c.startswith(("first_", "late_", "latec_"))]
    dl = dl[["method", "bh_dist"] + cols].rename(columns={c: f"new_{c}" for c in cols})
    out = out.merge(dl, on=["method", "bh_dist"], how="left")
    lt = pd.read_csv(S / "r4_bh2_late_tail.csv")
    for L in ("T3", "T2"):
        x = lt[lt.layer == L].drop(columns=["layer"])
        x = x.rename(columns={c: f"late_{L}_{c}" for c in x.columns if c not in ("method", "bh_dist")})
        out = out.merge(x, on=["method", "bh_dist"], how="left")
    return out


def oracle():
    recs = []
    for d in sorted((D / "runs_r4_bh2").glob("*__*")):
        if not (d / "DONE").exists():
            continue
        o = D / "runs_r4_bh" / d.name
        a, b = pd.read_csv(d / "row.csv"), pd.read_csv(o / "row.csv")
        _, diff = same_rows(a, b)
        r = {"unit": d.name, "method": a["method"].iloc[0], "bh_dist": a.get("bh_dist", pd.Series(["fixed"])).fillna(
            "fixed").iloc[0], "n_cols_diff": len(diff)}
        for tag, x in (("new", a), ("old", b)):
            for L in ("T3", "T2"):
                for k in ("n_first", "n_late", "n_exempt"):
                    r[f"{k}_{L}_{tag}"] = float(x[f"{k}_{L}"].iloc[0])
            r[f"bh32_bytes_{tag}"] = float(x["bh32_bytes"].iloc[0])
            r[f"pullreq_{tag}"] = float(sum(x[c].iloc[0] for c in x.columns if c.startswith("sig_PullReq_")))
        recs.append(r)
    u = pd.DataFrame(recs)
    agg = []
    for (m, dist), g in u.groupby(["method", "bh_dist"]):
        r = {"method": m, "bh_dist": dist, "n_units": len(g), "n_units_diff": int((g["n_cols_diff"] > 0).sum())}
        for tag in ("old", "new"):
            for L in ("T3", "T2"):
                n, nl, nx = g[f"n_first_{L}_{tag}"], g[f"n_late_{L}_{tag}"], g[f"n_exempt_{L}_{tag}"]
                r[f"n_late_{L}_{tag}"] = int(nl.sum())
                r[f"n_exempt_{L}_{tag}"] = int(nx.sum())
                r[f"latec_{L}_{tag}"] = float(nl.sum() / (n - nx).sum())
            r[f"bh32_GB_{tag}"] = float(g[f"bh32_bytes_{tag}"].sum() / 1e9)
            r[f"pullreq_{tag}"] = int(g[f"pullreq_{tag}"].sum())
        r["bh32_change_pct"] = 100 * (r["bh32_GB_new"] / r["bh32_GB_old"] - 1)
        r["n_first_T3"] = int(g["n_first_T3_new"].sum())
        agg.append(r)
    out = add_delay(pd.DataFrame(agg))
    out.to_csv(D / "summary" / "r4_bh2_oracle.csv", index=False)
    u.to_csv(D / "summary" / "r4_bh2_oracle_units.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    r2check()
    oracle()
