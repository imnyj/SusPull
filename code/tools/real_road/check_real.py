"""real_road/check_real.py: 실제 도로망 기록의 형식과 타당성을 확인한다(ReSwipe check_mobility.py의 불변식을 옮김).

  .venv/Scripts/python.exe code/tools/real_road/check_real.py SCN_DIR [--grid GRID_SCN_DIR]
확인: (형식) 격자 기록과 npz 키, dtype, meta 키가 같은가. (불변식) 기록 길이, step마다 차량 중복 없음,
stats.csv 주행 대수와 행 수 일치, teleport 0, 좌표가 망 안, 속도 <= 최고 제한속도, 차량별 step 연속,
1 s 이동 거리 한도, 일반 edge 표본이 그 차량 경로 위, 출발과 도착 시각 사이. 결과는 SCN_DIR/check.json.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np


def load_traj(d):
    parts = []
    for f in sorted(glob.glob(os.path.join(d, "traj_*.npz"))):
        with np.load(f) as z:
            parts.append({k: z[k] for k in z.files})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, len(parts)


def fmt(d):
    with np.load(sorted(glob.glob(os.path.join(d, "traj_*.npz")))[0]) as z:
        t = {k: str(z[k].dtype) for k in z.files}
    with np.load(os.path.join(d, "vehicles.npz")) as z:
        v = {k: str(z[k].dtype) for k in z.files}
    m = json.load(open(os.path.join(d, "meta.json")))
    return t, v, m


def check(d, grid=None):
    errs, info = [], {}
    tr, n_files = load_traj(d)
    t_fmt, v_fmt, meta = fmt(d)
    veh = np.load(os.path.join(d, "vehicles.npz"))
    g = meta["graph"]
    edges = meta["edges"]
    rec = meta["record_s"]

    if grid:
        gt, gv, gm = fmt(grid)
        if gt != t_fmt:
            errs.append(f"traj format differs from grid: {gt} vs {t_fmt}")
        if gv != v_fmt:
            errs.append(f"vehicles format differs from grid: {gv} vs {v_fmt}")
        info["meta_keys_missing_vs_grid"] = sorted(set(gm) - set(meta))
        info["meta_keys_added_vs_grid"] = sorted(set(meta) - set(gm))
        for k in ("warmup_s", "record_s", "step_s", "scale", "traj_t0", "sigma", "model"):
            if gm[k] != meta[k]:
                errs.append(f"meta {k} differs from grid: {gm[k]} vs {meta[k]}")

    step, vid = tr["step"].astype(np.int64), tr["vid"].astype(np.int64)
    if n_files != meta["n_chunks"] or step.min() != 0 or step.max() != rec - 1:
        errs.append("recording incomplete")
    key = step * (vid.max() + 1) + vid
    if len(np.unique(key)) != len(key):
        errs.append("duplicate (step, vid)")
    rows = list(csv.DictReader(open(os.path.join(d, "stats.csv"))))
    run_csv = np.array([int(r["running"]) for r in rows])[meta["warmup_s"]:]
    if not (np.bincount(step, minlength=rec) == run_csv).all():
        errs.append("rows per step differ from stats.csv running")
    info["teleports"] = sum(int(r["teleports"]) for r in rows)
    info["collisions"] = sum(int(r["collisions"]) for r in rows)
    info["max_pending"] = max(int(r["pending"]) for r in rows)
    if info["teleports"]:
        errs.append("teleports present")

    sc = meta["scale"]
    x, y = tr["x"] * sc["x"], tr["y"] * sc["y"]
    spd = tr["speed"] * sc["speed"]
    pts = np.concatenate([np.asarray(p) for p in g["edge_shape"].values()])
    lo, hi = pts.min(0) - 20, pts.max(0) + 20
    if (x < lo[0]).any() or (x > hi[0]).any() or (y < lo[1]).any() or (y > hi[1]).any():
        errs.append("position outside network")
    info["speed_max_mps"] = float(spd.max())
    if spd.max() > 50 / 3.6 + 0.5:
        errs.append(f"speed above 50 km/h limit: {spd.max():.2f}")

    # 차량별 연속성
    o = np.lexsort((step, vid))
    v2, s2, x2, y2 = vid[o], step[o], x[o], y[o]
    same = v2[1:] == v2[:-1]
    if (np.diff(s2)[same] != 1).any():
        errs.append("gap in a vehicle's steps")
    disp = np.hypot(np.diff(x2), np.diff(y2))[same]
    info["step_disp_max_m"] = float(disp.max())
    if disp.max() > 50 / 3.6 + 0.5 + 3.2 + 1.0:
        errs.append(f"step displacement too large: {disp.max():.2f}")

    # vehicles.npz와 일치
    vv = veh["vid"].astype(np.int64)
    off = veh["route_offsets"].astype(np.int64)
    idx = np.searchsorted(vv, vid)
    if idx.max() >= len(vv) or not (vv[idx] == vid).all():
        errs.append("recorded vid missing from vehicles.npz")
    else:
        t = meta["traj_t0"] + step
        if (t < veh["depart"][idx]).any():
            errs.append("row before depart")
        arr = veh["arrive"][idx]
        if ((arr >= 0) & (t >= arr)).any():
            errs.append("row at or after arrive")
        route_sets = {int(v): set(veh["route_edges"][off[k]:off[k + 1]].tolist()) for k, v in enumerate(vv)}
        e_pass = np.asarray(g["edge_pass"], bool)
        normal = e_pass[tr["edge"]]
        pairs = np.unique(np.stack([vid[normal], tr["edge"][normal].astype(np.int64)], 1), axis=0)
        bad = sum(1 for v, e in pairs if e not in route_sets[int(v)])
        if bad:
            errs.append(f"{bad} (vehicle, road) pairs off route")
        internal = np.array([e.startswith(":") for e in edges])[tr["edge"]]
        info["rows_on_nonpassenger_noninternal"] = int((~normal & ~internal).sum())
        dur = (veh["arrive"] - veh["depart"])[veh["arrive"] >= 0]
        info["trip_s_median"] = float(np.median(dur))
        info["route_edges_median"] = float(np.median(np.diff(off)))

    info.update({
        "rows": int(len(vid)), "vehicles_recorded": int(len(np.unique(vid))), "vehicles_all": int(len(vv)),
        "running_mean": float(run_csv.mean()), "running_min": int(run_csv.min()), "running_max": int(run_csv.max()),
        "rec_mean_speed_mps": meta["rec_mean_speed"], "rec_halting_frac": meta["rec_halting_frac"],
        "density_veh_per_km_lane": meta["density_veh_per_km_lane"], "saturated": meta["saturated"],
        "n_rsu": len(g["rsu_xy"]), "n_edges_table": len(edges), "wall_s": meta["wall_s"],
    })
    out = {"ok": not errs, "errors": errs, **info}
    with open(os.path.join(d, "check.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--grid", default=None, help="형식을 견줄 격자 시나리오 폴더(읽기만)")
    a = ap.parse_args()
    bad = 0
    for d in a.dirs:
        r = check(d, a.grid)
        bad += not r["ok"]
        print(d, json.dumps(r))
    sys.exit(1 if bad else 0)
