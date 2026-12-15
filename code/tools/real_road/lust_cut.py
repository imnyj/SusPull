"""real_road/lust_cut.py: LuST 전체 실행의 차량 경로(vehroute + edge 통과 시각)를 모의 실험 영역으로 자른다.

규칙
  - 영역 edge: 승용차 일반 edge 가운데 시작, 끝 교차로가 모두 영역 사각형(rsu_layout.json의 sim_area) 안인 것.
  - 차량마다 마지막 경로(재경로 탐색 뒤 실제 경로)에서 영역 edge가 이어지는 구간을 모두 뽑는다. 영역을 나갔다
    다시 들어오면 구간마다 따로 한 대로 넣는다(물리적으로 같은 차량이지만 모형에서는 새 차량, id가 다르다).
  - 진입 시각: 구간이 경로 첫 edge에서 시작하면 실제 출발 시각(depart), 아니면 앞 edge의 통과(exit) 시각.
    통과 시각이 없으면(전체 실행이 끝날 때까지 들어오지 않음) 버린다.
  - 버스(type bus)는 넣지 않는다(전체 실행의 혼잡에는 들어 있다).
  - 진입 시각이 [t0, t0 + span) 안인 구간만 남기고, 출발 시각은 t0을 빼 부분 모의 실험의 시각으로 바꾼다.
  - keep < 1이면 seed로 구간을 고르게 뽑는다(수요 수준 낮추기, 여기서는 쓰지 않으면 1).
출력: OUT/routes.rou.xml(정수 id, 출발 시각 순), OUT/cut_map.csv(정수 id -> 원래 id, 구간, 시각), OUT/demand.json.
"""
import argparse
import csv
import gzip
import json
import os
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.path.join(os.environ["SUMO_HOME"], "tools"))


def area_edges(net, area):
    """영역 사각형 안의 승용차 일반 edge id 집합."""
    from net_survey import passenger_edges
    x0, y0, x1, y1 = area
    out = set()
    for e in passenger_edges(net):
        ok = True
        for n in (e.getFromNode(), e.getToNode()):
            x, y = n.getCoord()[:2]
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                ok = False
        if ok:
            out.add(e.getID())
    return out


def segments(edges, inside):
    """경로 edge 목록에서 inside인 edge가 이어지는 [a, b) 구간들."""
    out, a = [], None
    for i, e in enumerate(edges):
        if e in inside:
            if a is None:
                a = i
        elif a is not None:
            out.append((a, i))
            a = None
    if a is not None:
        out.append((a, len(edges)))
    return out


def iter_vehroute(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rb") as f:
        for _, el in ET.iterparse(f, events=("end",)):
            if el.tag != "vehicle":
                continue
            routes = el.findall(".//route")
            if routes:
                r = routes[-1]
                ex = r.get("exitTimes")
                yield (el.get("id"), el.get("type"), float(el.get("depart")), r.get("edges").split(),
                       [float(t) for t in ex.split()] if ex else [])
            el.clear()


def cut(vehroute, inside, t0, span, keep=1.0, seed=0):
    rng = random.Random(seed)
    out = []
    stats = {"vehicles": 0, "bus_skipped": 0, "segments_all": 0, "no_entry_time": 0, "outside_window": 0,
             "dropped_keep": 0, "multi_segment_vehicles": 0}
    for vid, typ, dep, edges, ex in iter_vehroute(vehroute):
        stats["vehicles"] += 1
        if typ == "bus":
            stats["bus_skipped"] += 1
            continue
        segs = segments(edges, inside)
        stats["segments_all"] += len(segs)
        stats["multi_segment_vehicles"] += len(segs) > 1
        for k, (a, b) in enumerate(segs):
            if a == 0:
                t_in = dep
            elif a - 1 < len(ex) and ex[a - 1] >= 0:
                t_in = ex[a - 1]
            else:
                stats["no_entry_time"] += 1
                continue
            if not (t0 <= t_in < t0 + span):
                stats["outside_window"] += 1
                continue
            if keep < 1.0 and rng.random() >= keep:
                stats["dropped_keep"] += 1
                continue
            out.append((t_in - t0, vid, k, typ, dep, edges[a:b]))
    out.sort(key=lambda r: (r[0], r[1], r[2]))
    return out, stats


def write(rows, out_dir, info):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = ET.Element("routes")
    with open(out / "cut_map.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["vid", "orig_id", "segment", "orig_type", "orig_depart", "depart", "n_edges"])
        for i, (t, vid, k, typ, dep, edges) in enumerate(rows):
            v = ET.SubElement(root, "vehicle", id=str(i), depart=f"{t:.2f}")
            ET.SubElement(v, "route", edges=" ".join(edges))
            w.writerow([i, vid, k, typ, dep, f"{t:.2f}", len(edges)])
    ET.ElementTree(root).write(out / "routes.rou.xml", encoding="utf-8", xml_declaration=True)
    info = {**info, "routes_file": str((out / "routes.rou.xml").resolve())}
    (out / "demand.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


def main():
    import real_net
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehroute", required=True)
    ap.add_argument("--layout", required=True, help="rsu_layout.json(sim_area)")
    ap.add_argument("--net", required=True)
    ap.add_argument("--t0", type=float, required=True, help="부분 모의 실험 시각 0에 해당하는 LuST 시각(s)")
    ap.add_argument("--span", type=float, required=True)
    ap.add_argument("--keep", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lay = json.loads(Path(a.layout).read_text(encoding="utf-8"))
    net = real_net.load(a.net)
    inside = area_edges(net, lay["sim_area"])
    rows, st = cut(a.vehroute, inside, a.t0, a.span, a.keep, a.seed)
    info = {"source": "LuST full run (lust_full.py) cut to sim_area by lust_cut.py", "vehroute": a.vehroute,
            "sim_area": lay["sim_area"], "area_edges": len(inside), "t0_lust_s": a.t0, "span_s": a.span,
            "keep": a.keep, "seed": a.seed, "routes": len(rows), **st}
    write(rows, a.out, info)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
