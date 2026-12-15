"""real_road/lust_survey.py: LuST 시나리오(외부 자료, 읽기만)의 수요와 망을 조사한다.

  .venv/Scripts/python.exe code/tools/real_road/lust_survey.py demand   # 경로 파일별 대수, 시간대별 출발 수, id 겹침
  .venv/Scripts/python.exe code/tools/real_road/lust_survey.py net      # 신호 교차로 분포, 창별 RSU 후보 수
출력: data/real_road_lust/survey_<kind>.json. LuST 폴더 안의 스크립트는 실행하지 않고 xml만 읽는다.
"""
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "data" / "real_road_lust"
LUST = Path(os.environ.get("LUST_DIR", "LuSTScenario/scenario"))
ROUTE_FILES = ["DUARoutes/local.0.rou.xml", "DUARoutes/local.1.rou.xml", "DUARoutes/local.2.rou.xml",
               "transit.rou.xml", "buslines.rou.xml"]


def iter_vehicles(path):
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag in ("vehicle", "flow", "trip"):
            yield el.tag, el.get("id"), float(el.get("depart", el.get("begin", "nan"))), el.get("type")
            el.clear()


def survey_demand():
    out, ids = {}, {}
    for rel in ROUTE_FILES:
        hist, types, tags = Counter(), Counter(), Counter()
        s = set()
        for tag, vid, dep, typ in iter_vehicles(LUST / rel):
            tags[tag] += 1
            types[typ] += 1
            if dep == dep:
                hist[int(dep // 3600)] += 1
            s.add(vid)
        ids[rel] = s
        out[rel] = {"n": len(s), "tags": dict(tags), "types": dict(types),
                    "per_hour": {h: hist[h] for h in sorted(hist)}}
    rels = list(ids)
    out["id_overlap"] = {f"{a}|{b}": len(ids[a] & ids[b]) for i, a in enumerate(rels) for b in rels[i + 1:]}
    return out


def survey_net():
    sys.path.insert(0, os.path.join(os.environ["SUMO_HOME"], "tools"))
    sys.path.insert(0, str(HERE))
    import real_net
    net = real_net.load(str(LUST / "lust.net.xml"))
    core = real_net.core_edges(net)
    nb = {}
    for e in core:
        a, b = e.getFromNode().getID(), e.getToNode().getID()
        if a != b:
            nb.setdefault(a, set()).add(b)
            nb.setdefault(b, set()).add(a)
    tls = [n for n in nb if net.getNode(n).getType().startswith("traffic_light") and len(nb[n]) >= 3]
    xy = {n: net.getNode(n).getCoord()[:2] for n in tls}
    # 창(정사각형, 변 W)을 500 m 간격으로 옮기며 신호 교차로 수를 센다
    res = []
    xs = [p[0] for p in xy.values()]
    ys = [p[1] for p in xy.values()]
    for W in (2000, 2500, 3000, 3500):
        best = []
        for x0 in range(int(min(xs)) // 250 * 250, int(max(xs)), 250):
            for y0 in range(int(min(ys)) // 250 * 250, int(max(ys)), 250):
                k = sum(1 for (x, y) in xy.values() if x0 <= x < x0 + W and y0 <= y < y0 + W)
                best.append((k, x0, y0))
        best.sort(reverse=True)
        res.append({"W": W, "top": best[:8]})
    speeds = Counter()
    for e in core:
        speeds[round(e.getSpeed() * 3.6)] += e.getLength() / 1000
    return {"core_edges": len(core), "core_nodes": len(nb), "tls_deg3": len(tls),
            "all_edges_incl_internal": len(net.getEdges(withInternal=True)),
            "bbox": net.getBoundary(), "speed_km": {k: round(v, 1) for k, v in sorted(speeds.items())},
            "windows": res, "tls_xy": {n: [round(c, 1) for c in xy[n]] for n in tls}}


if __name__ == "__main__":
    kind = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    r = survey_demand() if kind == "demand" else survey_net()
    (OUT / f"survey_{kind}.json").write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in r.items() if k != "tls_xy"}, indent=1, default=str)[:6000])
