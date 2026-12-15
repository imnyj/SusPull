"""real_road/net_survey.py: 실제 도로망 후보(net.xml)의 크기, 교차로, 신호, 승용차 도로 연결성을 조사한다.

  .venv/Scripts/python.exe code/tools/real_road/net_survey.py <net.xml> [<net.xml> ...] [--json out.json]
SUMO 설치본은 읽기만 한다. sumolib은 SUMO_HOME/tools에서 읽는다.
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.environ["SUMO_HOME"], "tools"))
import sumolib  # noqa: E402

VCLASS = "passenger"


def scc_sizes(nodes, adj):
    """Tarjan(반복형) 강연결 성분. {node: 성분 번호}와 성분 크기 목록."""
    index, low, comp, stack, on = {}, {}, {}, [], set()
    counter = [0]
    sizes = []
    for root in nodes:
        if root in index:
            continue
        work = [(root, iter(adj[root]))]
        index[root] = low[root] = counter[0]
        counter[0] += 1
        stack.append(root)
        on.add(root)
        while work:
            v, it = work[-1]
            advanced = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter[0]
                    counter[0] += 1
                    stack.append(w)
                    on.add(w)
                    work.append((w, iter(adj[w])))
                    advanced = True
                    break
                if w in on:
                    low[v] = min(low[v], index[w])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[v])
            if low[v] == index[v]:
                n = 0
                while True:
                    w = stack.pop()
                    on.discard(w)
                    comp[w] = len(sizes)
                    n += 1
                    if w == v:
                        break
                sizes.append(n)
    return comp, sizes


def passenger_edges(net):
    return [e for e in net.getEdges() if e.getFunction() in ("", "normal", None) and e.allows(VCLASS)]


def survey(path):
    net = sumolib.net.readNet(path, withInternal=False)
    (x0, y0), (x1, y1) = net.getBBoxXY()
    edges = passenger_edges(net)
    eset = set(edges)
    # edge 그래프(연결 = 승용차가 갈 수 있는 connection)
    adj = {e: [t for t in e.getOutgoing() if t in eset] for e in edges}
    comp, sizes = scc_sizes(edges, adj)
    big = max(range(len(sizes)), key=sizes.__getitem__) if sizes else -1
    core = [e for e in edges if comp[e] == big]
    # 교차로 차수: 승용차 도로로 이어진 이웃 교차로 수(양방향 도로는 이웃 1개로 센다)
    nb = defaultdict(set)
    for e in edges:
        a, b = e.getFromNode().getID(), e.getToNode().getID()
        if a != b:
            nb[a].add(b)
            nb[b].add(a)
    deg = Counter(len(v) for v in nb.values())
    types = Counter(n.getType() for n in net.getNodes() if n.getID() in nb)
    tls_nodes = [n.getID() for n in net.getNodes() if n.getID() in nb and n.getType().startswith("traffic_light")]
    lane_km = sum(e.getLength() * sum(1 for ln in e.getLanes() if ln.allows(VCLASS)) for e in edges) / 1000.0
    spd = Counter(round(e.getSpeed() * 3.6) for e in edges)
    spd_km = defaultdict(float)
    for e in edges:
        spd_km[round(e.getSpeed() * 3.6)] += e.getLength() / 1000.0
    return {
        "path": path, "bbox_m": [round(x1 - x0, 1), round(y1 - y0, 1)], "xy_min": [x0, y0], "xy_max": [x1, y1],
        "edges_all": len(net.getEdges()), "edges_passenger": len(edges),
        "edge_km_passenger": round(sum(e.getLength() for e in edges) / 1000.0, 2), "lane_km_passenger": round(lane_km, 2),
        "max_edge_len_m": round(max(e.getLength() for e in edges), 1),
        "junctions_passenger": len(nb), "junction_types": dict(types),
        "deg_hist": dict(sorted(deg.items())), "junctions_deg3plus": sum(v for k, v in deg.items() if k >= 3),
        "tls_junctions": len(tls_nodes), "tls_programs": len(net.getTrafficLights()),
        "scc_count": len(sizes), "scc_largest_edges": sizes[big] if sizes else 0,
        "scc_largest_km": round(sum(e.getLength() for e in core) / 1000.0, 2),
        "speed_kmh_edge_km": {k: round(v, 2) for k, v in sorted(spd_km.items())},
        "speed_kmh_edges": dict(sorted(spd.items())),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("nets", nargs="+")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    out = [survey(p) for p in a.nets]
    txt = json.dumps(out, indent=1)
    print(txt)
    if a.json:
        os.makedirs(os.path.dirname(a.json), exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as f:
            f.write(txt)


if __name__ == "__main__":
    main()
