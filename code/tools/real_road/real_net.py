"""real_road/real_net.py: 실제 도로망(net.xml)의 그래프 표와 RSU 배치.

그래프 표(meta.json의 "graph")는 구역 사건 추출이 net.xml 없이 동작하도록 필요한 것만 담는다.
  edges        모든 edge id(내부 edge 포함, 궤적의 edge 번호가 가리키는 표). meta["edges"]와 같다
  nodes        승용차 도로가 닿는 교차로 id
  edge_from/to 일반 edge의 시작, 끝 교차로 번호(nodes 첨자). 내부 edge는 -1
  edge_node    내부 edge가 속한 교차로 번호. 일반 edge는 -1
  edge_len     일반 edge 길이 m(차로 길이와 같다). 내부 edge는 0
  edge_pass    승용차가 다닐 수 있는 일반 edge이면 1
  edge_shape   일반 승용차 edge의 가장 오른쪽 승용차 차로 형상 [[x, y], ...]
  node_xy      교차로 좌표
  rsu_node     RSU를 둔 교차로 번호, rsu_xy는 그 좌표
좌표(edge_shape, node_xy, rsu_xy)와 궤적의 x, y는 모두 망 좌표 + XY_OFFSET이다(rsu_info의 x, y만 망 좌표).

RSU 배치 규칙(select_rsus): 승용차 도로의 가장 큰 강연결 성분에 있는 교차로 가운데 신호 교차로이거나
이웃 교차로가 3개 이상인 것을 후보로 한다. 후보 가운데 서로 d_min 이상 떨어지고(구역이 겹치지 않게
d_min >= 2 x 반경) 같은 edge에 함께 닿지 않는(토픽 구간은 RSU 하나에만 속한다) 집합을 전수 탐색으로 찾아
(RSU 수, 신호 교차로 수, 닿는 승용차 차로 수 합)이 사전식으로 가장 큰 것을 고른다. 동률이면 후보 정렬
(신호 먼저, 차로 수 많은 순, id 순)에서 먼저 나온 집합이다.
"""
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.environ["SUMO_HOME"], "tools"))
import sumolib  # noqa: E402

from net_survey import VCLASS, passenger_edges, scc_sizes  # noqa: E402


def load(net_path):
    return sumolib.net.readNet(net_path, withInternal=True)


def core_edges(net):
    """승용차 도로의 가장 큰 강연결 성분 edge 집합."""
    edges = passenger_edges(net)
    eset = set(edges)
    adj = {e: [t for t in e.getOutgoing() if t in eset] for e in edges}
    comp, sizes = scc_sizes(edges, adj)
    big = max(range(len(sizes)), key=sizes.__getitem__)
    return [e for e in edges if comp[e] == big]


def select_rsus(net, d_min):
    core = core_edges(net)
    nb, lanes, inc = defaultdict(set), defaultdict(int), defaultdict(set)
    for e in core:
        a, b = e.getFromNode(), e.getToNode()
        if a.getID() == b.getID():
            continue
        nb[a.getID()].add(b.getID())
        nb[b.getID()].add(a.getID())
        n_l = sum(1 for ln in e.getLanes() if ln.allows(VCLASS))
        for n in (a, b):
            lanes[n.getID()] += n_l
            inc[n.getID()].add(e.getID())
    cand = []
    for nid in nb:
        node = net.getNode(nid)
        tls = node.getType().startswith("traffic_light")
        if tls or len(nb[nid]) >= 3:
            cand.append((0 if tls else 1, -lanes[nid], nid))
    cand.sort()
    names = [c[2] for c in cand]
    xy = {n: net.getNode(n).getCoord()[:2] for n in names}
    is_tls = {c[2]: c[0] == 0 for c in cand}
    far = {a: {b for b in names if b != a and math.dist(xy[a], xy[b]) >= d_min and not (inc[a] & inc[b])}
           for a in names}

    def score(s):
        return (len(s), sum(is_tls[n] for n in s), sum(lanes[n] for n in s))

    best = [()]

    def rec(cur, pool):
        if score(cur) > score(best[0]):
            best[0] = tuple(cur)
        if len(cur) + len(pool) < len(best[0]):
            return
        for i, n in enumerate(pool):
            rec(cur + [n], [m for m in pool[i + 1:] if m in far[n]])

    rec([], names)
    out = [{"node": n, "x": float(xy[n][0]), "y": float(xy[n][1]), "tls": is_tls[n], "lanes": lanes[n],
            "degree": len(nb[n])} for n in best[0]]
    return out, len(cand)


XY_OFFSET = 100.0   # 기록 좌표 = 망 좌표 + XY_OFFSET(부호 없는 양자화에 음수가 들지 않게, 망 남쪽 끝 차로가 y < 0)


def graph_tables(net, rsus):
    """meta.json에 넣을 그래프 표. edges 순서 = net.xml 순서(내부 edge 포함)."""
    pas = {e.getID() for e in passenger_edges(net)}
    edges = net.getEdges(withInternal=True)
    nodes, node_idx = [], {}

    def nidx(node):
        k = node_idx.get(node.getID())
        if k is None:
            k = node_idx[node.getID()] = len(nodes)
            nodes.append(node)
        return k

    ids, e_from, e_to, e_node, e_len, e_pass, shapes = [], [], [], [], [], [], {}
    internal_of = {}
    for node in net.getNodes():
        for lane_id in node.getInternal():
            if lane_id:
                internal_of[lane_id.rsplit("_", 1)[0]] = node
    for k, e in enumerate(edges):
        eid = e.getID()
        ids.append(eid)
        if e.getFunction() == "internal":
            node = internal_of.get(eid)
            e_from.append(-1)
            e_to.append(-1)
            e_node.append(nidx(node) if node is not None else -1)
            e_len.append(0.0)
            e_pass.append(0)
            continue
        ok = eid in pas
        e_from.append(nidx(e.getFromNode()) if ok else -1)
        e_to.append(nidx(e.getToNode()) if ok else -1)
        e_node.append(-1)
        e_len.append(round(e.getLength(), 2) if ok else 0.0)
        e_pass.append(int(ok))
        if ok:
            lane = next(ln for ln in e.getLanes() if ln.allows(VCLASS))
            shapes[str(k)] = [[round(x + XY_OFFSET, 2), round(y + XY_OFFSET, 2)] for x, y in lane.getShape()]
    lane_km = sum(e.getLength() * sum(1 for ln in e.getLanes() if ln.allows(VCLASS))
                  for e in edges if e.getID() in pas) / 1000.0
    return {
        "edges": ids,
        "graph": {
            "nodes": [n.getID() for n in nodes],
            "node_xy": [[round(c + XY_OFFSET, 2) for c in n.getCoord()[:2]] for n in nodes],
            "edge_from": e_from, "edge_to": e_to, "edge_node": e_node, "edge_len": e_len, "edge_pass": e_pass,
            "edge_shape": shapes,
            "rsu_node": [node_idx[r["node"]] for r in rsus],
            "rsu_xy": [[r["x"] + XY_OFFSET, r["y"] + XY_OFFSET] for r in rsus],
            "xy_offset": XY_OFFSET,
            "rsu_info": rsus,
        },
        "lane_km": lane_km,
    }


if __name__ == "__main__":
    import json
    net = load(sys.argv[1])
    for d in (600, 800, 1000):
        r, n_c = select_rsus(net, d)
        print(d, "candidates", n_c, "chosen", len(r), "tls", sum(x["tls"] for x in r))
        if len(sys.argv) > 2 and float(sys.argv[2]) == d:
            print(json.dumps(r, indent=1))
