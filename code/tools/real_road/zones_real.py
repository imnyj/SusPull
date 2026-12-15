"""real_road/zones_real.py: 실제 도로망용 RSU 배치(mobility/zones.py RsuLayout과 같은 인터페이스).

격자 RsuLayout과 다른 점
  - 교차로는 이름 'J{i}_{j}'가 아니라 meta["graph"]의 번호로 다룬다. edge의 양 끝과 내부 edge가 속한 교차로는
    이름을 풀지 않고 표(edge_from, edge_to, edge_node)에서 읽는다.
  - 경로 거리는 좌표 차가 아니라 edge 길이(차로 길이)와 교차로 안 간격(앞 edge 형상의 끝에서 다음 edge 형상의
    시작까지 직선 거리)의 누적이다. 궤적의 lanepos와 같은 기준이다.
  - 구역 진입, 이탈 위치는 '교차로 +-R'이 아니라 경로 형상이 RSU 중심 반경 R인 원과 만나는 지점이다
    (굽은 도로에서는 경로 거리 R과 직선 거리 R이 다르다). 교차로 통과 지점에서 앞뒤로 원 밖에 처음 닿는 곳을 쓴다.
같은 점: 구역 = RSU 중심 반경 R인 원, 계획 = 경로가 지나는 RSU 교차로의 순서, 구역 안 경로 구간 = 그 교차로로
들어오는 경로 edge와 나가는 경로 edge, 토픽 구간 = RSU 교차로에 닿는 한 방향 edge.

경로가 RSU 교차로를 지나지 않고 원만 스치는 방문은 계획이 없어 추출에서 vis_k = -1(수요 없음)이 된다.
"""
import numpy as np

STEP_M = 2.0      # 경로 형상을 다시 뽑는 간격(구역 경계 위치의 해상도)


class GraphRsuLayout:
    def __init__(self, meta, radius):
        g = meta["graph"]
        self.radius = float(radius)
        self.rsu_xy = np.asarray(g["rsu_xy"], dtype=np.float64)
        self.names = meta["edges"]
        self.idx = {e: k for k, e in enumerate(self.names)}
        self.e_from, self.e_to, self.e_node = g["edge_from"], g["edge_to"], g["edge_node"]
        self.e_len = g["edge_len"]
        self.e_pass = g["edge_pass"]
        self.node_rsu = {int(n): r for r, n in enumerate(g["rsu_node"])}
        self.shape = {}
        for k, pts in g["edge_shape"].items():
            p = np.asarray(pts, dtype=np.float64)
            d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
            # 형상 길이를 edge 길이에 맞춘다(lanepos 기준과 일치)
            s = d * (self.e_len[int(k)] / d[-1]) if d[-1] > 0 else d
            self.shape[int(k)] = (s, p)
        d2 = np.hypot(self.rsu_xy[:, None, 0] - self.rsu_xy[None, :, 0], self.rsu_xy[:, None, 1] - self.rsu_xy[None, :, 1])
        if len(self.rsu_xy) > 1 and (d2 + np.eye(len(d2)) * 1e9).min() < 2 * self.radius:
            raise ValueError("RSU 구역이 겹친다(zone_of는 한 점에 구역 하나만 준다)")

    @classmethod
    def from_meta(cls, meta, radius):
        return cls(meta, radius)

    @property
    def n_rsu(self):
        return len(self.rsu_xy)

    def zone_of(self, x, y):
        """좌표 배열 -> RSU 번호(반경 밖이면 -1). 격자 RsuLayout.zone_of와 같다."""
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        z = np.full(x.shape, -1, dtype=np.int8)
        r2 = np.float32(self.radius ** 2)
        for r, (cx, cy) in enumerate(self.rsu_xy):
            z[(x - np.float32(cx)) ** 2 + (y - np.float32(cy)) ** 2 <= r2] = r
        return z

    def edge_role(self, edge_name, rsu):
        """0 = RSU 교차로로 들어오는 구간, 1 = 나가는 구간."""
        return 0 if self.node_rsu.get(self.e_to[self.idx[edge_name]]) == rsu else 1

    def route_geometry(self, edge_names):
        """경로 edge 이름 목록 -> (edge별 시작 누적거리 dict, 교차로 누적거리 dict, 총 길이)."""
        edge_start, node_s = {}, {}
        s = 0.0
        prev_end = None
        for k, e in enumerate(edge_names):
            i = self.idx[e]
            _, p = self.shape[i]
            if k == 0:
                node_s.setdefault(self.e_from[i], 0.0)
            else:
                gap = float(np.hypot(*(p[0] - prev_end)))
                node_s.setdefault(self.e_from[i], s + gap / 2.0)
                s += gap
            edge_start[e] = s
            s += self.e_len[i]
            prev_end = p[-1]
        node_s.setdefault(self.e_to[self.idx[edge_names[-1]]], s)
        return edge_start, node_s, s

    def _polyline(self, edge_names, edge_start, total):
        """경로 형상을 STEP_M 간격으로 다시 뽑은 (s, x, y)."""
        S, X, Y = [], [], []
        for e in edge_names:
            s, p = self.shape[self.idx[e]]
            S.append(edge_start[e] + s)
            X.append(p[:, 0])
            Y.append(p[:, 1])
        S, X, Y = np.concatenate(S), np.concatenate(X), np.concatenate(Y)
        sg = np.arange(0.0, total + STEP_M, STEP_M)
        sg[-1] = total
        return sg, np.interp(sg, S, X), np.interp(sg, S, Y)

    def route_rsus(self, edge_names):
        """경로상 RSU 순서: [(rsu, s_entry, s_exit, 구역 안 경로 구간 이름 목록)]."""
        edge_start, node_s, total = self.route_geometry(edge_names)
        hits = sorted(((s, n) for n, s in node_s.items() if n in self.node_rsu))
        if not hits:
            return []
        sg, xg, yg = self._polyline(edge_names, edge_start, total)
        out = []
        for s_n, node in hits:
            r = self.node_rsu[node]
            d = np.hypot(xg - self.rsu_xy[r, 0], yg - self.rsu_xy[r, 1]) - self.radius
            i = int(np.clip(np.searchsorted(sg, s_n), 0, len(sg) - 1))
            a = i
            while a > 0 and d[a] <= 0:
                a -= 1
            b = i
            while b < len(sg) - 1 and d[b] <= 0:
                b += 1
            if d[a] <= 0:                 # 경로 시작부터 구역 안
                s_in = 0.0
            elif a == i:                  # 교차로 지점이 원 밖(RSU를 교차로 좌표에 두므로 생기지 않는다)
                s_in = float(sg[a])
            else:
                s_in = float(sg[a] + (sg[a + 1] - sg[a]) * d[a] / (d[a] - d[a + 1]))
            if d[b] <= 0:                 # 경로 끝까지 구역 안
                s_out = total
            elif b == i:
                s_out = float(sg[b])
            else:
                s_out = float(sg[b - 1] + (sg[b] - sg[b - 1]) * d[b - 1] / (d[b - 1] - d[b]))
            edges = [e for e in edge_names
                     if self.e_to[self.idx[e]] == node or self.e_from[self.idx[e]] == node]
            out.append((r, s_in, s_out, edges))
        return out

    def topic_edges(self, meta_edges):
        """RSU별 토픽 구간: 그 RSU 교차로에 닿는 승용차 한 방향 edge의 meta 번호 목록."""
        out = [[] for _ in range(self.n_rsu)]
        for k in range(len(meta_edges)):
            if not self.e_pass[k]:
                continue
            for node in {self.e_from[k], self.e_to[k]}:
                r = self.node_rsu.get(node)
                if r is not None:
                    out[r].append(k)
        return out

    def rsu_internal_edges(self, meta_edges):
        """RSU별 교차로 안 내부 edge의 meta 번호 배열."""
        out = [[] for _ in range(self.n_rsu)]
        for k in range(len(meta_edges)):
            r = self.node_rsu.get(self.e_node[k]) if self.e_node[k] >= 0 else None
            if r is not None:
                out[r].append(k)
        return [np.asarray(x, np.int64) for x in out]

    def s_on_route(self, edge_names, edge_name, lanepos, geom=None):
        """궤적 표본(edge, lanepos) -> 경로상 누적거리. 내부 edge는 그 교차로 위치로 둔다."""
        edge_start, node_s, _ = geom if geom is not None else self.route_geometry(edge_names)
        if edge_name in edge_start:
            return edge_start[edge_name] + lanepos
        node = self.e_node[self.idx[edge_name]]
        return node_s.get(node, np.nan) if node >= 0 else np.nan


def layout_from_meta(meta, radius):
    """meta에 "graph"가 있으면 실제 도로망, 없으면 격자 배치."""
    if "graph" in meta:
        return GraphRsuLayout(meta, radius)
    from mobility.zones import RsuLayout
    return RsuLayout.from_meta(meta, radius)
