"""real_road/lust_net.py: LuST 망에서 도시부 영역(창)과 RSU 교차로를 고른다.

규칙(15번 문서 4.1절의 adl 규칙을 LuST에 맞게 바꿈)
  1. 후보: 승용차 도로의 최대 강연결 성분에 있는 신호 교차로 가운데 이웃 교차로가 3개 이상인 것(신호 교차로만).
  2. 후보는 RSU 창 [x0, x0 + W) x [y0, y0 + W) 안에 있어야 한다.
  3. 조건: 서로 d_min(= 2 x 반경 = 600 m) 이상 떨어지고 같은 edge에 함께 닿지 않는다(real_net.select_rsus와 같다).
  4. 선택: 조건을 지키는 집합 가운데 (RSU 수, 닿는 승용차 차로 수 합)이 사전식으로 큰 것을 찾는다. 후보가 많아
     전수 탐색 대신 탐욕 + 무작위 재시작(고정 seed) + 1-교환 개선을 쓴다(최적이라는 보장은 없다).
모의 실험 영역 = RSU 창을 사방으로 margin만큼 넓힌 사각형이다. 경로는 이 영역에서 잘라 쓴다(lust_cut.py).

  .venv/Scripts/python.exe code/tools/real_road/lust_net.py --scan          # 창 위치, 크기별 RSU 수
  .venv/Scripts/python.exe code/tools/real_road/lust_net.py --x0 5500 --y0 5500 --w 2500
"""
import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.path.join(os.environ["SUMO_HOME"], "tools"))
import real_net  # noqa: E402
from net_survey import VCLASS  # noqa: E402

ROOT = HERE.parents[2]
OUT = ROOT / "data" / "real_road_lust"
LUST_NET = Path(os.environ.get("LUST_DIR", "LuSTScenario/scenario")) / "lust.net.xml"
D_MIN = 600.0
MARGIN = 600.0


def candidates(net):
    """신호 교차로(차수 3 이상) 후보: {id: (x, y, 차로 수 합, 차수, 닿는 edge 집합)}."""
    core = real_net.core_edges(net)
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
    out = {}
    for nid in nb:
        node = net.getNode(nid)
        if node.getType().startswith("traffic_light") and len(nb[nid]) >= 3:
            x, y = node.getCoord()[:2]
            out[nid] = (x, y, lanes[nid], len(nb[nid]), inc[nid])
    return out


def select_in_window(cand, x0, y0, w, d_min=D_MIN, restarts=400, seed=20261215):
    names = sorted(n for n, c in cand.items() if x0 <= c[0] < x0 + w and y0 <= c[1] < y0 + w)
    ok = {a: {b for b in names if b != a and math.dist(cand[a][:2], cand[b][:2]) >= d_min
              and not (cand[a][4] & cand[b][4])} for a in names}

    def score(s):
        return (len(s), sum(cand[n][2] for n in s))

    def greedy(order):
        s = []
        for n in order:
            if all(n in ok[m] for m in s):
                s.append(n)
        return s

    def improve(s):
        """1-교환: 하나를 빼고 둘 이상(또는 차로 수가 더 큰 하나)을 넣을 수 있으면 바꾼다."""
        changed = True
        while changed:
            changed = False
            for out_n in list(s):
                rest = [m for m in s if m != out_n]
                free = [n for n in names if n not in s and all(n in ok[m] for m in rest)]
                add = greedy(sorted(free, key=lambda n: -cand[n][2]))
                if score(rest + add) > score(s):
                    s = rest + add
                    changed = True
                    break
        return s

    rng = random.Random(seed)
    best = improve(greedy(sorted(names, key=lambda n: (-cand[n][2], n))))
    for _ in range(restarts):
        order = names[:]
        rng.shuffle(order)
        s = improve(greedy(order))
        if score(s) > score(best):
            best = s
    best = sorted(best, key=lambda n: (cand[n][1], cand[n][0]))
    return best, len(names)


def rsu_records(cand, chosen):
    return [{"node": n, "x": float(cand[n][0]), "y": float(cand[n][1]), "tls": True, "lanes": cand[n][2],
             "degree": cand[n][3]} for n in chosen]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--x0", type=float)
    ap.add_argument("--y0", type=float)
    ap.add_argument("--w", type=float, default=2500)
    a = ap.parse_args()
    net = real_net.load(str(LUST_NET))
    cand = candidates(net)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.scan:
        rows = []
        for w in (2000, 2500, 3000):
            for x0 in range(4000, 8001, 250):
                for y0 in range(4000, 8001, 250):
                    n_c = sum(1 for c in cand.values() if x0 <= c[0] < x0 + w and y0 <= c[1] < y0 + w)
                    if n_c < 25:
                        continue
                    s, _ = select_in_window(cand, x0, y0, w, restarts=40)
                    rows.append({"w": w, "x0": x0, "y0": y0, "cand": n_c, "rsu": len(s),
                                 "lanes": sum(cand[n][2] for n in s)})
        rows.sort(key=lambda r: (r["w"], -r["rsu"], -r["cand"]))
        (OUT / "rsu_scan.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        for w in (2000, 2500, 3000):
            print([r for r in rows if r["w"] == w][:6])
        return
    s, n_c = select_in_window(cand, a.x0, a.y0, a.w)
    rec = rsu_records(cand, s)
    d = [math.dist((p["x"], p["y"]), (q["x"], q["y"])) for i, p in enumerate(rec) for q in rec[i + 1:]]
    nn = [min(math.dist((p["x"], p["y"]), (q["x"], q["y"])) for q in rec if q is not p) for p in rec]
    info = {"window": [a.x0, a.y0, a.x0 + a.w, a.y0 + a.w], "margin": MARGIN, "d_min": D_MIN,
            "sim_area": [a.x0 - MARGIN, a.y0 - MARGIN, a.x0 + a.w + MARGIN, a.y0 + a.w + MARGIN],
            "candidates_in_window": n_c, "candidates_total": len(cand), "n_rsu": len(rec),
            "min_pair_m": round(min(d), 1), "nn_median_m": round(sorted(nn)[len(nn) // 2], 1),
            "rsus": rec}
    (OUT / "rsu_layout.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "rsus"}, indent=1))


if __name__ == "__main__":
    main()
