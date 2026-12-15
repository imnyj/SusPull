"""real_road/test_lust.py: LuST 도구의 단위 시험(망 파일 없이 도는 부분).

  cd code/tools/real_road && ../../../.venv/Scripts/python.exe -m pytest -q test_lust.py
"""
import gzip
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "etc" / "scripts"))

import lust_cut  # noqa: E402
import lust_net  # noqa: E402


def test_segments_basic():
    inside = {"a", "b", "d", "e", "f"}
    assert lust_cut.segments(["x", "a", "b", "c", "d", "e", "y", "f"], inside) == [(1, 3), (4, 6), (7, 8)]
    assert lust_cut.segments(["a", "b"], inside) == [(0, 2)]
    assert lust_cut.segments(["x", "y"], inside) == []


VEHROUTE = """<routes>
<vehicle id="v1" type="passenger1" depart="100.00">
  <route edges="x a b c d" exitTimes="110.00 120.00 130.00 140.00 150.00"/>
</vehicle>
<vehicle id="bus1" type="bus" depart="100.00">
  <route edges="a b" exitTimes="110.00 120.00"/>
</vehicle>
<vehicle id="v2" type="passenger2a" depart="105.00">
  <routeDistribution><route edges="a z"/></routeDistribution>
  <route edges="a b x" exitTimes="115.00"/>
</vehicle>
<vehicle id="v3" type="passenger1" depart="50.00">
  <route edges="x y a" exitTimes="60.00"/>
</vehicle>
</routes>"""


def test_cut_entry_times(tmp_path):
    p = tmp_path / "vr.xml.gz"
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        fh.write(VEHROUTE)
    rows, st = lust_cut.cut(p, {"a", "b", "d"}, t0=100.0, span=100.0)
    got = [(round(t, 2), vid, k, tuple(e)) for t, vid, k, _, _, e in rows]
    # v1: 구간 a,b(앞 edge x 통과 110 -> 10), 구간 d(앞 edge c 통과 140 -> 40)
    # v2: 첫 edge에서 시작 -> 출발 105 -> 5, 마지막 route(routeDistribution 뒤)를 쓴다
    # v3: a의 앞 edge y 통과 시각 없음 -> 버림. bus는 버림
    assert got == [(5.0, "v2", 0, ("a", "b")), (10.0, "v1", 0, ("a", "b")), (40.0, "v1", 1, ("d",))]
    assert st["bus_skipped"] == 1 and st["no_entry_time"] == 1 and st["multi_segment_vehicles"] == 1


def test_cut_window(tmp_path):
    p = tmp_path / "vr.xml"
    p.write_text(VEHROUTE, encoding="utf-8")
    rows, st = lust_cut.cut(p, {"a", "b", "d"}, t0=108.0, span=30.0)   # [108, 138)
    assert [(r[1], r[2]) for r in rows] == [("v1", 0)]
    assert st["outside_window"] == 2


def test_write_routes_readable(tmp_path):
    sys.path.insert(0, str(HERE))
    import make_demand
    rows = [(5.0, "v2", 0, "p", 105.0, ["a", "b"]), (10.0, "v1", 0, "p", 100.0, ["a"])]
    lust_cut.write(rows, tmp_path, {"x": 1})
    r = make_demand.read_routes(tmp_path / "routes.rou.xml")
    assert r == [(5.0, "0", ["a", "b"]), (10.0, "1", ["a"])]


def test_select_in_window_constraints():
    # 400 m 간격 격자 5 x 5 후보, d_min 600: 서로 600 m 이상 + 같은 edge 공유 없음
    cand = {}
    for i in range(5):
        for j in range(5):
            cand[f"n{i}{j}"] = (i * 400.0, j * 400.0, 4 + (i + j) % 3, 4, {f"e{i}{j}"})
    s, n_c = lust_net.select_in_window(cand, -1, -1, 2000, d_min=600, restarts=50)
    assert n_c == 25
    for i, a in enumerate(s):
        for b in s[i + 1:]:
            assert math.dist(cand[a][:2], cand[b][:2]) >= 600
    assert len(s) == 9      # 800 m 간격 3 x 3이 최대(600 < 400*sqrt(2)=566이므로 대각 이웃도 함께 못 둔다)


def test_select_shared_edge_excluded():
    cand = {"a": (0.0, 0.0, 5, 3, {"e1"}), "b": (1000.0, 0.0, 5, 3, {"e1"}), "c": (2000.0, 0.0, 1, 3, {"e2"})}
    s, _ = lust_net.select_in_window(cand, -1, -1, 3000, d_min=600, restarts=5)
    assert len(s) == 2 and not ({"a", "b"} <= set(s))


def test_wilson_and_pooled():
    import summarize_lust as sl
    lo, hi = sl.wilson(0, 100)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0.03 < hi < 0.04
    rows = [{"seed": "11", "bh32_bytes": "1e9", "n_first_T3": "100", "n_late_T3": "1", "n_exempt_T3": "0",
             "n_first_T2": "50", "n_late_T2": "0", "n_exempt_T2": "10", "viol_T3": "0.1", "viol_T2": "0",
             "first_ms_T3": "10", "first_ms_T2": "20", "knob": ""},
            {"seed": "12", "bh32_bytes": "2e9", "n_first_T3": "300", "n_late_T3": "1", "n_exempt_T3": "0",
             "n_first_T2": "50", "n_late_T2": "1", "n_exempt_T2": "0", "viol_T3": "0.3", "viol_T2": "0",
             "first_ms_T3": "30", "first_ms_T2": "20", "knob": ""}]
    o = sl.pooled(rows)
    assert o["bh32_GB"] == pytest.approx(3.0)
    assert o["latec_T3"] == pytest.approx(2 / 400) and o["latec_T2"] == pytest.approx(1 / 90)
    assert o["late32_max_pooled"] == pytest.approx(1 / 90)
    assert o["first_ms_T3"] == pytest.approx((10 * 100 + 30 * 300) / 400)
    assert o["viol_T3_mean"] == pytest.approx(0.2)
