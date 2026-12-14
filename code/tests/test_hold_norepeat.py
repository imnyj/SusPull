"""12-11 계층 2 PullReq, Notify 되풀이(paper_design/14 A-2)의 재현과 회귀 시험.

재현 조건: 걸어 두는 계층(T2, 포아송)의 사본이 한도를 넘겼고 발행 배열 끝까지 다음 판이 없다. 수정 전에는 만료
재요청이 Notify로 바로 답을 받아 백홀 왕복(2 d_b = 20 ms)마다 PullReq와 Notify가 되풀이되었다. 수정 뒤에는 요청이
서버에 걸린 채로 남아(실행 구간 안에는 답이 없다) PullReq 1건으로 끝난다."""
import math

import numpy as np

from conftest import fake_stats, synthetic_ze, zero_predictor
from engine import Engine
from policy.baselines import PullOnly
from test_engine import _cfg

LI = 1          # T2


def _engine(cfg0, layers3, visits, fast=True, pubs=(-100.0,)):
    c = _cfg(cfg0, sim_s=2600.0)
    pred = zero_predictor()
    eng = Engine(c, layers3, synthetic_ze(n_steps=2600, visits=visits), PullOnly(c, layers3, predictor=pred,
                                                                                rng=np.random.default_rng(0)),
                 pred, 3, stats=fake_stats())
    eng.fast_chain = fast
    for tid in range(eng.rsus[0].n_topics):
        eng.publisher._cache[(0, tid, LI)] = np.array(pubs)      # t = -100 s의 판 하나뿐(다음 판 없음)
    eng.rsus[0]._pl.clear()
    return eng


def test_no_pullreq_notify_repeat_when_no_next_version(cfg0, layers3):
    """차량이 100~2500 s에 머문다. 사본(생성 -100 s)은 약 1700 s에 한도(1800 s)에 닿고 그 뒤 새 판이 없다.
    수정 전: 1700~2500 s 동안 20 ms마다 PullReq + Notify(각각 약 4만 건). 수정 뒤: 진입 pull 1건 + 걸어 둔 요청 1건."""
    assert layers3[LI].a_max == 1800.0
    for fast in (True, False):
        eng = _engine(cfg0, layers3, ((100.0, 2500.0),), fast)
        out = eng.run()
        assert out["sig_PullReq_T2"] == 2, out["sig_PullReq_T2"]
        assert out["sig_Notify_T2"] == 0
        assert out["bh_msgs_T2"] == 1                                # Data는 진입 때 받은 판 하나
        tp = eng.rsus[0].topics[0, LI]
        assert tp.longpoll and tp.pending == math.inf                # 요청은 서버에 걸려 있다
        assert tp.pull_g == [-100.0]
        assert abs(eng.tf[0, LI] - (100.0 + 2 * eng.backhaul.delay_s + eng.radio[LI])) < 1e-9


def test_entry_during_held_request_gets_copy(cfg0, layers3):
    """요청이 걸려 있는 동안(서버에 더 새 판이 없다) 들어온 차량은 사본을 바로 받는다. 새 PullReq는 없다.
    진입 모드가 pull(ReA)이어도 같은 요청에 합쳐 끝없이 기다리지 않고 사본을 받는다."""
    eng = _engine(cfg0, layers3, ((100.0, 2500.0), (2000.0, 2100.0)))
    out = eng.run()
    assert out["sig_PullReq_T2"] == 2 and out["sig_Notify_T2"] == 0
    assert abs(eng.tf[1, LI] - (2000.0 + eng.radio[LI])) < 1e-9
    # 늦음 1건은 사본이 없던 첫 차량(100 s)의 진입 pull이다. 둘째 차량은 서버에도 신선한 판이 없어 면제로 센다
    assert out["n_late_T2"] == 1 and out["n_exempt_T2"] == 1
    rsu = eng.rsus[0]
    n = eng.book.sig_msgs["PullReq"]
    eng.tf[1, LI] = math.inf
    rsu.on_vehicle_enter([(1, 0)], 8, 2200.0, ["pull"] * 4)
    assert abs(eng.tf[1, LI] - (2200.0 + eng.radio[LI])) < 1e-9
    assert eng.book.sig_layer["PullReq"][LI] == 2 and not rsu.topics[0, LI].waiters
    assert eng.book.sig_msgs["PullReq"] >= n


def test_held_request_answered_when_next_version_exists(cfg0, layers3):
    """다음 판이 배열에 있으면 예전과 같다: 걸어 둔 요청이 그 판이 생기는 즉시 Data로 답을 받는다(Notify 없음)."""
    eng = _engine(cfg0, layers3, ((100.0, 2500.0),), pubs=(-100.0, 2000.0))
    out = eng.run()
    assert out["sig_PullReq_T2"] == 2 and out["sig_Notify_T2"] == 0 and out["bh_msgs_T2"] == 2
    tp = eng.rsus[0].topics[0, LI]
    assert tp.pull_g == [-100.0, 2000.0] and abs(tp.pull_t[1] - (2000.0 + eng.backhaul.delay_s)) < 1e-9
