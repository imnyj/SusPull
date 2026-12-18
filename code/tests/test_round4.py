"""12-16 Round 4 1단계(paper_design/20) 시험: Oracle-pull 기준선, eps/2 수준 변형, 늦은 첫 수신 기록(B-3).
합성 사례는 cfg0(T3 한도 3 s, 예열 0), RSU 1개, 차량 1대, 예측 도착 100 s, 상대 오차 분위수 -0.3 ~ +0.3이다."""
import copy

import numpy as np
import pytest

import run
from conftest import REAL_ENV, REAL_EVAL_SEED, fake_stats, real_files_or_skip, synthetic_ze
from engine import Engine
from mobility.predictor import LEVELS, ArrivalPredictor
from policy.baselines import RSUC, Oracle, OraclePull, PullOnly
from policy.proposed import PullKeepE, PullKeepEHalf, PullKeepEMean, PullKeepEMeanHalf


def _pred(lam=0.01, spread=0.3):
    q = np.linspace(-spread, spread, len(LEVELS))
    return ArrivalPredictor(np.stack([q] * 4), np.zeros(len(LEVELS)), 10.0, 0.5, np.array([lam]),
                            lam_edge=np.array([lam, lam]))


def _run(cfg0, layers, cls, t_in=100.0, eps=None, t_known=0.0, record=False):
    pred = _pred()
    ze = synthetic_ze(visits=((t_in, t_in + 60.0),))
    ze["veh_t_known"] = np.array([t_known])
    pol = cls(cfg0, layers, eps=eps, knob=None, predictor=pred, rng=np.random.default_rng(0))
    eng = Engine(cfg0, layers, ze, pol, pred, 3, stats=fake_stats())
    eng.record_first = record
    return eng, eng.run()


def test_oraclepull_fresh_at_arrival_without_subscription(cfg0, layers3):
    """RSU에 사본이 없을 때: PullOnly는 진입 pull로 늦고, Oracle-pull은 도착 2 d_b 전 pull 1회로 늦지 않는다."""
    _, base = _run(cfg0, layers3, PullOnly)
    eng, op = _run(cfg0, layers3, OraclePull)
    assert base["n_late_T3"] == 1 and op["n_late_T3"] == 0 and op["n_late_T2"] == 0
    assert abs(eng.tf[0, 2] - (100.0 + eng.radio[2])) < 1e-9
    assert op["sig_Subscribe"] == 0 and op["sig_RouteReport"] == 0 and op["sig_PredUpdate"] == 0
    # 도착 전 pull이 진입 pull을 대신한다(체류 중 만료 재요청 수는 같은 규칙이라 1건 안팎만 다르다)
    assert abs(op["sig_PullReq_T3"] - base["sig_PullReq_T3"]) <= 1
    assert op["bh_bytes_T3"] <= base["bh_bytes_T3"] + layers3[2].size_bytes


def _run_logged(cfg0, layers, cls, visits, knob=None, record_first=False):
    """차량 여러 대(방문마다 1대) 합성 사례를 돌리고 백홀 송신 기록 (시각, 종류, 계층)을 함께 돌려준다."""
    pred = _pred()
    ze = synthetic_ze(n_steps=300, visits=visits)
    pol = cls(cfg0, layers, eps=None, knob=knob, predictor=pred, rng=np.random.default_rng(0))
    eng = Engine(cfg0, layers, ze, pol, pred, 3, stats=fake_stats())
    eng.record_first = record_first
    log, send = [], eng.backhaul.send

    def logged(t, msg, layer=None, count=1, **kw):
        log.append((t, msg.kind, layer))
        return send(t, msg, layer, count, **kw)
    eng.backhaul.send = logged
    return eng, eng.run(), log


def test_oraclepull_skips_when_copy_is_fresh(cfg0, layers3):
    """critic 중요-2: OraclePull 예약 경로로 검사한다. A가 100 s에 들어온 뒤 B가 0.5 s 뒤에 오면 사본이 문턱 안이라
    B 앞 확인 시각에 PullReq가 없다. A가 일찍 떠난 뒤 B가 사본 문턱(A3 - lead)을 넘어 오면 B 앞에 PullReq 1건이
    tau - 2 d_b - 1 us에 나간다."""
    rt = 2 * 0.010 + 1e-6
    _, _, log = _run_logged(cfg0, layers3, OraclePull, ((100.0, 160.0), (100.5, 160.5)))
    pre = [x for x in log if x[1] == "PullReq" and x[2] == 2 and 100.3 < x[0] < 100.5]
    assert pre == []
    eng, out, log = _run_logged(cfg0, layers3, OraclePull, ((100.0, 101.0), (106.0, 120.0)))
    pre = [x for x in log if x[1] == "PullReq" and x[2] == 2 and 105.5 < x[0] < 106.0]
    assert len(pre) == 1 and pre[0][0] == pytest.approx(106.0 - rt, abs=1e-9)
    assert out["n_late_T3"] == 0


def test_unreported_vehicle_oracles_still_know(cfg0, layers3):
    """critic 중요-2(engine ROUTE의 oracle 예외): 경로를 아무도 보고하지 않아도(report_rate 0) 오라클은 늦지 않는다.
    PullOnly는 사본 없는 진입이라 늦는다."""
    c = copy.deepcopy(cfg0)
    c.report_rate = 0.0
    _, base = _run(c, layers3, PullOnly)
    for cls in (OraclePull, Oracle):
        eng, op = _run(c, layers3, cls)
        assert not eng.reports.any()
        assert base["n_late_T3"] == 1 and op["n_late_T3"] == 0


def test_record_valid_wait_differs_for_stale_copy(cfg0, layers3):
    """critic 중요-2: 낡은 사본을 바로 주는 방안(RSUC, 'any' 모드)에서 늦은 진입의 첫 수신 지연은 d_r이고,
    유효 대기는 그 뒤 처음 나이 <= A인 판이 차량에 닿는 시각까지다."""
    visits = tuple((100.0 + 7.3 * i, 160.0 + 7.3 * i) for i in range(10))
    # critic 2차 경미-6: finalize를 두 번 부르지 않도록 기록을 켠 채 한 번만 돌린다
    eng, rec, _ = _run_logged(cfg0, layers3, RSUC, visits, knob=5.0, record_first=True)
    rows = rec["_first_late"]["rows"]
    r3 = rows[rows[:, 0] == 2]
    stale = r3[r3[:, 6] > r3[:, 5] + 1e-6]
    assert len(stale) > 0
    A = layers3[2].a_max
    tl_t, tl_g = eng.rsus[0].forward(0, 2, eng.radio[2])
    for row in stale:
        t_in, delay, vw = row[4], row[5], row[6]
        assert delay == pytest.approx(eng.radio[2], abs=1e-9)
        k = int(np.searchsorted(tl_t, t_in + vw - 1e-9))
        assert tl_t[k] == pytest.approx(t_in + vw, abs=1e-9) and tl_t[k] - tl_g[k] <= A
        # 그 사이 신선한 판은 없다
        mid = (tl_t > t_in + delay + 1e-9) & (tl_t < t_in + vw - 1e-9)
        assert not np.any((tl_t[mid] - tl_g[mid]) <= A)


def test_route_known_within_2db_is_late_for_both_oracles(cfg0, layers3):
    """A-3 재현: 경로가 도착 2 d_b(20 ms) 안에서야 알려지면 Oracle도 Oracle-pull도 늦는다(d50_v70 s15의 1건과 같은 경우).
    지연 = (t_known + 2 d_b) - t_in + d_r."""
    for cls in (Oracle, OraclePull):
        eng, out = _run(cfg0, layers3, cls, t_known=100.0 - 0.0188)
        assert out["n_late_T3"] == 1
        assert eng.tf[0, 2] - 100.0 == pytest.approx(2 * 0.010 - 0.0188 + eng.radio[2], abs=1e-6)


def test_half_level_variants(cfg0, layers3):
    """PullKeepEHalf(eps)는 PullKeepE(eps/2)와 행 전체가 같다. 평균 시작 변형도 같다."""
    for half, full in ((PullKeepEHalf, PullKeepE), (PullKeepEMeanHalf, PullKeepEMean)):
        e1, a = _run(cfg0, layers3, half, eps=0.02)
        e2, b = _run(cfg0, layers3, full, eps=0.01)
        assert e1.policy.level == pytest.approx(0.01) and e2.policy.level == pytest.approx(0.01)
        assert a == b
    # 대조군(critic 중요-2): 이 사례에서 수준이 결과를 실제로 바꾼다(PullKeepE 0.01 != 0.02)
    a = _run(cfg0, layers3, PullKeepE, eps=0.01, t_in=100.0)[1]
    b = _run(cfg0, layers3, PullKeepE, eps=0.02, t_in=100.0)[1]
    assert a != b


def test_first_record_values_and_no_side_effect(cfg0, layers3):
    """B-3 기록: 늦은 진입 1건(사본 없음 -> 진입 pull)의 지연 = 2 d_b + d_r. 기록을 켜도 기존 열은 같다."""
    eng, rec = _run(cfg0, layers3, PullOnly, record=True)
    _, plain = _run(cfg0, layers3, PullOnly, record=False)
    late = rec.pop("_first_late")
    extra = {k for k in rec if k not in plain}
    assert all(k.startswith(("lw_", "lv_", "nl_")) for k in extra) and extra
    assert {k: rec[k] for k in plain} == plain       # n_events 포함(기록은 finalize에서만 한다, critic 중요-2)
    rt = 2 * 0.010 + eng.radio[2]
    rows = late["rows"]
    r3 = rows[rows[:, 0] == 2]
    assert len(r3) == 1 and r3[0, 5] == pytest.approx(rt) and r3[0, 6] == pytest.approx(rt)
    assert r3[0, 7] == pytest.approx(10.0)                          # 진입 속도(합성 v0)
    assert rec["lw_mean_ms_T3"] == pytest.approx(1000 * rt) and rec["lw_max_ms_T3"] == pytest.approx(1000 * rt)
    assert rec["lw_dist_mean_m_T3"] == pytest.approx(rt * 10.0)
    cnt = late["cnt"]
    c3 = cnt[cnt[:, 0] == 2][0]
    assert c3[1] == 1 and c3[2] == 1


def test_registration_round4(cfg):
    """새 이름은 목록 끝(기존 rng 첨자 유지). OraclePull은 eps 없이, eps/2 변형은 eps를 키에 붙인다."""
    names = run.METHODS + run.EXTRA_METHODS
    assert names.index("PullKeepE") == 20 and names.index("PullKeepEMean") == 21
    assert names[-3:] == ["OraclePull", "PullKeepEHalf", "PullKeepEMeanHalf"]
    us = run.build_units(cfg, ["d10_v30"], ["OraclePull", "PullKeepEHalf"], [11], [0.001])
    assert [u.key for u in us] == ["d10_v30__OraclePull__none__s11", "d10_v30__PullKeepEHalf__0.001__s11"]
    assert isinstance(run.make_policy("OraclePull", cfg, [], None, None, None, 11), OraclePull)
    assert isinstance(run.make_policy("PullKeepEMeanHalf", cfg, [], 0.01, None, None, 11), PullKeepEMeanHalf)


def test_half_equals_full_real(cfg):
    """실제 궤적(d2.5_v50 s11, l32): PullKeepEHalf 0.01과 PullKeepE 0.005의 결과가 같다."""
    real_files_or_skip(cfg)
    from ldm.layers import layers_from
    from mobility.extract import load_zone_events
    from mobility.predictor import load_topic_stats
    from scenario import Scenario
    c = cfg.with_scope("l32")
    L = layers_from(c)
    ze = load_zone_events(Scenario(c.mobility_root, REAL_ENV, REAL_EVAL_SEED).zone_file)
    P = ArrivalPredictor.load(run.predictor_file(REAL_ENV))
    st = load_topic_stats(run.stats_file(REAL_ENV))
    outs = []
    for m, e in (("PullKeepEHalf", 0.01), ("PullKeepE", 0.005)):
        eng = Engine(c, L, ze, run.make_policy(m, c, L, e, None, P, REAL_EVAL_SEED), P, REAL_EVAL_SEED, stats=st)
        outs.append(eng.run())
    assert outs[0] == outs[1]
