"""12-11 ProposedDK 기준 ablation 변형(ProposedDKMean, ProposedDKHold, PullKeepE) 시험.
합성 사례는 test_keep.py와 같다: T3 한도 3 s(cfg0), 예측 도착 100 s, 상대 오차 분위수 -0.3 ~ +0.3(선형)."""
import numpy as np
import pytest

import run
from conftest import fake_stats, synthetic_ze
from engine import Engine
from policy.proposed import (LayeredProxySubDK, LayeredProxySubDKHold, LayeredProxySubDKMean, PullKeepE,
                             PullKeepEMean, PullKeepQ)
from test_keep import _pred, _run


def _same(a, b):
    return {k: v for k, v in a.items() if k != "n_events"} == {k: v for k, v in b.items() if k != "n_events"}


def test_registration_appended_at_end(cfg):
    """새 이름 셋은 목록 끝에 붙고 기존 방안의 rng 첨자는 그대로다. PullKeepE는 조절 없이 eps가 붙은 단위를 만든다."""
    names = run.METHODS + run.EXTRA_METHODS
    # 12-16 Round 4 방안(OraclePull 등)이 그 뒤에 더 붙었다(test_round4.py). 이 넷의 자리(18~21)는 그대로다
    assert names[18:22] == ["ProposedDKMean", "ProposedDKHold", "PullKeepE", "PullKeepEMean"]
    assert [names.index(m) for m in ("Proposed", "ProposedD", "PullQ", "EarlySubQ", "ProposedDK", "PullKeepQ")] == [
        0, 12, 14, 15, 16, 17]
    assert not {"ProposedDKMean", "ProposedDKHold", "PullKeepE"} & set(run.CALIB_KNOB)
    us = run.build_units(cfg, ["d10_v30"], ["ProposedDKMean", "ProposedDKHold", "PullKeepE", "PullOnly"], [11], [0.01])
    assert [u.key for u in us] == ["d10_v30__ProposedDKMean__0.01__s11", "d10_v30__ProposedDKHold__0.01__s11",
                                   "d10_v30__PullKeepE__0.01__s11", "d10_v30__PullOnly__none__s11"]
    for m, cls in (("ProposedDKMean", LayeredProxySubDKMean), ("ProposedDKHold", LayeredProxySubDKHold),
                   ("PullKeepE", PullKeepE)):
        assert type(run.make_policy(m, cfg, [], 0.01, None, None, 11)) is cls


def test_one_attribute_each():
    """변형마다 DK(또는 PullKeepQ)와 다른 클래스 속성은 하나뿐이다."""
    attrs = ("start_mean", "cam_lead0", "skip_rule", "arrive_end", "force", "keep_pull", "keep_kind")
    diff = lambda a, b: [k for k in attrs if getattr(a, k) != getattr(b, k)]
    assert diff(LayeredProxySubDKMean, LayeredProxySubDK) == ["start_mean"]
    assert diff(LayeredProxySubDKHold, LayeredProxySubDK) == ["keep_kind"]
    assert diff(PullKeepE, PullKeepQ) == []


def test_dkmean_starts_at_mean(cfg0, layers3):
    """평균 시작: 유지 pull이 예측 도착 - 2 d_b(약 99.98 s)에 시작한다. 100 s 도착은 맞추지만 도착 전 pull이 적고,
    평균보다 일찍(95 s) 온 차량은 DK(분위수 시작 약 70.6 s)와 달리 사본이 없어 늦는다."""
    _, dk = _run(cfg0, layers3, LayeredProxySubDK)
    _, mean = _run(cfg0, layers3, LayeredProxySubDKMean)
    assert mean["sig_Subscribe"] == 0 and mean["n_keep_claim"] == dk["n_keep_claim"] > 0
    assert mean["why_eps_T3"] == dk["why_eps_T3"] > 0
    assert dk["sig_PullReq_T3"] - mean["sig_PullReq_T3"] >= 8          # 약 29.4 s의 유지 구간이 사라진다
    assert mean["bh_bytes_T3"] < dk["bh_bytes_T3"]
    _, dk_early = _run(cfg0, layers3, LayeredProxySubDK, t_in=95.0)
    _, mean_early = _run(cfg0, layers3, LayeredProxySubDKMean, t_in=95.0)
    assert dk_early["n_late_T3"] == 0 and mean_early["n_late_T3"] == 1


def _rsu_with_claim(cfg0, layers3, kind):
    pred = _pred()
    pol = LayeredProxySubDK(cfg0, layers3, eps=0.01, predictor=pred, rng=np.random.default_rng(0))
    eng = Engine(cfg0, layers3, synthetic_ze(), pol, pred, 3, stats=fake_stats())
    rsu, li, key = eng.rsus[0], 2, (7, 0)
    rsu.set_claim(0, li, key, 50.0, 130.0, 60.0, kind)      # 시작 50 s, 기한 130 s, 지금 60 s
    return eng, rsu, rsu.topics[0, li], key


@pytest.mark.parametrize("kind,after_arrival", [(3, 0), (4, 1)])
def test_hold_claim_valid_until_leave(cfg0, layers3, kind, after_arrival):
    """요구 종류 3은 도착하면 끝나고, 종류 4는 도착 뒤에도(기한이 지나도) 이탈 감지까지 유효하다. 둘 다 Subscribe는 없다."""
    eng, rsu, tp, key = _rsu_with_claim(cfg0, layers3, kind)
    assert tp.n_keep == 1 and tp.n_active == 0 and not tp.subscribed
    rsu.present[0][7] = 0                                   # 도착(수요 0, 계획 0)
    rsu._eval(0, 2, key, 100.0)
    assert tp.n_keep == after_arrival
    rsu._eval(0, 2, key, 140.0)                             # 도착 기한 뒤에도 체류 중이면 그대로
    assert tp.n_keep == after_arrival
    rsu.on_vehicle_leave(7, [(0, 0)], 160.0)
    assert tp.n_keep == 0 and key not in tp.claims and not tp.subscribed
    assert eng.book.sig_msgs["Subscribe"] == 0 and not tp.intervals


def test_hold_no_start_pull_when_present(cfg0, layers3):
    """종류 4가 차량이 와 있는 동안 시작 시각을 맞으면 시작 pull을 새로 보내지 않는다(사본이 신선하면 만료 확인만 건다)."""
    pred = _pred()
    pol = LayeredProxySubDK(cfg0, layers3, eps=0.01, predictor=pred, rng=np.random.default_rng(0))
    eng = Engine(cfg0, layers3, synthetic_ze(), pol, pred, 3, stats=fake_stats())
    rsu, li, key = eng.rsus[0], 2, (7, 0)
    rsu.pull(0, li, 40.0)                                   # 사본을 만든다(도착 40.02 s)
    rsu.present[0][7] = 0
    tp = rsu.topics[0, li]
    n0 = len(tp.pull_t)
    rsu.set_claim(0, li, key, 41.0, 130.0, 40.5, 4)
    rsu._eval(0, li, key, 41.0)                             # 시작 시각: 유효해지지만 차량이 있으므로 pull은 없다
    assert tp.n_keep == 1 and len(tp.pull_t) == n0


def test_dkhold_synthetic_equals_dk(cfg0, layers3):
    """차량 한 대의 합성 사례에서는 도착 뒤의 유지가 '체류 중 만료 전 재요청'과 겹치므로 DK와 결과가 같다."""
    _, dk = _run(cfg0, layers3, LayeredProxySubDK)
    _, hold = _run(cfg0, layers3, LayeredProxySubDKHold)
    assert hold["sig_Subscribe"] == 0 and hold["n_late_T3"] == 0 and hold["n_late_T2"] == 0
    assert _same(dk, hold)
    a = _run(cfg0, layers3, LayeredProxySubDKHold, fast=False)[1]
    assert _same(a, hold)


def test_pullkeepe_is_pullkeepq_at_eps(cfg0, layers3):
    """PullKeepE = 수준을 eps로 고정한 PullKeepQ: 조절 값 eps를 준 PullKeepQ와 결과가 같고 구독은 없다."""
    _, q = _run(cfg0, layers3, PullKeepQ, knob=0.01)
    _, e = _run(cfg0, layers3, PullKeepE)
    assert _same(q, e) and e["sig_Subscribe"] == 0 and e["n_late_T3"] == 0 and e["n_keep_claim"] > 0
    assert e["push_frac_T3"] == 0.0
    _, e5 = _run(cfg0, layers3, PullKeepE, eps=0.05)
    _, q5 = _run(cfg0, layers3, PullKeepQ, eps=0.05, knob=0.05)
    assert _same(q5, e5) and e5["sig_PullReq_T3"] < e["sig_PullReq_T3"]     # 수준이 크면 유지 구간이 짧다
    with pytest.raises(ValueError):
        _run(cfg0, layers3, PullKeepE, knob=0.2)


def test_pullkeepemean_starts_at_mean(cfg0, layers3, cfg):
    """12-14: PullKeepEMean은 PullKeepE와 start_mean만 다르다. 유지 pull이 예측 도착 - 2 d_b에 시작하므로
    도착 전 pull이 적고, 평균보다 일찍(95 s) 온 차량은 PullKeepE와 달리 사본이 없어 늦는다. 구독은 없다."""
    attrs = ("start_mean", "cam_lead0", "skip_rule", "arrive_end", "force", "keep_pull", "keep_kind")
    assert [k for k in attrs if getattr(PullKeepEMean, k) != getattr(PullKeepE, k)] == ["start_mean"]
    assert "PullKeepEMean" not in run.CALIB_KNOB
    us = run.build_units(cfg, ["d10_v30"], ["PullKeepEMean"], [11], [0.01])
    assert [u.key for u in us] == ["d10_v30__PullKeepEMean__0.01__s11"]
    assert type(run.make_policy("PullKeepEMean", cfg, [], 0.01, None, None, 11)) is PullKeepEMean
    _, e = _run(cfg0, layers3, PullKeepE)
    _, m = _run(cfg0, layers3, PullKeepEMean)
    assert m["sig_Subscribe"] == 0 and m["n_keep_claim"] == e["n_keep_claim"] > 0
    assert e["sig_PullReq_T3"] - m["sig_PullReq_T3"] >= 8 and m["bh_bytes_T3"] < e["bh_bytes_T3"]
    _, e_early = _run(cfg0, layers3, PullKeepE, t_in=95.0)
    _, m_early = _run(cfg0, layers3, PullKeepEMean, t_in=95.0)
    assert e_early["n_late_T3"] == 0 and m_early["n_late_T3"] == 1
    with pytest.raises(ValueError):
        _run(cfg0, layers3, PullKeepEMean, knob=0.2)
