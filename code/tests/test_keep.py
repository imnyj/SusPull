"""12-10 유지 pull 변형(ProposedDK, PullKeepQ) 시험: 합성 사례(도착 전 유지, 기한 뒤 중단, 구독 없음), 사슬 단축 대조,
조절 경로 등록. 합성 사례는 T3 한도 3 s(cfg0), 예측 도착 100 s, 상대 오차 분위수 -0.3 ~ +0.3(선형)이다."""
import numpy as np
import pytest

import run
from conftest import REAL_ENV, REAL_EVAL_SEED, fake_stats, real_files_or_skip, synthetic_ze
from engine import Engine
from mobility.predictor import LEVELS, ArrivalPredictor
from policy.baselines import PullOnly
from policy.proposed import LayeredProxySubD, LayeredProxySubDK, PullKeepQ, PullQ


def _pred(lam=0.01, spread=0.3):
    q = np.linspace(-spread, spread, len(LEVELS))
    return ArrivalPredictor(np.stack([q] * 4), np.zeros(len(LEVELS)), 10.0, 0.5, np.array([lam]),
                            lam_edge=np.array([lam, lam]))


def _run(cfg0, layers, cls, t_in=100.0, eps=0.01, knob=None, fast=True):
    pred = _pred()
    pol = cls(cfg0, layers, eps=eps, knob=knob, predictor=pred, rng=np.random.default_rng(0))
    eng = Engine(cfg0, layers, synthetic_ze(visits=((t_in, t_in + 60.0),)), pol, pred, 3, stats=fake_stats())
    eng.fast_chain = fast
    return eng, eng.run()


def test_pullkeepq_keeps_copy_until_arrival(cfg0, layers3):
    """수준 0.01: 유지 구간은 약 70.6 s부터다. 사전 pull 1회(PullQ)는 도착 때 사본이 낡아 늦지만 유지 pull은 늦지 않는다."""
    _, base = _run(cfg0, layers3, PullOnly, eps=None)
    _, one = _run(cfg0, layers3, PullQ, knob=0.01)
    eng, keep = _run(cfg0, layers3, PullKeepQ, knob=0.01)
    assert one["n_late_T3"] == 1 and keep["n_late_T3"] == 0 and keep["n_late_T2"] == 0
    assert abs(eng.tf[0, 2] - (100.0 + eng.radio[2])) < 1e-9
    assert keep["sig_Subscribe"] == 0 and keep["sig_Unsubscribe"] == 0
    extra = keep["sig_PullReq_T3"] - base["sig_PullReq_T3"]
    A, lead = layers3[2].a_max, eng.lead[2]
    # 도착 전 약 29.4 s 동안 (A - lead)에서 A 간격으로 다시 pull한다(진입 때의 pull 1건은 사라진다)
    assert 29.4 / A - 2 <= extra <= 29.4 / (A - lead - 1.1) + 2
    # 집계: 계층 3·2 제어 건수 x ctrl_B = bh32_ctrl, PullReq는 계층별 열과 합이 같다
    n = sum(keep[f"sig_{k}_{L}"] for k in ("Subscribe", "Unsubscribe", "PullReq", "Notify") for L in ("T3", "T2"))
    assert keep["bh32_ctrl"] == pytest.approx(cfg0.ctrl_B * n)
    assert keep["sig_PullReq_T3"] == keep["pullreq_T3"]
    assert sum(keep[f"sig_PullReq_T{i}"] for i in (1, 2, 3, 4)) == keep["sig_PullReq"]


def test_keep_stops_at_deadline(cfg0, layers3):
    """기한(분위수 0.99 = 약 129.4 s) 뒤에 온 차량은 유지가 끝나 있어 늦는다. 기한이 없었다면 늦지 않는다."""
    _, late = _run(cfg0, layers3, PullKeepQ, t_in=140.0, knob=0.01)
    _, ok = _run(cfg0, layers3, PullKeepQ, t_in=125.0, knob=0.01)
    assert late["n_late_T3"] == 1 and ok["n_late_T3"] == 0
    # 기한 뒤에는 pull이 멈춘다: 140 s 도착의 도착 전 pull 수는 유지 구간 길이(약 58.8 s)로 정해진다
    assert late["sig_PullReq_T3"] - ok["sig_PullReq_T3"] <= (129.4 - 125.0) / (layers3[2].a_max - 1.2) + 3


def test_proposeddk_replaces_eps_subscription(cfg0, layers3):
    """합성 사례의 T2는 첫 수신 제약(사유 eps)으로 구독한다. DK는 그 자리에서 구독 없이 유지 pull로 첫 수신을 맞춘다."""
    _, d = _run(cfg0, layers3, LayeredProxySubD)
    eng, k = _run(cfg0, layers3, LayeredProxySubDK)
    assert d["why_eps_T2"] > 0 and d["sig_Subscribe_T2"] == 1
    assert k["why_eps_T2"] == d["why_eps_T2"] and k["sig_Subscribe"] == 0 and k["sig_PullReq_T2"] >= 1
    assert k["n_late_T2"] == 0 and d["n_late_T2"] == 0
    assert k["n_keep_claim"] > 0 and "n_keep_claim" not in d
    # T3도 이 사례에서는 사유 eps다(오차 폭 > 유효 시간). D는 약 29.4 s 구독(Data 약 30건), DK는 그 구간에 pull 약 12건
    assert d["why_eps_T3"] > 0 and d["sig_Subscribe_T3"] == 1 and k["n_late_T3"] == d["n_late_T3"] == 0
    assert 8 <= k["sig_PullReq_T3"] - d["sig_PullReq_T3"] <= 16
    assert k["bh_msgs_T3"] == k["sig_PullReq_T3"] and k["bh_bytes_T3"] < d["bh_bytes_T3"]


@pytest.mark.parametrize("cls,knob", [(LayeredProxySubDK, None), (PullKeepQ, 0.01)])
def test_keep_fast_chain_same_result_synthetic(cfg0, layers3, cls, knob):
    a = _run(cfg0, layers3, cls, knob=knob, fast=False)[1]
    b = _run(cfg0, layers3, cls, knob=knob, fast=True)[1]
    assert {k: v for k, v in a.items() if k != "n_events"} == {k: v for k, v in b.items() if k != "n_events"}


@pytest.mark.parametrize("method,knob", [("ProposedDK", None), ("PullKeepQ", 0.05)])
def test_keep_fast_chain_same_result_real(cfg, method, knob):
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
    for fast in (False, True):
        eng = Engine(c, L, ze, run.make_policy(method, c, L, 0.01, knob, P, REAL_EVAL_SEED), P, REAL_EVAL_SEED, stats=st)
        eng.fast_chain = fast
        outs.append(eng.run())
    a, b = ({k: v for k, v in o.items() if k != "n_events"} for o in outs)
    assert a == b
    assert outs[1]["sig_Subscribe_T3"] == 0 if method == "PullKeepQ" else True


def test_registration_and_calib_path(monkeypatch, cfg):
    """방안 등록: 새 이름은 목록 끝(기존 rng 첨자 유지), PullKeepQ는 PullQ와 같은 optuna 조절 경로를 탄다."""
    names = run.METHODS + run.EXTRA_METHODS
    assert names[16:18] == ["ProposedDK", "PullKeepQ"] and names.index("ProposedD") == 12 and names.index("PullQ") == 14
    assert run.CALIB_KNOB["PullKeepQ"] == run.CALIB_KNOB["PullQ"] == "optuna" and "ProposedDK" not in run.CALIB_KNOB
    lo, hi, mult = run.OPTUNA_SPACE["PullKeepQ"]
    seen = []

    def fake_eval(c, env, method, knob, eps=None):
        seen.append((method, knob, eps))
        return {"viol_all": 0.0, "bh_bytes": 1.0, "late32_max": 0.02 if knob < 0.01 else 0.001, "bh32_bytes": 1.0 / knob}

    monkeypatch.setattr(run, "_calib_eval", fake_eval)
    monkeypatch.setattr(run, "CALIB_COLS", ("late32_max", "bh32_bytes"))
    rows = run.calib_optuna(cfg, "d10_v30", "PullKeepQ", 0.0)
    assert len(rows) == max(run.OPTUNA_TRIALS, len(cfg.eps)) and all(lo <= r["knob"] <= hi for r in rows)
    assert [k for _, k, _ in seen[:len(cfg.eps)]] == pytest.approx([min(max(e * mult, lo), hi) for e in cfg.eps])
    k, v, ok = run.choose_knob(rows, 0.01)
    assert ok and v <= 0.01 and k >= 0.01
    us = run.build_units(cfg, ["d10_v30"], ["ProposedDK", "PullKeepQ"], [11], [0.01])
    assert [u.key for u in us] == ["d10_v30__ProposedDK__0.01__s11", "d10_v30__PullKeepQ__0.01__s11"]
    assert isinstance(run.make_policy("PullKeepQ", cfg, [], 0.01, 0.02, None, 11), PullKeepQ)
