"""12-08 재설정(paper_design/09) 시험: 계층별 제어 카운터, 조건부 늦음, 범위 l32, 새 비교 방안, 민감도 옵션."""
import numpy as np
import pytest

import run
from config import load_config
from conftest import REAL_ENV, REAL_EVAL_SEED, real_files_or_skip
from metrics import MetricBook
from net.messages import SIGNAL_KINDS


@pytest.fixture(scope="module")
def real_cfg():
    c = load_config()
    real_files_or_skip(c)
    return c


@pytest.fixture(scope="module")
def sims(real_cfg):
    """실제 궤적 한 환경에서 방안별 결과(범위 all, l32)."""
    out = {}
    c32 = real_cfg.with_scope("l32")
    for m, eps in (("ProposedD", 0.01), ("PullOnly", None), ("EarlySub", None)):
        out[m, "all"] = run.simulate(real_cfg, REAL_ENV, REAL_EVAL_SEED, m, eps=eps)
        out[m, "l32"] = run.simulate(c32, REAL_ENV, REAL_EVAL_SEED, m, eps=eps)
    for m in ("PullQ", "EarlySubQ"):
        out[m, "l32"] = run.simulate(c32, REAL_ENV, REAL_EVAL_SEED, m, eps=0.01)
        out[m, "knob"] = run.simulate(c32, REAL_ENV, REAL_EVAL_SEED, m, eps=0.01, knob=0.2)
    return out


def test_scope_l32_keeps_t3_t2(sims):
    """계층 4를 뺀 실행에서 계층 3, 2의 결과는 전체 실행과 같다(계층 사이에 결합이 없다)."""
    keys = ["bh_bytes_T3", "bh_bytes_T2", "late_T3", "late_T2", "latec_T3", "pullreq_T3", "pullreq_T2",
            "sig_Subscribe_T3", "sig_Unsubscribe_T3", "sig_Notify_T3", "bh32_bytes", "late32_max"]
    for m in ("ProposedD", "PullOnly", "EarlySub"):
        a, b = sims[m, "all"], sims[m, "l32"]
        for k in keys:
            assert a[k] == pytest.approx(b[k], abs=1e-12), (m, k)
        assert b["bh_bytes_T4"] < a["bh_bytes_T4"] or a["bh_bytes_T4"] == 0


def test_layer_signal_counts_sum(sims):
    for (m, sc), r in sims.items():
        for k in ("Subscribe", "Unsubscribe", "PullReq", "Notify"):
            assert sum(r[f"sig_{k}_T{i}"] for i in (1, 2, 3, 4)) == r[f"sig_{k}"], (m, sc, k)
        assert r["bh32_bytes"] == pytest.approx(r["bh32_data"] + r["bh32_ctrl"] + r["bh32_route"])
        assert r["bh32_data"] == pytest.approx(r["bh_bytes_T2"] + r["bh_bytes_T3"])


def test_new_baselines_modes(sims):
    """PullQ는 구독하지 않고, EarlySubQ는 계층 3을 pull하지 않는다."""
    for sc in ("l32", "knob"):
        q = sims["PullQ", sc]
        assert q["sig_Subscribe_T3"] == 0 and q["sig_Subscribe_T2"] == 0
        e = sims["EarlySubQ", sc]
        assert e["sig_Subscribe_T3"] > 0 and e["push_frac_T3"] == 1.0
    # 조절한 PullQ는 사전 pull만큼 PullReq가 늘지만 차량당 계층당 1회를 넘지 않는다
    extra = sims["PullQ", "knob"]["sig_PullReq_T3"] - sims["PullOnly", "l32"]["sig_PullReq_T3"]
    assert 0 < extra <= sims["PullQ", "knob"]["n_first_T3"] * 1.2
    # 분위수 시작 구독은 출발 때부터 구독하는 EarlySub보다 계층 3 Data가 많지 않다
    assert sims["EarlySubQ", "l32"]["bh_bytes_T3"] <= sims["EarlySub", "l32"]["bh_bytes_T3"] * 1.001


def test_report_rate_zero_sends_no_route(real_cfg):
    c = real_cfg.with_scope("l32")
    c.report_rate = 0.0
    r = run.simulate(c, REAL_ENV, REAL_EVAL_SEED, "ProposedD", eps=0.01)
    assert r["sig_RouteReport"] == 0 and r["sig_PredUpdate"] == 0 and r["bh32_route"] == 0


def test_var_tag_and_fit_env(real_cfg):
    c = real_cfg.with_scope("l32")
    assert run.var_tag(c) == "" and run.fit_env(c, REAL_ENV) == REAL_ENV
    c.report_rate, c.fit_shift = 0.7, 1
    c.backhaul["delay_s"] = 0.02
    c.radio["rate_bps"] = 6e6
    assert run.var_tag(c) == "__rr0.7__db0.02__rate6M__fs1"
    assert run.fit_env(c, REAL_ENV) != REAL_ENV and run.fit_env(c, REAL_ENV).endswith("_v50")
    assert c.db_assumed == 0.02
    c.backhaul["assumed_s"] = 0.01
    assert c.db_assumed == 0.01 and c.pull_lead_s(2) == pytest.approx(0.02 + c.radio_delay(2))


def test_conditional_late_excludes_exempt(layers):
    """제외 사례는 조건부 확률의 분모에서 빠진다: 진입 4건 중 제외 1건, 늦음 1건이면 1/3."""
    b = MetricBook(layers, 0.0, 100.0, 100)
    t_in = np.array([10.0, 20.0, 30.0, 40.0])
    tf = np.array([10.0, 20.5, 31.0, 40.0])          # 둘째(늦음), 셋째(늦지만 제외)
    b.on_first_receive(2, t_in, t_in + 50.0, tf, 0.0, np.ones(4, bool), np.array([False, False, True, False]))
    s = b.summary()
    assert s["n_first_T3"] == 4 and s["n_exempt_T3"] == 1 and s["n_late_T3"] == 1
    assert s["late_T3"] == pytest.approx(0.25) and s["latec_T3"] == pytest.approx(1 / 3)
    assert set(f"sig_{k}_T3" for k in SIGNAL_KINDS) <= set(s)


def test_choose_knob_uses_metric_columns(monkeypatch):
    rows = [{"knob": 1, "viol_all": 0.0, "bh_bytes": 9, "late32_max": 0.5, "bh32_bytes": 1},
            {"knob": 2, "viol_all": 0.5, "bh_bytes": 1, "late32_max": 0.0, "bh32_bytes": 5}]
    monkeypatch.setattr(run, "CALIB_COLS", ("viol_all", "bh_bytes"))
    assert run.choose_knob(rows, 0.01)[0] == 1
    monkeypatch.setattr(run, "CALIB_COLS", ("late32_max", "bh32_bytes"))
    assert run.choose_knob(rows, 0.01)[0] == 2
