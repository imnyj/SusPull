"""12-16 Round 4 확률 백홀 지연(net/backhaul.py DelayDist, paper_design/20 4.1 결정 4) 시험.
고정 지연(기본)은 이전 경로와 결과가 같고, 확률 지연은 평균이 d_b이며 RSU 사본 시간표가 순서를 지킨다."""
import copy
import csv

import numpy as np
import pytest

import run
from conftest import REAL_ENV, REAL_EVAL_SEED, fake_stats, real_files_or_skip, synthetic_ze
from engine import Engine
from net.backhaul import Backhaul, DelayDist
from policy.baselines import Oracle, OraclePull, PullOnly
from policy.proposed import PullKeepE
from test_round4 import _pred


def _sto_cfg(cfg0, dist="exp", base=0.005, shape=0.5):
    c = copy.deepcopy(cfg0)
    c.backhaul.update({"dist": dist, "base_s": base, "shape": shape})
    return c


def test_fixed_default_has_no_sampler(cfg0):
    bh = Backhaul(cfg0.backhaul["delay_s"], cfg0, book=None, seed=3)
    assert bh.sto is None and bh.dist == "fixed" and bh.draw() == 0.010


@pytest.mark.parametrize("dist,base,shape", [("exp", 0.005, 1.0), ("sgamma", 0.002, 0.5)])
def test_delay_mean_and_floor(dist, base, shape):
    d = DelayDist(dist, 0.010, base, shape, seed=11)
    x = np.array([d.draw() for _ in range(200_000)])
    assert x.min() >= base and abs(x.mean() - 0.010) < 0.0002
    y = d.draw_n(200_000)
    assert abs(y.mean() - 0.010) < 0.0002


def test_push_arrivals_fifo_and_deterministic():
    d = DelayDist("sgamma", 0.010, 0.002, 0.5, seed=5)
    pubs = np.cumsum(np.full(500, 0.02))                 # 간격 20 ms: 꼬리 지연이 순서를 뒤집을 수 있다
    a = d.push_arrivals(pubs, 0, 1, 2)
    assert np.all(np.diff(a) >= 0) and np.all(a >= pubs + 0.002)
    assert np.array_equal(a, DelayDist("sgamma", 0.010, 0.002, 0.5, seed=5).push_arrivals(pubs, 0, 1, 2))
    assert not np.array_equal(a, d.push_arrivals(pubs, 0, 1, 1))


def _eng(c, layers, cls, visits, eps=None):
    pred = _pred()
    ze = synthetic_ze(n_steps=900, visits=visits)
    pol = cls(c, layers, eps=eps, knob=None, predictor=pred, rng=np.random.default_rng(0))
    eng = Engine(c, layers, ze, pol, pred, 3, stats=fake_stats())
    eng.extra_pct = True
    return eng, eng.run()


@pytest.mark.parametrize("dist", ["exp", "sgamma"])
def test_stochastic_engine_runs_and_copy_timeline_monotone(cfg0, layers3, dist):
    """PullOnly, 방문 여러 개: 사본 시간표의 판이 비감소이고, 첫 수신 지연이 한 점이 아니다."""
    visits = tuple((100.0 + 37.3 * i, 160.0 + 37.3 * i) for i in range(16))
    c = _sto_cfg(cfg0, dist, 0.005 if dist == "exp" else 0.002, 0.5)
    eng, out = _eng(c, layers3, PullOnly, visits)
    assert eng.backhaul.sto is not None and out["bh_dist"] == dist
    for tp in eng.rsus[0].topics.values():
        assert all(b >= a for a, b in zip(tp.pull_g, tp.pull_g[1:]))
        assert all(b >= a for a, b in zip(tp.pull_t, tp.pull_t[1:]))
    fd = np.array(eng.book.first_delay[2])
    assert len(fd) > 0 and np.all(fd >= eng.radio[2] - 1e-12)
    assert out["first_max_ms_T3"] >= out["first_p99_ms_T3"] >= out["first_p50_ms_T3"]


def test_first_pull_delay_is_sum_of_two_draws(cfg0, layers3):
    """사본 없는 진입 pull의 첫 수신 = 진입 + (요청 지연 + 답 지연) + d_r. 두 지연은 같은 난수열의 앞 두 값이다."""
    c = _sto_cfg(cfg0, "exp", 0.005)
    eng, out = _eng(c, layers3, PullOnly, ((100.0, 160.0),))
    ref = DelayDist("exp", 0.010, 0.005, 1.0, seed=3)
    # critic 2차 중요-3: 진입 pull은 계층 순서(0, 1, 2, ...)로 나가므로 계층 li는 (2 li, 2 li + 1)번째 값을 쓴다
    xs = [ref.draw() for _ in range(2 * len(layers3))]
    for li in range(len(layers3)):
        d = eng.tf[0, li] - 100.0 - eng.radio[li]
        assert abs(d - (xs[2 * li] + xs[2 * li + 1])) < 1e-12, li
    assert abs(eng.tf[0, 2] - 100.0 - eng.radio[2] - 0.020) > 1e-9


@pytest.mark.parametrize("dist", ["exp", "sgamma"])
def test_clairvoyant_oracles_not_late(cfg0, layers3, dist):
    """12-16 결정(중요-3): 확률 지연에서 Oracle, OraclePull은 각 요청의 실현 지연을 미리 알아 늦지 않는다.
    첫 수신 = 진입 + d_r(답이 tau - 1 us에 닿는다). 같은 사례의 PullOnly는 늦는다."""
    c = _sto_cfg(cfg0, dist, 0.005 if dist == "exp" else 0.002, 0.5)
    visits = tuple((100.0 + 37.3 * i, 101.0 + 37.3 * i) for i in range(6))     # 짧게 머물러 매번 사본이 낡는다
    _, base = _eng(c, layers3, PullOnly, visits)
    assert base["n_late_T3"] > 0
    for cls in (OraclePull, Oracle):
        eng, out = _eng(c, layers3, cls, visits)
        assert out["n_late_T3"] == 0 and out["n_late_T2"] == 0, cls.name
        assert not any(r.force for r in eng.rsus), cls.name
        d3 = eng.tf[:, 2] - np.array([v[0] for v in visits])
        assert np.allclose(d3, eng.radio[2], atol=1e-9)


def _eng_patched(c, layers, cls, visits, first_draws, big, small=0.005):
    """엔진을 만들고 단건 지연 draw를 바꾼다: 처음 first_draws건은 big, 그 뒤는 small(합성 재현용)."""
    pred = _pred()
    ze = synthetic_ze(n_steps=900, visits=visits)
    pol = cls(c, layers, eps=None, knob=None, predictor=pred, rng=np.random.default_rng(0))
    eng = Engine(c, layers, ze, pol, pred, 3, stats=fake_stats())
    k = {"n": 0}

    def draw():
        k["n"] += 1
        return big if k["n"] <= first_draws else small
    eng.backhaul.sto.draw = draw
    return eng


def test_oracle_subscription_join_not_late(cfg0, layers3):
    """critic 2차 중요-1, 중요-3: 차량 C(도착 100.5 s)의 실현 지연이 커서(요청, 답 각 0.4 s) 구독을 99.7 s에 먼저 연다.
    차량 B(도착 100.0 s)는 99.99 s에 자기 구독을 열려 하지만 토픽이 이미 구독 중이다. C의 첫 답은 100.5 s에 닿는다.
    고친 코드는 B가 미리 뽑은 지연으로 pull을 따로 보내 늦지 않는다(이전 코드는 C의 답에 합쳐 늦었다)."""
    c = _sto_cfg(cfg0, "exp", 0.005)
    visits = ((100.5, 160.5), (100.0, 160.0))          # 차량 0 = C(먼저 경로 처리), 차량 1 = B
    eng = _eng_patched(c, layers3, Oracle, visits, first_draws=2 * len(layers3), big=0.4)
    out = eng.run()
    assert out["n_late_T3"] == 0
    assert eng.tf[1, 2] == pytest.approx(100.0 + eng.radio[2], abs=1e-6)      # B
    assert eng.tf[0, 2] == pytest.approx(100.5 + eng.radio[2], abs=1e-6)      # C
    assert not any(r.force for r in eng.rsus)            # critic 3차 경미-3: 미리 뽑은 지연이 남지 않는다


def test_oracle_join_without_request_when_push_suffices(cfg0, layers3, monkeypatch):
    """critic 3차 경미-2 (a): C가 100 s부터 구독 중이고 B는 계층 3 발행 0.5 s 뒤에 들어온다. B의 시작 때 구독 push가
    그 판(g_own)을 tau 전에 가져오므로 _own_request는 보내지 않는다(False). 늦음 0, 남은 투시 지연 없음."""
    from net.rsu import RsuBroker
    c = _sto_cfg(cfg0, "exp", 0.005)
    probe, _ = _eng(c, layers3, PullOnly, ((100.0, 101.0),))
    p = [x for x in probe.rsus[0].pubs(0, 2) if x > 129.0][0]
    visits = ((100.0, 160.0), (p + 0.5, 160.0))
    calls = []
    orig = RsuBroker._own_request

    def rec(self, tid, li, t, f):
        n0 = self.eng.book.sig_layer["PullReq"][li]
        r = orig(self, tid, li, t, f)
        calls.append((tid, li, t, r, self.eng.book.sig_layer["PullReq"][li] - n0))
        return r
    monkeypatch.setattr(RsuBroker, "_own_request", rec)
    eng, out = _eng(c, layers3, Oracle, visits)
    c3 = [x for x in calls if x[1] == 2]
    assert c3 and all(not r and dn == 0 for _, _, _, r, dn in c3)
    assert out["n_late_T3"] == 0 and not any(r.force for r in eng.rsus)


def test_oracle_join_case_reproducible(cfg0, layers3):
    """critic 3차 경미-2 (b): force 큐와 _own_request를 타는 사례(구독 합침)를 같은 seed로 두 번 돌리면 결과가 같다."""
    c = _sto_cfg(cfg0, "sgamma", 0.002, 0.5)
    visits = tuple((100.0 + 0.3 * i, 160.0) for i in range(8))     # 0.3 s 간격: 진행 중 요청과 구독에 겹친다
    a = _eng(c, layers3, Oracle, visits)[1]
    b = _eng(c, layers3, Oracle, visits)[1]
    assert a == b


def test_oraclepull_bypass_inflight_reply(cfg0, layers3):
    """critic 2차 중요-3(우회 경로): 진행 중 pull의 답이 tau 뒤에 닿으면 OraclePull은 합치지 않고 미리 뽑은 지연으로
    PullReq를 따로 보낸다. 답은 tau - 1 us에 닿고, pending은 두 답 중 늦은 쪽으로 남는다."""
    c = _sto_cfg(cfg0, "exp", 0.005)
    pred = _pred()
    ze = synthetic_ze(n_steps=900, visits=((300.0, 360.0),))
    eng = Engine(c, layers3, ze, OraclePull(c, layers3, eps=None, knob=None, predictor=pred,
                                            rng=np.random.default_rng(0)), pred, 3, stats=fake_stats())
    rsu = eng.rsus[0]
    tp = rsu.topics[0, 2]
    t, tau = 100.0, 100.02
    tp.pending = 105.0                                    # 다른 요청의 답이 105 s에 닿는 중
    rsu.force[0, 2, t] = [(0.009, 0.011 - 1e-6, tau)]
    n0 = eng.book.sig_layer["PullReq"][2]
    rsu.prefetch(0, 2, t, tau)
    assert eng.book.sig_layer["PullReq"][2] == n0 + 1
    assert tp.pull_t and tp.pull_t[0] == pytest.approx(t + 0.02 - 1e-6, abs=1e-12)
    assert tp.pending == 105.0 and (0, 2, t) not in rsu.force
    # 진행 중 답이 tau 전에 닿고 자기 요청이 받을 판(서버 t + du의 최신 판)을 싣고 오면 합친다(보내지 않는다)
    pl = rsu.plist(1, 2)
    g_own = max(p for p in pl if p <= t + 0.009)
    g_old = max(p for p in pl if p < g_own)
    for gen, sent in ((g_own, False), (g_old, True)):     # 판의 신선도 검사(critic 2차 중요-2 근거 2)
        tp2 = rsu.topics[1, 2]
        tp2.pull_t, tp2.pull_g, tp2.pending = [100.01], [gen], 100.01
        rsu.force[1, 2, t] = [(0.009, 0.011 - 1e-6, tau)]
        n1 = eng.book.sig_layer["PullReq"][2]
        rsu.prefetch(1, 2, t, tau)
        assert eng.book.sig_layer["PullReq"][2] == n1 + int(sent), gen
        assert (1, 2, t) not in rsu.force
    assert tp2.pull_g[-1] == g_own


def test_sto_copy_gen_matches_timeline(cfg0, layers3):
    """critic 2차 중요-3: 확률 지연 실행 뒤 임의 시각 200개에서 copy_gen이 forward(무선 0) 시간표의 t 이하 마지막 판과
    같고, first_change_after(t, inf)가 t 뒤 첫 증가 시각과 같다(구독 구간과 pull 답이 섞인 EarlySub, PullOnly)."""
    from policy.baselines import EarlySub
    c = _sto_cfg(cfg0, "sgamma", 0.002, 0.5)
    visits = tuple((100.0 + 23.7 * i, 140.0 + 23.7 * i) for i in range(12))
    rng = np.random.default_rng(1)
    # critic 3차 경미-2 (c): _own_request가 시간표 중간에 답을 끼워 넣는 오라클도 대조한다
    for cls in (EarlySub, PullOnly, Oracle, OraclePull):
        eng, _ = _eng(c, layers3, cls, visits)
        rsu = eng.rsus[0]
        for (tid, li), tp in rsu.topics.items():
            tl_t, tl_g = rsu.forward(tid, li, 0.0)
            if len(tl_t) < 2:
                continue
            for t in rng.uniform(tl_t[0] - 1.0, tl_t[-1] + 1.0, 200):
                k = int(np.searchsorted(tl_t, t, side="right")) - 1
                want = tl_g[k] if k >= 0 else -np.inf
                assert rsu.copy_gen(tid, li, t) == want
                ch = rsu.first_change_after(tid, li, t, np.inf)
                if k == len(tl_t) - 1:          # 더 바뀌지 않으면 inf(또는 None)
                    assert ch is None or ch == np.inf
                else:
                    assert ch == pytest.approx(tl_t[k + 1], abs=1e-12)


@pytest.mark.parametrize("dist", ["fixed", "sgamma"])
def test_exempt_pstar_matches_bruteforce(cfg0, layers3, dist):
    """critic 2차 중요-3: 제외 판정의 p*(진입까지 RSU에 닿을 수 있었던 최신 판)를 손 계산과 대조한다.
    고정 지연: 발행 <= t_in - d_b인 마지막 판. 확률 지연: 실현 push 도착(FIFO 누적 최댓값) <= t_in인 마지막 판."""
    c = cfg0 if dist == "fixed" else _sto_cfg(cfg0, dist, 0.002, 0.5)
    eng, _ = _eng(c, layers3, PullOnly, ((100.0, 160.0),))
    rsu = eng.rsus[0]
    pubs = rsu.pubs(0, 2)
    t_in = np.linspace(pubs[0] - 0.5, pubs[min(len(pubs) - 1, 400)], 997)
    got = eng.p_star(rsu, 0, 2, pubs, t_in)
    if dist == "fixed":
        arr = pubs + 0.010
    else:
        d = np.random.default_rng([3, 20261216, 2, 0, 0, 2])
        arr = np.maximum.accumulate(pubs + 0.002 + d.gamma(0.5, 0.008 / 0.5, len(pubs)))
    want = np.array([pubs[arr <= x].max() if (arr <= x).any() else -np.inf for x in t_in]) if dist != "fixed" else \
        np.array([pubs[pubs <= x - 0.010].max() if (pubs <= x - 0.010).any() else -np.inf for x in t_in])
    assert np.array_equal(got, want)


def test_sto_run_reproducible(cfg0, layers3):
    """critic 2차 중요-3: 같은 seed, 같은 방안의 확률 지연 실행은 결과 dict가 같다."""
    c = _sto_cfg(cfg0, "sgamma", 0.002, 0.5)
    visits = tuple((100.0 + 37.3 * i, 101.0 + 37.3 * i) for i in range(6))
    for cls in (PullOnly, Oracle, OraclePull):
        a = _eng(c, layers3, cls, visits)[1]
        b = _eng(c, layers3, cls, visits)[1]
        assert a == b, cls.name


def test_extra_pct_adds_columns_only(cfg0, layers3):
    """고정 지연에서 extra_pct는 열만 더하고 기존 열 값은 같다."""
    pred = _pred()
    outs = []
    for flag in (False, True):
        ze = synthetic_ze(visits=((100.0, 160.0),))
        pol = PullKeepE(cfg0, layers3, eps=0.01, knob=None, predictor=pred, rng=np.random.default_rng(0))
        eng = Engine(cfg0, layers3, ze, pol, pred, 3, stats=fake_stats())
        eng.extra_pct = flag
        outs.append(eng.run())
    a, b = outs
    assert {k: b[k] for k in a} == a
    assert {k for k in b if k not in a} == {f"first_{s}_ms_{n}" for s in ("p50", "p99", "p99.9", "max")
                                             for n in ("T4", "T3", "T2", "T1")} | {"bh_dist"}


def test_var_tag_and_cli(cfg):
    c = copy.deepcopy(cfg)
    assert run.var_tag(c) == ""
    c.backhaul.update({"dist": "sgamma", "base_s": 0.002, "shape": 0.5})
    assert run.var_tag(c) == "__bhsgamma_b2_k0.5"
    c.backhaul.update({"dist": "exp", "base_s": 0.005})
    assert run.var_tag(c) == "__bhexp_b5"


def test_fixed_identity_real_vs_runs_v5(cfg):
    """실제 궤적(d2.5_v50 s11, l32) PullOnly: 고친 코드의 고정 지연 결과가 runs_v5 행과 같다."""
    real_files_or_skip(cfg)
    row_f = run.DATA / "runs_v5" / f"{REAL_ENV}__PullOnly__none__s{REAL_EVAL_SEED}" / "row.csv"
    if not row_f.exists():
        pytest.skip("runs_v5 row 없음")
    with open(row_f, encoding="utf-8") as fh:
        ref = next(csv.DictReader(fh))
    c = cfg.with_scope("l32")
    res = run.simulate(c, REAL_ENV, REAL_EVAL_SEED, "PullOnly")
    for k in ("bh32_bytes", "n_late_T3", "n_late_T2", "n_first_T3", "first_ms_T3", "first_p95_ms_T3",
              "sig_PullReq_T3", "viol_T2", "n_events"):
        assert float(res[k]) == pytest.approx(float(ref[k]), rel=1e-12, abs=1e-12), k
