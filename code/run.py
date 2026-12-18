"""L0 run.py: 실험 실행(작업 단위, 재개, status.json).

단계: extract(구역 사건) -> predictor(fit seed 오차 분포) -> calib(StatBound c_a, ReA, RSUC 배율) -> units.
작업 단위 = (환경, 방안, eps 또는 none, seed). 기본은 재개 모드(DONE이 있는 단위는 건너뜀).
  uv run python code/run.py --envs d2.5_v50,d50_v50 --seeds 11 --eps 0.01 --workers 2
  uv run python code/run.py --fresh      # data/runs를 backup/로 옮기고 처음부터
"""
import os

# CPU 분담(P1 ReSwipe와 공유): 수치 라이브러리 스레드 1개. numpy를 읽기 전에 두어 작업 프로세스도 물려받는다
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from config import ROOT, load_config  # noqa: E402
from engine import Engine  # noqa: E402
from ldm.cam import load_rates  # noqa: E402
from ldm.layers import layers_from  # noqa: E402
from mobility.extract import extract_zone_events, is_current, load_zone_events  # noqa: E402
from mobility.predictor import ArrivalPredictor, fit_topic_stats, load_topic_stats  # noqa: E402
from policy.baselines import BASELINES, StatBound  # noqa: E402
from policy.proposed import (EarlySubQ, LayeredProxySub, LayeredProxySubC, LayeredProxySubC2,  # noqa: E402
                             LayeredProxySubD, LayeredProxySubDK, LayeredProxySubDKHold, LayeredProxySubDKMean,
                             LayeredProxySubDMean, LayeredProxySubH, LayeredProxySubHo, LayeredProxySubMean,
                             PullKeepE, PullKeepEHalf, PullKeepEMean, PullKeepEMeanHalf, PullKeepQ, PullQ)
from scenario import DATA, Scenario, list_scenarios, parse_env  # noqa: E402


def lower_priority():
    """현재 프로세스를 Idle(Windows) 또는 nice 17(그 밖)로 낮춘다. 작업 프로세스 시작 때도 부른다.
    Runs share the machine with other jobs, so they yield the CPU."""
    try:
        p = psutil.Process()
        if os.name == "nt":
            # LP1-10 (다, 11-23): PC에서 LAYEREDAOI_PRIO=belownormal, LAYEREDAOI_CPUS=18,19로 P1과 겹치지 않는 코어를 쓴다
            prio = os.environ.get("LAYEREDAOI_PRIO", "idle").lower()
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if prio == "belownormal" else psutil.IDLE_PRIORITY_CLASS)
        else:
            p.nice(17)
        cpus = os.environ.get("LAYEREDAOI_CPUS")
        if cpus:
            p.cpu_affinity([int(c) for c in cpus.split(",") if c.strip()])
    except (psutil.Error, OSError, AttributeError, ValueError):
        pass

METHODS = ["Proposed", "PullOnly", "EarlySub", "RSUC", "ReA", "StatBound", "Oracle"]
EXTRA_METHODS = ["ProposedMean", "ProposedC", "ProposedH", "ProposedHo", "ProposedC2", "ProposedD", "ProposedDMean",
                 "PullQ", "EarlySubQ",   # 아래 둘은 12-10 유지 pull 변형(끝에 더해 기존 방안의 rng 첨자를 지킨다)
                 "ProposedDK", "PullKeepQ",   # G7 ablation, --methods로만 실행(기본 실행과 rng 첨자에 영향 없음)
                 "ProposedDKMean", "ProposedDKHold", "PullKeepE",   # 12-11 DK 기준 ablation(역시 끝에 더한다)
                 "PullKeepEMean",   # 12-14 PullKeepE 기준 평균 시작 ablation(LP1-25 (나))
                 "OraclePull", "PullKeepEHalf", "PullKeepEMeanHalf"]   # 12-16 Round 4(paper_design/20, 끝에 더한다)
EPS_FIXED = ("PullKeepE", "PullKeepEMean", "PullKeepEHalf", "PullKeepEMeanHalf")   # 조절 파일 없이 eps로 수준을 정하는 방안
# 12-16 Round 4 B-3: 1이면 단위 폴더에 늦은 첫 수신 기록(first_late.npz)과 지연 손실 열을 남긴다(기존 열 값은 같다)
FIRST_DUMP = os.environ.get("LAYEREDAOI_FIRST_DUMP", "0") == "1"
# 12-16 확률 백홀 지연 실험: 1이면 첫 수신 지연 p50, p99, p99.9, 최댓값 열을 더한다(기존 열 값은 같다)
EXTRA_PCT = os.environ.get("LAYEREDAOI_EXTRA_PCT", "0") == "1"
CALIB_KNOB = {"StatBound": "statbound_ca", "ReA": "rea_mult", "RSUC": "rsuc_mult", "PullQ": "optuna", "EarlySubQ": "optuna",
              "PullKeepQ": "optuna"}
# 12-08 새 비교 방안의 조절 변수(분위수 수준)는 optuna로 찾는다: (탐색 하한, 상한, 미리 넣는 값의 eps 배율)
OPTUNA_SPACE = {"PullQ": (0.0005, 0.9, 0.5), "EarlySubQ": (0.0005, 0.5, 1.0),
                "PullKeepQ": (0.0005, 0.5, 1.0)}   # 유지 시작 수준 = LAPS의 구독 시작 수준과 같은 뜻(기한 = 1 - 수준)
OPTUNA_TRIALS = int(os.environ.get("LAYEREDAOI_OPTUNA_TRIALS", "16"))
OPTUNA_EPS = 0.01
# 조절 기준: viol(이전: 위반 시간 비율과 총 백홀) | late32(12-08: 계층 3·2 늦은 첫 수신 최댓값과 계층 3·2 백홀)
CALIB_METRIC = os.environ.get("LAYEREDAOI_CALIB_METRIC", "viol")
CALIB_COLS = {"viol": ("viol_all", "bh_bytes"), "late32": ("late32_max", "bh32_bytes")}[CALIB_METRIC]
RUNS = Path(os.environ.get("LAYEREDAOI_RUNS", DATA / "runs"))   # 시험에서만 바꾼다
REBUILD_EVERY = 200
CALIB = Path(os.environ.get("LAYEREDAOI_CALIB", DATA / "calib"))   # LP1-07 재실행은 calib_v2(이전 역산을 건너뛰지 않게)
LOGS = ROOT / "etc" / "logs"
# 12-11: 계층 2 PullReq/Notify 되풀이를 고치기 전의 결과 폴더. 고친 코드의 결과가 섞이지 않게 여기에 쓰는 실행을 거부한다.
# 새 실행은 LAYEREDAOI_RUNS = data/runs_v5, LAYEREDAOI_CALIB = data/calib_v5로 한다(etc/scripts/chain_v5.ps1)
FROZEN_DIRS = ("runs_v4", "calib_v4")
SIM_REV = "20261211"      # row.csv의 sim_rev 열: 모의 실험 동작이 바뀐 날짜(되풀이 수정). 이전 결과에는 이 열이 없다


def check_not_frozen():
    bad = [str(p) for p in (RUNS, CALIB) if p.name in FROZEN_DIRS]
    if bad:
        raise SystemExit(f"동결된 폴더에는 쓰지 않는다(12-11 수정 전 결과): {bad}. "
                         "LAYEREDAOI_RUNS, LAYEREDAOI_CALIB을 data/runs_v5, data/calib_v5로 지정한다")
LOG = logging.getLogger("layeredaoi")


# ---------------------------------------------------------------- 공통
def _atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    for i in range(20):  # Windows: 다른 프로세스가 대상 파일을 읽는 중이면 PermissionError(11-16 sens ar2)
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == 19:
                raise
            time.sleep(0.5)


def _mem_mb():
    mi = psutil.Process().memory_info()
    return mi.rss / 2**20, getattr(mi, "peak_wset", mi.rss) / 2**20


def make_policy(method, cfg, layers, eps, knob, predictor, seed):
    rng = np.random.default_rng([int(seed), (METHODS + EXTRA_METHODS).index(method), 99])
    cls = {"Proposed": LayeredProxySub, "ProposedMean": LayeredProxySubMean, "ProposedC": LayeredProxySubC,
           "ProposedH": LayeredProxySubH, "ProposedHo": LayeredProxySubHo, "ProposedC2": LayeredProxySubC2,
           "ProposedD": LayeredProxySubD, "ProposedDMean": LayeredProxySubDMean,
           "PullQ": PullQ, "EarlySubQ": EarlySubQ, "ProposedDK": LayeredProxySubDK, "PullKeepQ": PullKeepQ,
           "ProposedDKMean": LayeredProxySubDKMean, "ProposedDKHold": LayeredProxySubDKHold,
           "PullKeepE": PullKeepE, "PullKeepEMean": PullKeepEMean, "PullKeepEHalf": PullKeepEHalf,
           "PullKeepEMeanHalf": PullKeepEMeanHalf}.get(method) or BASELINES[method]
    return cls(cfg, layers, eps=eps, knob=knob, predictor=predictor, rng=rng)


def predictor_file(env):
    return DATA / "predictor" / f"{env}.npz"


def stats_file(env, cfg=None):
    """stats.from_fit: 토픽별 평균 체류, eps별 평균 앞당김(fit seed). 가정 백홀 지연이 기본과 다르면 따로 둔다."""
    db = None if cfg is None else cfg.db_assumed
    sub_dir = "stats" if db is None or abs(db - 0.010) < 1e-12 else f"stats_db{db:g}"
    return DATA / sub_dir / f"{env}.npz"


def fit_env(cfg, env):
    """학습 환경 어긋남 민감도: 밀도 순서로 fit_shift만큼 옆 환경(같은 제한속도). 끝이면 반대쪽으로 간다."""
    k = int(getattr(cfg, "fit_shift", 0))
    if not k:
        return env
    d, v = parse_env(env)
    ds = sorted({parse_env(p.stem)[0] for p in (DATA / "predictor").glob("d*_v*.npz") if parse_env(p.stem)[1] == v})
    i = ds.index(d)
    j = i + k if 0 <= i + k < len(ds) else i - k
    return f"d{ds[j]:g}_v{v}"


def var_tag(cfg):
    """실행 변형 꼬리표(단위 키, 조절 파일 이름). 기본값이면 빈 문자열."""
    t = ""
    if cfg.report_rate < 1.0:
        t += f"__rr{cfg.report_rate:g}"
    if abs(cfg.backhaul["delay_s"] - 0.010) > 1e-12:
        t += f"__db{cfg.backhaul['delay_s']:g}"
    if "assumed_s" in cfg.backhaul:
        t += f"__dba{cfg.backhaul['assumed_s']:g}"
    if cfg.backhaul.get("dist", "fixed") != "fixed":    # 12-16 확률 백홀 지연(net/backhaul.py)
        b = cfg.backhaul
        t += f"__bh{b['dist']}_b{1000 * b['base_s']:g}" + (f"_k{b['shape']:g}" if b["dist"] == "sgamma" else "")
    if abs(cfg.radio["rate_bps"] - 50e6) > 1:
        t += f"__rate{cfg.radio['rate_bps'] / 1e6:g}M"
    if cfg.fit_shift:
        t += f"__fs{cfg.fit_shift}"
    return t


def cfg_for(cfg, ratio):
    """ratio > 0이면 T3, T4 한도 = ratio x 발행 주기(amax_ratio_sweep 민감도)."""
    return cfg.with_amax_ratio(ratio) if ratio else cfg


DEFAULT_AMAX_LAYERS = ("T3", "T4")


def ratio_tag(ratio, layers=DEFAULT_AMAX_LAYERS):
    """기본(T3, T4 함께)은 기존 이름 __ar{r}을 그대로 쓴다. 다른 계층 집합은 __t3ar{r}처럼 계층 이름을 붙인다."""
    if not ratio:
        return ""
    if tuple(layers) == DEFAULT_AMAX_LAYERS:
        return f"__ar{ratio:g}"
    return "__" + "".join(x.lower() for x in layers) + f"ar{ratio:g}"


def simulate(cfg, env, seed, method, eps=None, knob=None):
    """한 시나리오, 한 방안 실행. 요약 지표 dict."""
    layers = layers_from(cfg)
    ze = load_zone_events(Scenario(cfg.mobility_root, env, seed).zone_file)
    fe = fit_env(cfg, env)
    pred = ArrivalPredictor.load(predictor_file(fe))
    pol = make_policy(method, cfg, layers, eps, knob, pred, seed)
    stats = load_topic_stats(stats_file(fe, cfg))
    t = time.time()
    cam = load_rates(env, seed) if any(L.publish == "cam" for L in layers) else None
    eng = Engine(cfg, layers, ze, pol, pred, seed, stats=stats, cam=cam)
    eng.record_first = FIRST_DUMP
    eng.extra_pct = EXTRA_PCT
    out = eng.run()
    out["wall_s"] = time.time() - t
    out["rss_MB"], out["peak_MB"] = _mem_mb()
    return out


# ---------------------------------------------------------------- 단계 1, 2
def task_extract(args):
    cfg, env, seed = args
    scn = Scenario(cfg.mobility_root, env, seed)
    if scn.zone_file.exists() and is_current(scn.zone_file):
        return env, seed, "skip", 0.0
    t = time.time()
    extract_zone_events(scn.path, scn.zone_file, cfg.rsu["radius_m"],
                        cfg.predictor["speed_window_s"], cfg.predictor["min_hist_s"])
    return env, seed, "ok", time.time() - t


def task_predictor(args):
    cfg, env = args
    f, fs = predictor_file(env), stats_file(env, cfg)
    if f.exists() and fs.exists():
        return env, "skip"
    zes = [load_zone_events(Scenario(cfg.mobility_root, env, s).zone_file) for s in cfg.seeds_fit]
    t_end = min(cfg.sim_s, zes[0]["info"]["n_steps"])
    if f.exists():
        pred = ArrivalPredictor.load(f)
    else:
        pred = ArrivalPredictor.fit_error(zes, cfg.predictor["v_floor_mps"], cfg.predictor["hop_buckets"],
                                          cfg.warmup_s, t_end, out_path=f)
    fs.parent.mkdir(parents=True, exist_ok=True)
    fit_topic_stats(zes, pred, cfg.eps, cfg.db_assumed, cfg.warmup_s, t_end, out_path=fs,
                    until_edge=cfg.demand_until == "edge_exit")
    return env, "ok"


# ---------------------------------------------------------------- 단계 3: 조절 변수 역산
def calib_file(env, method, ratio=0.0, layers=DEFAULT_AMAX_LAYERS):
    return CALIB / f"{env}__{method}{ratio_tag(ratio, layers)}_grid.csv"


def _calib_eval(cfg, env, method, knob, eps=None):
    rs = [simulate(cfg, env, s, method, eps=eps, knob=knob) for s in cfg.calib["seeds"]]
    return {k: float(np.mean([r[k] for r in rs])) for k in ("viol_all", "bh_bytes", "late32_max", "bh32_bytes")}


def calib_optuna(cfg, env, method, ratio):
    """PullQ, EarlySubQ의 분위수 수준을 fit seed에서 optuna(TPE)로 찾는다. eps_sweep 값에 해당하는 수준을 먼저
    넣고(LAPS와 같은 수준), 나머지 시도는 eps = OPTUNA_EPS에서 '늦음 <= eps 중 백홀 최소'를 향한다.
    모든 시도를 격자 파일에 남기므로 eps마다 choose_knob이 그 가운데서 고른다."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    lo, hi, mult = OPTUNA_SPACE[method]
    c_con, c_cost = CALIB_COLS
    rows = []

    def objective(trial):
        q = trial.suggest_float("q", lo, hi, log=True)
        res = _calib_eval(cfg, env, method, q, eps=OPTUNA_EPS)
        rows.append({"env": env, "method": method, "amax_ratio": ratio, "knob": q, "signature": "", **res})
        over = max(0.0, res[c_con] / OPTUNA_EPS - 1.0)
        return res[c_cost] * (1.0 + 10.0 * over)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=20261208))
    for e in cfg.eps:
        study.enqueue_trial({"q": min(max(e * mult, lo), hi)})
    study.optimize(objective, n_trials=max(OPTUNA_TRIALS, len(cfg.eps)))
    return rows


def task_calib(args):
    """fit seed(calib.seeds)에서 격자 값마다 실행해 (조절 변수, 위반율, 백홀)을 저장한다."""
    cfg, env, method, ratio = args
    cfg = cfg_for(cfg, ratio)
    f = calib_file(env, method, ratio, cfg.amax_layers)
    if f.exists():
        return env, method, "skip"
    if CALIB_KNOB[method] == "optuna":
        _write_csv_atomic(f, calib_optuna(cfg, env, method, ratio))
        return env, method, "ok"
    grid = cfg.calib[CALIB_KNOB[method]]
    rows, cache = [], {}
    pred = ArrivalPredictor.load(predictor_file(env))
    layers = layers_from(cfg)
    lam = None
    if method == "StatBound":     # 토픽별 수요율(엔진과 같은 토픽 배치)
        ze = load_zone_events(Scenario(cfg.mobility_root, env, cfg.calib["seeds"][0]).zone_file)
        eng = Engine(cfg, layers, ze, make_policy("PullOnly", cfg, layers, None, None, pred, 0), pred, 0)
        lam = np.array([eng.topic_rate(r, tid) for r, rsu in enumerate(eng.rsus) for tid in range(rsu.n_topics)])
    for knob in grid:
        sig = None
        if method == "StatBound":
            sig = StatBound.signature(StatBound.push_matrix(lam, layers, cfg.ctrl_B, knob))
        if sig is not None and sig in cache:
            res = cache[sig]
        else:
            res = _calib_eval(cfg, env, method, knob)
            if sig is not None:
                cache[sig] = res
        rows.append({"env": env, "method": method, "amax_ratio": ratio, "knob": knob, "signature": sig or "",
                     **res})
    _write_csv_atomic(f, rows)
    return env, method, "ok"


def choose_knob(rows, eps):
    """제약 지표 <= eps 중 백홀이 가장 작은 값. 없으면 제약 지표가 가장 작은 값.
    지표는 CALIB_METRIC(viol: 위반 시간 비율과 총 백홀, late32: 계층 3·2 늦은 첫 수신 최댓값과 계층 3·2 백홀)."""
    c_con, c_cost = CALIB_COLS
    ok = [r for r in rows if float(r[c_con]) <= eps]
    if ok:
        best = min(ok, key=lambda r: (float(r[c_cost]), float(r["knob"])))
    else:
        best = min(rows, key=lambda r: (float(r[c_con]), float(r[c_cost])))
    return float(best["knob"]), float(best[c_con]), bool(ok)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write_csv_atomic(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    keys = list(rows[0].keys()) if rows else []
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def write_calib_summary(cfg, envs, methods):
    """[U4] eps별 선택 결과를 data/calib/<method 키>.csv로 모은다(statbound_ca.csv 등)."""
    for m in methods:
        if m not in CALIB_KNOB:
            continue
        out = []
        for f in sorted(CALIB.glob(f"*__{m}*_grid.csv")):     # 이번 실행 밖의 환경, 한도 비율도 모은다
            env = f.name.split("__")[0]
            rows = read_csv(f)
            ratio = rows[0].get("amax_ratio", 0) if rows else 0
            for eps in cfg.eps:
                k, v, ok = choose_knob(rows, eps)
                out.append({"env": env, "amax_ratio": ratio, "eps": eps, "knob": k, "fit_viol_all": v,
                            "meets_eps": ok})
        if out:
            name = {"StatBound": "statbound_ca", "ReA": "rea_mult", "RSUC": "rsuc_mult"}.get(m, m.lower() + "_q")
            _write_csv_atomic(CALIB / f"{name}.csv", out)


# ---------------------------------------------------------------- 단계 4: 작업 단위
class Unit:
    def __init__(self, env, method, eps, seed, ratio=0.0, layers=DEFAULT_AMAX_LAYERS, tag="", knob_free=False):
        self.env, self.method, self.eps, self.seed, self.ratio = env, method, eps, int(seed), float(ratio)
        self.layers = tuple(layers)
        self.tag = tag                  # 실행 변형 꼬리표(var_tag)
        self.knob_free = knob_free      # True면 조절 파일 없이 기본 수준으로 실행(민감도의 PullQ, EarlySubQ)

    @property
    def key(self):
        e = "none" if self.eps is None else f"{self.eps:g}"
        return f"{self.env}__{self.method}__{e}__s{self.seed}{ratio_tag(self.ratio, self.layers)}{self.tag}"

    @property
    def dir(self):
        return RUNS / self.key

    @property
    def done(self):
        return (self.dir / "DONE").exists()

    def run_one(self, cfg):
        # [U1] 완료 표식이 있으면 건너뛴다
        if self.done:
            return None
        knob = None
        if self.method in CALIB_KNOB and not self.knob_free:
            knob, _, _ = choose_knob(read_csv(calib_file(self.env, self.method, self.ratio, self.layers)), self.eps)
        c = cfg_for(cfg, self.ratio)
        assert tuple(c.amax_layers) == self.layers, "unit layers and cfg.amax_layers differ"
        res = simulate(c, self.env, self.seed, self.method, eps=self.eps, knob=knob)
        late_rec = res.pop("_first_late", None)
        if late_rec is not None:          # B-3 기록(LAYEREDAOI_FIRST_DUMP=1): DONE보다 먼저 쓴다
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self.dir / "first_late.tmp.npz"
            np.savez_compressed(tmp, **late_rec)
            os.replace(tmp, self.dir / "first_late.npz")
        d, v = parse_env(self.env)
        row = {"key": self.key, "env": self.env, "density": d, "speed_kmh": v, "method": self.method,
               "amax_ratio": self.ratio, "amax_layers": ",".join(self.layers) if self.ratio else "",
               "eps": "" if self.eps is None else self.eps, "seed": self.seed,
               "knob": "" if knob is None else knob, "scope": c.scope, "report_rate": c.report_rate,
               "dbh": c.backhaul["delay_s"], "dbh_assumed": c.db_assumed, "radio_rate": c.radio["rate_bps"],
               "fit_shift": c.fit_shift, "calib_metric": CALIB_METRIC, "sim_rev": SIM_REV, **res}
        # [U2] 단위 결과 한 행을 임시 파일 -> os.replace로 쓰고 DONE을 남긴다
        _write_csv_atomic(self.dir / "row.csv", [row])
        _atomic_write_text(self.dir / "DONE", datetime.now().isoformat())
        return row


def task_unit(args):
    cfg, unit = args
    try:
        return unit.key, unit.run_one(cfg), None
    except Exception:
        return unit.key, None, traceback.format_exc()


def build_units(cfg, envs, methods, seeds, eps_list, ratios=(0.0,)):
    layers = tuple(cfg.amax_layers)
    tag = var_tag(cfg)
    kfree = bool(tag)      # 민감도 실행은 조절 방안을 다시 맞추지 않는다(조절 파일은 기본 설정용)
    units = []
    for ratio in ratios:
        for env in envs:
            for m in methods:
                tunable = m in CALIB_KNOB or m.startswith("Proposed") or m in EPS_FIXED
                for e in (eps_list if tunable else [None]):
                    for s in seeds:
                        if kfree and m in ("StatBound", "ReA", "RSUC"):
                            raise ValueError("민감도 실행에는 격자 조절 방안을 넣지 않는다")
                        units.append(Unit(env, m, e, s, ratio, layers, tag, kfree))
    return units


def rebuild_results():
    """단위별 row.csv(DONE 있는 것만)로 results.csv를 다시 만든다(중복, 끊긴 행 제거)."""
    rows = []
    for d in sorted(RUNS.glob("*__*")):
        if (d / "DONE").exists() and (d / "row.csv").exists():
            rows += read_csv(d / "row.csv")
    if rows:
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        tmp = RUNS / "results.csv.tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, RUNS / "results.csv")
    return len(rows)


class Status:
    """[U3] data/runs/status.json: 단계, 진행률, 예상 종료, 최근 지표 몇 개, 오류."""

    def __init__(self, path):
        self.path = path
        self.s = {"stage": "", "done": 0, "total": 0, "started": datetime.now().isoformat(timespec="seconds"),
                  "updated": "", "eta": "", "recent": [], "errors": 0, "last_error": "", "finished": False}
        self.t0 = time.time()

    def update(self, **kw):
        self.s.update(kw)
        self.s["updated"] = datetime.now().isoformat(timespec="seconds")
        _atomic_write_text(self.path, json.dumps(self.s, indent=1, ensure_ascii=False))
        self._write_md(force="stage" in kw or "finished" in kw)

    def _write_md(self, force=False):
        """LAYEREDAOI_STATUS_MD(경로)가 있으면 한두 줄 요약을 60 s마다 쓴다(워크스테이션 sens 실행용)."""
        md = os.environ.get("LAYEREDAOI_STATUS_MD")
        if not md:
            return
        now = time.time()
        if not force and now - getattr(self, "_md_t", 0.0) < 60:
            return
        self._md_t = now
        s = self.s
        _atomic_write_text(md, f"LayeredAoI {os.environ.get('LAYEREDAOI_PHASE', '')}: stage={s['stage']} "
                               f"{s['done']}/{s['total']} eta={s['eta']} errors={s['errors']} "
                               f"finished={s['finished']}\n갱신 {s['updated']} (run.py)\n")

    def stage(self, name, total):
        self.t0 = time.time()
        self.update(stage=name, done=0, total=total, eta="")

    def tick(self, recent=None):
        d = self.s["done"] + 1
        el = time.time() - self.t0
        rem = el / d * (self.s["total"] - d) if d else 0
        rec = self.s["recent"]
        if recent is not None:
            rec = (rec + [recent])[-3:]
        self.update(done=d, eta=datetime.fromtimestamp(time.time() + rem).isoformat(timespec="seconds"),
                    recent=rec)

    def error(self, msg):
        self.update(errors=self.s["errors"] + 1, last_error=msg.strip().splitlines()[-1][:200])


def _pmap(fn, items, workers):
    if workers <= 1:
        for it in items:
            yield fn(it)
    else:
        with Pool(workers, initializer=lower_priority) as pool:
            yield from pool.imap_unordered(fn, items)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", default=None, help="쉼표 목록 또는 all(기본 config envs)")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--seeds", default=None, help="평가 seed(기본 config seeds.eval)")
    ap.add_argument("--eps", default=None, help="eps 목록(기본 config eps_sweep)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--fresh", action="store_true", help="data/runs를 backup/로 옮기고 처음부터")
    ap.add_argument("--amax-ratios", default=None,
                    help="0 = 계층 표 값. 쉼표 목록이면 T3, T4 한도 = 비율 x 주기로 실행. 주면 --phase보다 우선")
    ap.add_argument("--amax-layers", default="T3,T4",
                    help="비율을 적용할 계층(쉼표). 기본 T3,T4. LP1-05의 T3만 바꾸는 감도는 T3")
    ap.add_argument("--phase", default="base", choices=("base", "sens"),
                    help="base = 계층 표 값 기본 실험(먼저), sens = config amax_ratio_sweep 민감도(기본 실험 뒤)")
    ap.add_argument("--scope", default="all", choices=("all", "l32"),
                    help="l32 = 서버 생성 계층(T3, T2)만 갱신 대상(계층 4는 RSU가 CAM으로 직접 만든다고 둠, 12-08)")
    ap.add_argument("--report-rate", type=float, default=1.0, help="경로를 보고하는 차량 비율(민감도)")
    ap.add_argument("--dbh", type=float, default=None, help="백홀 단방향 지연 s(민감도)")
    ap.add_argument("--dbh-assumed", type=float, default=None, help="RSU가 가정하는 백홀 지연 s(실제와 다를 때)")
    ap.add_argument("--radio-rate", type=float, default=None, help="무선 전송률 bps(민감도)")
    ap.add_argument("--bh-dist", default="fixed", choices=("fixed", "exp", "sgamma"),
                    help="12-16 백홀 지연 분포: 기저 + 지수 또는 감마 꼬리(평균 = --dbh 또는 0.010 s)")
    ap.add_argument("--bh-base", type=float, default=0.005, help="확률 백홀 지연의 고정 기저 s")
    ap.add_argument("--bh-shape", type=float, default=0.5, help="sgamma 꼬리의 모양 모수")
    ap.add_argument("--fit-shift", type=int, default=0, help="학습 환경 어긋남: 밀도 순서로 옆 환경의 통계를 쓴다")
    ap.add_argument("--stop-after", default=None, help="extract|predictor|calib (시험용)")
    ap.add_argument("--max-units", type=int, default=None, help="시험용: 이 수만큼 단위를 실행하고 멈춤")
    a = ap.parse_args(argv)
    check_not_frozen()

    lower_priority()                       # 주 프로세스 Idle(Linux nice 17). 작업 프로세스는 Pool initializer로 같게
    cfg = load_config().with_scope(a.scope)
    cfg.report_rate, cfg.fit_shift = float(a.report_rate), int(a.fit_shift)
    if a.dbh is not None:
        cfg.backhaul["delay_s"] = float(a.dbh)
    if a.dbh_assumed is not None:
        cfg.backhaul["assumed_s"] = float(a.dbh_assumed)
    if a.radio_rate is not None:
        cfg.radio["rate_bps"] = float(a.radio_rate)
    if a.bh_dist != "fixed":
        cfg.backhaul.update({"dist": a.bh_dist, "base_s": float(a.bh_base), "shape": float(a.bh_shape)})
    LOGS.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=LOGS / f"run_{datetime.now():%Y%m%d}.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    workers = a.workers or cfg.workers
    envs = list_scenarios(cfg, a.envs)
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else cfg.seeds_eval
    eps_list = [float(e) for e in a.eps.split(",")] if a.eps else cfg.eps
    cfg.amax_layers = tuple(x.strip() for x in a.amax_layers.split(",") if x.strip())
    if a.amax_ratios is not None:
        ratios = [float(x) for x in a.amax_ratios.split(",")]
    else:
        ratios = [0.0] if a.phase == "base" else list(cfg.amax_ratio_sweep)

    if a.fresh and RUNS.exists():
        dst = ROOT / "backup" / f"runs_{datetime.now():%Y%m%d_%H%M%S}"
        shutil.move(str(RUNS), str(dst))
        LOG.info("fresh: moved runs to %s", dst)
    RUNS.mkdir(parents=True, exist_ok=True)
    st = Status(RUNS / "status.json")
    LOG.info("start envs=%d methods=%s seeds=%s eps=%s workers=%d", len(envs), methods, seeds, eps_list, workers)

    # 단계 1: 구역 사건
    need = sorted({(e, s) for e in envs for s in list(cfg.seeds_fit) + list(seeds)})
    st.stage("extract", len(need))
    for env, seed, how, w in _pmap(task_extract, [(cfg, e, s) for e, s in need], workers):
        LOG.info("extract %s s%d %s %.1fs", env, seed, how, w)
        st.tick()
    if a.stop_after == "extract":
        return st.update(finished=True)

    # 단계 2: 예측 오차 분포(fit seed만)
    st.stage("predictor", len(envs))
    for env, how in _pmap(task_predictor, [(cfg, e) for e in envs], workers):
        LOG.info("predictor %s %s", env, how)
        st.tick()
    if a.stop_after == "predictor":
        return st.update(finished=True)

    # 단계 3: 비교 방안 조절 변수 역산(fit seed)
    cal = [(cfg, e, m, ra) for ra in ratios for e in envs for m in methods if m in CALIB_KNOB and not var_tag(cfg)]
    st.stage("calib", len(cal))
    for env, m, how in _pmap(task_calib, cal, workers):
        LOG.info("calib %s %s %s", env, m, how)
        st.tick()
    write_calib_summary(cfg, envs, methods)
    if a.stop_after == "calib":
        return st.update(finished=True)

    # 단계 4: 작업 단위
    n_prev = rebuild_results()
    units = [u for u in build_units(cfg, envs, methods, seeds, eps_list, ratios) if not u.done]
    if a.max_units is not None:
        units = units[:a.max_units]
    st.stage("units", len(units))
    LOG.info("units todo=%d (results rows before=%d)", len(units), n_prev)
    # 결과 정본은 단위별 row.csv + DONE이다. results.csv는 방안마다 열 집합이 달라 이어 쓰지 않고
    # REBUILD_EVERY 단위마다와 끝에 row.csv로 다시 만든다(임시 파일 -> os.replace, critic C-2).
    # 진행 중 빠른 확인용으로 results_partial.jsonl에 한 행씩 덧붙인다(재시작 뒤 중복 가능, 집계에 쓰지 않음).
    part_path = RUNS / "results_partial.jsonl"
    n_new = 0
    for key, row, err in _pmap(task_unit, [(cfg, u) for u in units], workers):
        if err:
            LOG.error("unit %s failed\n%s", key, err)
            st.error(f"{key}: {err}")
            continue
        if row is not None:
            with open(part_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, default=str) + "\n")
                fh.flush()
            n_new += 1
            if n_new % REBUILD_EVERY == 0:
                rebuild_results()
            LOG.info("unit %s viol=%.4f bh=%.3e wall=%.1fs", key, row["viol_all"], row["bh_bytes"], row["wall_s"])
            st.tick({"key": key, "viol_all": round(row["viol_all"], 5), "bh_MB": round(row["bh_bytes"] / 1e6, 2),
                     "wall_s": round(row["wall_s"], 1)})
    rebuild_results()
    st.update(finished=True)


if __name__ == "__main__":
    sys.exit(main())
