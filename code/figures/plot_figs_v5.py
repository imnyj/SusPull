"""v5 결과의 논문 그림을 그린다(Elsevier Vehicular Communications 원고용).
실행: .venv/Scripts/python.exe code/figures/plot_figs_v5.py [그림 이름 ...]
입력(읽기 전용): data/summary/v5_summary.csv, v5_by_env.csv, v5_pairs_vs_laps.csv,
  data/summary/r4_v5fmt/v5_summary.csv(12-18: Round 4 runs_r4를 같은 스크립트로 요약한 표. Oracle-pull 행만 더한다)
출력: visualizer/<이름>.pdf, visualizer/<이름>.png(300 dpi), 덮어쓰기.

방안의 표시 이름, 데이터 키, 색, 표지, 순서는 visualizer/config.md의 '모델 배정' 표를 실행할 때 읽어서 쓴다
(이 파일에 값을 따로 적지 않는다). 그래프 제목은 넣지 않는다. 수치는 CSV에서만 읽고, 기대한 행이 없으면
오류를 내거나 그 방안을 건너뛰고 SKIP 줄을 출력한다. 그림마다 CHECK 줄로 대표 값을 출력해 CSV와 대조한다.

기본 설정 값(민감도 그림의 base 위치)은 프로젝트 config.md에서 확인했다: 경로 보고 비율 1.0(code/config.py
report_rate), 백홀 지연 10 ms(backhaul.delay_s), 무선 전송률 50 Mb/s(radio.rate_bps), 학습 환경 어긋남 0
(fit_shift), 계층 3의 한도 대 주기 비율 3(a_max_s 3.0 / period_s 1.0)."""
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # 창을 띄우지 않는다
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SUM = ROOT / "data" / "summary"
OUT = ROOT / "visualizer"
CONFIG = OUT / "config.md"

FS = 8
W1, W2 = 3.5, 7.16   # 2단 논문의 1단 폭, 2단 폭(inch)
plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "legend.fontsize": FS - 1, "xtick.labelsize": FS - 1,
                     "ytick.labelsize": FS - 1, "font.family": "serif", "pdf.fonttype": 42, "axes.grid": True,
                     "grid.alpha": 0.3, "grid.linewidth": 0.5, "hatch.linewidth": 0.6, "axes.axisbelow": True})

EPS_ALL = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]
EPS0 = 0.01
# 로그 축에서 0을 그릴 자리. 0이 아닌 가장 작은 값(약 9e-8, 1건)보다 한 자리 아래에 두고 눈금 이름을 "0"으로 바꾼다
FLOOR = 1e-8
# 계층 3·2 백홀의 구성 색. 제어 메시지는 config.md의 '계층 색'(#70AD47)을 따른다. 계층 3·2를 합친 Data와
# RouteReport·PredUpdate에는 config.md에 정한 색이 없어 색 표의 8번(#3399FF)과 2번(#ED7D31)을 골랐다(판단 사항)
PART = [("bh32_data_GB", "Data", "#3399FF", ""), ("bh32_ctrl_GB", "Control", "#70AD47", "..."),
        ("bh32_route_GB", "RouteReport and PredUpdate", "#ED7D31", "///")]


def load_config():
    """config.md의 '모델 배정' 표를 읽는다. 반환: 순서대로의 표시 이름 목록, 이름 -> (데이터 키, 색, 표지)."""
    order, spec = [], {}
    for line in CONFIG.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*\d+\s*\|\s*(#[0-9A-Fa-f]{6})\s*\|\s*(\S+)\s*\|", line)
        if m:
            order.append(m.group(2))
            spec[m.group(2)] = (m.group(3), m.group(4), m.group(5))
    if len(order) < 14 or "SusPull" not in spec or "Oracle-pull" not in spec:
        raise RuntimeError(f"config.md의 모델 배정 표를 읽지 못했다: {order}")
    return order, spec


ORDER, SPEC = load_config()
KEY = {m: SPEC[m][0] for m in ORDER}
COLOR = {m: SPEC[m][1] for m in ORDER}
MARK = {m: SPEC[m][2] for m in ORDER}

_need = ["variant", "method", "code_name", "eps", "bh32_GB", "bh32_data_GB", "bh32_ctrl_GB", "bh32_route_GB",
         "latec_T3", "latec_lo_T3", "latec_hi_T3", "latec_T2", "latec_lo_T2", "latec_hi_T2", "n_env_over_eps"]
S = pd.read_csv(SUM / "v5_summary.csv")
# 12-18 R6: Oracle-pull(data/runs_r4)의 기본 변형 행을 더한다. runs_v5에는 이 방안이 없다
_R4 = pd.read_csv(SUM / "r4_v5fmt" / "v5_summary.csv")
_R4 = _R4[(_R4.variant == "base") & (_R4.code_name == "OraclePull")]
if len(_R4) != 1 or (S.code_name == "OraclePull").any():
    raise RuntimeError(f"Oracle-pull 행이 하나가 아니거나 v5_summary.csv와 겹친다: {len(_R4)}")
S = pd.concat([S, _R4], ignore_index=True)
_miss = [c for c in _need if c not in S.columns]
if _miss:
    raise RuntimeError(f"v5_summary.csv에 열이 없다: {_miss}")


def rows(method, variant="base"):
    """방안(표시 이름)의 행. 데이터 키(code_name)로 고른다. 없으면 빈 표."""
    return S[(S.variant == variant) & (S.code_name == KEY[method])]


def row(method, eps=EPS0, variant="base"):
    """방안의 한 행. 조절하지 않는 기준선은 eps가 NaN인 행 하나뿐이므로 그 행을 돌려준다. 없으면 None."""
    g = rows(method, variant)
    if g.empty:
        return None
    if g.eps.isna().all():
        if len(g) != 1:
            raise RuntimeError(f"{method}/{variant}: eps 없는 행이 {len(g)}개")
        return g.iloc[0]
    h = g[np.isclose(g.eps, eps)]
    if len(h) != 1:
        return None
    return h.iloc[0]


def curve(method):
    """기본 설정에서 ε 여섯 값의 행. eps가 NaN인 기준선은 같은 행을 여섯 번 되풀이한다(ε에 따라 달라지지 않음)."""
    g = rows(method)
    if g.empty:
        return None
    if g.eps.isna().all():
        g = pd.concat([g.iloc[[0]]] * len(EPS_ALL), ignore_index=True)
        g["eps"] = EPS_ALL
        return g
    g = g.sort_values("eps").reset_index(drop=True)
    if not np.allclose(g.eps, EPS_ALL):
        raise RuntimeError(f"{method}: 기대한 ε {EPS_ALL}와 다르다: {g.eps.tolist()}")
    return g


def skip(fig, method, why):
    print(f"SKIP {fig}: {method} ({why})")


def clip0(v):
    return np.maximum(np.asarray(v, float), FLOOR)


def log_floor_axis(ax, top):
    """0을 FLOOR 자리에 그리는 로그 y축. FLOOR의 눈금 이름은 0이다."""
    ax.set_yscale("log")
    ax.set_ylim(FLOOR / 2.5, top)
    ticks = [FLOOR] + [10.0 ** k for k in range(-7, 1) if 10.0 ** k <= top]
    ax.set_yticks(ticks, ["0"] + [f"$10^{{{int(round(np.log10(t)))}}}$" for t in ticks[1:]])
    ax.minorticks_off()


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", name)


def fig_late():
    """방안별 계층 3(a), 계층 2(b)의 늦은 첫 수신 비율 대 목표 ε. 오차 막대는 Wilson 95% 구간(latec_lo/hi).
    값이 0인 점(EarlySub, 계층 2의 SusPull과 StatBound 등)은 FLOOR에 그리고 눈금 이름을 0으로 둔다.
    값이 0인 점의 Wilson 구간(상한 3.6e-7)은 그리지 않는다.
    PullOnly와 EarlySub는 ε로 조절하지 않으므로(eps NaN) 같은 값을 여섯 ε에 되풀이해 수평선으로 그린다.
    RSUC와 ReA는 뺀다: ReA는 계층 3이 0.711, 계층 2가 0.099로 다른 방안보다 두 자리 이상 크고 ε에 반응하지 않으며,
    RSUC는 계층 3이 0이라 EarlySub와 겹치고 계층 2가 0.024로 축 위쪽을 벗어난다. 둘 다 본문 문장으로 쓴다."""
    ms = ["SusPull", "PullOnly", "EarlySub", "StatBound", "PullQ", "PullKeepQ", "EarlySubQ", "Oracle-pull"]
    ms = [m for m in ORDER if m in ms]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.7), sharey=True)
    # 겹치는 방안은 아래 것을 크게, 위 것을 작게 그린다(계층 3: PullOnly = StatBound, 0: EarlySub 등)
    size = {"PullOnly": 6.5, "EarlySub": 6.5, "StatBound": 3.2, "SusPull": 4.5}
    zo = {"PullOnly": 2, "EarlySub": 2, "StatBound": 6, "SusPull": 5}
    for ax, L, lab in ((axs[0], "T3", "(a) Target $\\epsilon$, Layer 3"), (axs[1], "T2", "(b) Target $\\epsilon$, Layer 2")):
        ax.plot(EPS_ALL, EPS_ALL, ls="--", color="k", lw=0.9, label="Target ($y=\\epsilon$)", zorder=1)
        for m in ms:
            g = curve(m)
            if g is None:
                skip("fig_late", m, "행 없음")
                continue
            y = clip0(g[f"latec_{L}"])
            lo, hi = clip0(g[f"latec_lo_{L}"]), clip0(g[f"latec_hi_{L}"])
            # 값이 0인 점에는 구간을 그리지 않는다(0건의 Wilson 상한 3.6e-7이 SusPull의 점을 가린다)
            up = np.where(g[f"latec_{L}"].to_numpy() > 0, np.maximum(hi - y, 0), 0.0)
            ax.errorbar(g.eps, y, yerr=[np.maximum(y - lo, 0), up], marker=MARK[m], color=COLOR[m],
                        label=m, ms=size.get(m, 4), lw=1, mec="0.25" if m in ("PullOnly", "EarlySub") else COLOR[m],
                        mew=0.5, capsize=1.5, elinewidth=0.6, zorder=zo.get(m, 3))
        ax.set_xscale("log")
        ax.set_xticks(EPS_ALL, [f"{e:g}" for e in EPS_ALL])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel(lab)
        log_floor_axis(ax, 0.4)
    axs[0].set_ylabel("Late first receipt ratio")
    h, l = axs[0].get_legend_handles_labels()
    h, l = h[1:] + h[:1], l[1:] + l[:1]
    fig.subplots_adjust(top=0.83, wspace=0.06)
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.835), ncol=5, frameon=False, handletextpad=0.3,
               columnspacing=0.9)
    save(fig, "fig_late")
    print("CHECK fig_late: PullOnly T3 = %.3f%%, SusPull T3(eps 0.01) = %.5f%%, PullQ T3(eps 0.01) = %.3f%%, "
          "Oracle-pull T3/T2 = %.3g/%.3g" % (
              100 * row("PullOnly").latec_T3, 100 * row("SusPull").latec_T3, 100 * row("PullQ").latec_T3,
              row("Oracle-pull").latec_T3, row("Oracle-pull").latec_T2))


def fig_tradeoff():
    """x = 계층 3·2 백홀(GB), y = 계층 3의 늦은 첫 수신(로그). 방안마다 ε 0.001 -> 0.1의 점을 선으로 잇고
    ε 0.01의 점을 크게(검은 테두리) 그린다. x축을 둘로 끊는다: 왼쪽 125~151 GB(pull 계열), 오른쪽 287.5~301 GB
    (EarlySub, EarlySubQ, Oracle). 0은 FLOOR에 그린다(EarlySub). ReA(83.6 GB, 0.71)와 RSUC(722 GB)는 축 범위
    밖이라 그리지 않고 값을 그림 안의 주석으로 적는다. SusPull-mean은 표 III의 대상이라 넣지 않는다."""
    ms = ["SusPull", "PullOnly", "EarlySub", "StatBound", "Oracle", "PullQ", "PullKeepQ", "EarlySubQ",
          "SusPull-sel", "SusPull-sel-sub", "Oracle-pull"]
    ms = [m for m in ORDER if m in ms]
    xl, xr = (125.0, 151.0), (287.5, 301.0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.7), sharey=True,
                               gridspec_kw={"width_ratios": [xl[1] - xl[0], (xr[1] - xr[0]) * 1.1], "wspace": 0.04})
    hs = []
    for m in ms:
        g = rows(m)
        if g.empty:
            skip("fig_tradeoff", m, "행 없음")
            continue
        g = g.sort_values("eps")
        x, y = g.bh32_GB.to_numpy(), clip0(g.latec_T3)
        if not all(xl[0] <= v <= xl[1] or xr[0] <= v <= xr[1] for v in x):
            raise RuntimeError(f"{m}: 백홀 {x}가 두 축 범위 밖에 있다")
        big = 6.5 if m in ("PullOnly", "EarlySub") else 5.5    # Oracle-pull은 PullOnly와 x가 같아(0.005 GB 차) y로만 갈린다
        for ax in (a, b):
            ax.plot(x, y, marker=MARK[m], color=COLOR[m], ms=2.8, lw=0.9, zorder=3)
            r0 = g if g.eps.isna().all() else g[np.isclose(g.eps, EPS0)]
            ax.plot(r0.bh32_GB, clip0(r0.latec_T3), marker=MARK[m], color=COLOR[m], ms=big, mec="k", mew=0.6,
                    ls="none", zorder=5 if m == "SusPull" else 4)
        hs.append(Line2D([], [], marker=MARK[m], color=COLOR[m], ms=5, mec="k", mew=0.6, lw=0.9, label=m))
    a.set_xlim(*xl)
    b.set_xlim(*xr)
    log_floor_axis(a, 0.06)
    a.set_ylabel("Layer 3 late first receipt ratio")
    b.set_xticks([290, 295, 300])
    a.spines["right"].set_visible(False)
    b.spines["left"].set_visible(False)
    b.tick_params(axis="y", which="both", left=False)
    kw = dict(marker=[(-1, -1.6), (1, 1.6)], markersize=6, ls="none", color="k", mec="k", mew=0.8, clip_on=False)
    a.plot([1, 1], [0, 1], transform=a.transAxes, **kw)
    b.plot([0, 0], [0, 1], transform=b.transAxes, **kw)
    fig.supxlabel("Backhaul traffic of Layers 3 and 2 (GB)", fontsize=FS, y=-0.03)
    off = []
    for m in ("ReA", "RSUC"):
        r = row(m)
        if r is not None:
            off.append(f"{m} ({r.bh32_GB:.1f} GB, {r.latec_T3:.2g})")
    note = "Large marker: $\\epsilon=0.01$\nCurves: $\\epsilon$ from 0.001 to 0.1"
    if off:
        note += "\nOff scale: " + ",\n".join(off)
    a.text(0.985, 0.17, note, transform=a.transAxes, ha="right", va="bottom", fontsize=FS - 2, color="0.25",
           linespacing=1.35)
    fig.subplots_adjust(top=0.83)
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.835), ncol=6, frameon=False,
               handletextpad=0.3, columnspacing=1.0)
    save(fig, "fig_tradeoff")
    print("CHECK fig_tradeoff: SusPull(eps 0.01) = %.2f GB, %.5f%%; PullOnly = %.2f GB, %.3f%%; EarlySub = %.2f GB; "
          "Oracle-pull = %.3f GB, %.3g" % (
              row("SusPull").bh32_GB, 100 * row("SusPull").latec_T3, row("PullOnly").bh32_GB,
              100 * row("PullOnly").latec_T3, row("EarlySub").bh32_GB, row("Oracle-pull").bh32_GB,
              row("Oracle-pull").latec_T3))


def fig_breakdown():
    """ε 0.01에서 방안별 계층 3·2 백홀의 구성. (a) Data, 제어, RouteReport·PredUpdate의 누적 막대,
    (b) Data를 뺀 제어와 RouteReport·PredUpdate만(전체 눈금에서는 2~8 GB가 읽히지 않아 따로 그린다).
    RSUC는 722 GB로 다른 방안(84~299 GB)의 두 배를 넘어 뺀다. ablation 변형(11~13번)은 표 III의 대상이라 뺀다.
    세 구성의 합이 bh32_GB와 다르면 오류를 낸다."""
    cand = [m for m in ORDER[:10] if m != "RSUC"] + ["Oracle-pull"]     # 12-18 R6: Oracle-pull을 끝에 더한다
    ms, rs = [], []
    for m in cand:
        r = row(m)
        if r is None:
            skip("fig_breakdown", m, "ε 0.01 행 없음")
            continue
        tot = sum(r[c] for c, *_ in PART)
        if abs(tot - r.bh32_GB) > 1e-3 * r.bh32_GB:
            raise RuntimeError(f"{m}: 구성의 합 {tot:.3f}이 bh32_GB {r.bh32_GB:.3f}와 다르다")
        ms.append(m)
        rs.append(r)
    x = np.arange(len(ms))
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.35))
    for ax, parts in ((axs[0], PART), (axs[1], PART[1:])):
        bot = np.zeros(len(ms))
        for c, lab, col, hatch in parts:
            v = np.array([r[c] for r in rs])
            ax.bar(x, v, bottom=bot, color=col, hatch=hatch, edgecolor="0.25", lw=0.4, width=0.62)
            bot += v
        ax.set_xticks(x, ms, rotation=35, ha="right", rotation_mode="anchor")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, bot.max() * 1.08)
    axs[0].set_ylabel("Backhaul traffic (GB)")
    axs[1].set_ylabel("Control traffic (GB)")
    for ax, t in zip(axs, "ab"):
        ax.text(0.5, -0.38, f"({t})", transform=ax.transAxes, ha="center")
    hs = [Patch(facecolor=col, hatch=hatch, edgecolor="0.25", lw=0.4, label=lab) for _, lab, col, hatch in PART]
    fig.subplots_adjust(top=0.88, wspace=0.24)
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.885), ncol=3, frameon=False,
               handletextpad=0.4, columnspacing=1.4)
    save(fig, "fig_breakdown")
    s, e, p = row("SusPull"), row("EarlySub"), row("PullOnly")
    o = row("Oracle-pull")
    print("CHECK fig_breakdown: SusPull Data/ctrl/route = %.2f/%.2f/%.2f GB, EarlySub Data = %.2f GB, PullOnly ctrl = %.2f GB, "
          "Oracle-pull Data/ctrl/route = %.2f/%.2f/%.2f GB"
          % (s.bh32_data_GB, s.bh32_ctrl_GB, s.bh32_route_GB, e.bh32_data_GB, p.bh32_ctrl_GB,
             o.bh32_data_GB, o.bh32_ctrl_GB, o.bh32_route_GB))


def fig_heatmap():
    """밀도 × 제한 속도 격자(환경 98개)에서 ε 0.01의 계층 3 늦은 첫 수신 비율(%). (a) SusPull, (b) SusPull-mean.
    두 판은 같은 로그 색 눈금을 쓴다. 값이 0인 칸은 색 눈금 밖의 흰색으로 따로 칠한다(로그 눈금에 0이 없다).
    계층 3이나 계층 2의 늦은 첫 수신이 ε를 넘은 환경(18번 문서 9-5절의 초과 환경 정의)은 굵은 검은 테두리로
    표시하고 그 칸에만 계층 3의 값(%)을 적는다. 색 막대에는 목표 ε(1%)의 자리에 검은 선을 긋는다.
    넘은 환경의 수가 v5_summary.csv의 n_env_over_eps와 다르면 오류를 낸다."""
    from matplotlib.colors import LogNorm
    E = pd.read_csv(SUM / "v5_by_env.csv")
    need = ["method", "eps", "env", "density", "speed_kmh", "latec_T3", "latec_T2"]
    miss = [c for c in need if c not in E.columns]
    if miss:
        raise RuntimeError(f"v5_by_env.csv에 열이 없다: {miss}")
    ms = ["SusPull", "SusPull-mean"]
    V, O, D = {}, {}, {}
    for m in ms:
        d = E[(E.method == m) & np.isclose(E.eps, EPS0)].set_index("env")
        if len(d) == 0:
            raise RuntimeError(f"{m}: ε {EPS0}의 환경 행이 없다")
        d = d[["density", "speed_kmh", "latec_T3", "latec_T2"]].copy()
        d["over"] = (d.latec_T3 > EPS0) | (d.latec_T2 > EPS0)
        r = row(m)
        if r is None:
            raise RuntimeError(f"{m}: v5_summary.csv에 ε {EPS0} 행이 없다")
        if int(d.over.sum()) != int(r.n_env_over_eps):
            raise RuntimeError(f"{m}: 초과 환경 수가 다르다: by_env {int(d.over.sum())}, summary {int(r.n_env_over_eps)}")
        p = d.pivot(index="density", columns="speed_kmh", values="latec_T3")
        if p.isna().any().any():
            raise RuntimeError(f"{m}: 밀도 × 속도 격자에 빈 칸이 있다")
        V[m], O[m], D[m] = 100 * p, d.pivot(index="density", columns="speed_kmh", values="over").to_numpy(), d
    if not (V[ms[0]].index.equals(V[ms[1]].index) and V[ms[0]].columns.equals(V[ms[1]].columns)):
        raise RuntimeError("두 방안의 격자가 다르다")
    # 색 눈금(%): 0이 아닌 가장 작은 값과 가장 큰 값을 덮는 로그 범위. 범위를 벗어나는 값이 생기면 오류를 낸다
    vmin, vmax = 5e-4, 5.0
    allv = np.concatenate([V[m].to_numpy().ravel() for m in ms])
    pos = allv[allv > 0]
    if pos.min() < vmin or pos.max() > vmax:
        raise RuntimeError(f"색 눈금 [{vmin}, {vmax}]% 밖의 값이 있다: {pos.min():.3g}, {pos.max():.3g}")
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("white")
    norm = LogNorm(vmin=vmin, vmax=vmax)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 3.3), sharey=True)
    for ax, m, t in zip(axs, ms, "ab"):
        v = V[m].to_numpy()
        im = ax.imshow(np.ma.masked_less_equal(v, 0), aspect="auto", origin="lower", cmap=cmap, norm=norm)
        ny, nx = v.shape
        ax.grid(False)
        ax.set_xticks(np.arange(nx + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(ny + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="0.75", lw=0.4, alpha=1.0)
        ax.tick_params(which="minor", length=0)
        ax.set_axisbelow(False)
        for i in range(ny):
            for j in range(nx):
                if O[m][i, j]:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="k", lw=1.3, zorder=5,
                                               clip_on=False))
                    ax.text(j, i, f"{v[i, j]:.1f}", ha="center", va="center", fontsize=FS - 2, zorder=6,
                            color="w" if norm(v[i, j]) > 0.6 else "k")
        ax.set_xticks(range(nx), [f"{c:g}" for c in V[m].columns])
        ax.set_yticks(range(ny), [f"{c:g}" for c in V[m].index])
        ax.set_xlabel(f"({t}) Speed limit (km/h), {m}")
    axs[0].set_ylabel("Traffic density (veh/lane-km)")
    fig.subplots_adjust(top=0.9, wspace=0.05)
    cb = fig.colorbar(im, ax=axs, pad=0.015, fraction=0.035, aspect=28)
    cb.set_label("Layer 3 late first receipt ratio (%)")
    cb.set_ticks([1e-3, 1e-2, 1e-1, 1.0], labels=["0.001", "0.01", "0.1", "1"])
    cb.ax.minorticks_off()
    cb.ax.axhline(100 * EPS0, color="k", lw=1.5)
    hs = [Patch(facecolor="white", edgecolor="0.5", lw=0.5, label="No late first receipt (0)"),
          Patch(facecolor="none", edgecolor="k", lw=1.3, label="Target exceeded in Layer 3 or 2 (Layer 3 value in %)"),
          Line2D([], [], color="k", lw=1.5, label="Target ($\\epsilon=0.01$, 1%)")]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.905), ncol=3, frameon=False,
               handletextpad=0.5, columnspacing=1.4)
    save(fig, "fig_heatmap")
    print("CHECK fig_heatmap: " + "; ".join(
        "%s envs = %d, over-target = %d (summary %d), zero cells = %d, max latec_T3 = %.4f%% (%s), max latec_T2 = %.4f%% (%s)" % (
            m, len(D[m]), int(D[m].over.sum()), int(row(m).n_env_over_eps), int((D[m].latec_T3 == 0).sum()),
            100 * D[m].latec_T3.max(), D[m].latec_T3.idxmax(), 100 * D[m].latec_T2.max(), D[m].latec_T2.idxmax())
        for m in ms) + "; over envs of SusPull-mean = %s" % sorted(D[ms[1]].index[D[ms[1]].over]))


# 민감도 판: (x축 이름, [(눈금 이름, variant)]). variant가 base인 칸이 기본 설정이다(값의 출처는 파일 머리말)
SENS = [
    ("Route-report ratio", [("0.5", "rr0.5"), ("0.7", "rr0.7"), ("0.9", "rr0.9"), ("1.0", "base")]),
    ("Backhaul delay (ms)", [("5", "db0.005"), ("10", "base"), ("20", "db0.02"), ("50", "db0.05")]),
    ("Actual / assumed delay", [("1", "base"), ("1.5", "db0.015__dba0.01"), ("2", "db0.02__dba0.01")]),
    ("Radio rate (Mb/s)", [("6", "rate6M"), ("12", "rate12M"), ("27", "rate27M"), ("50", "base")]),
    ("Training-environment shift", [("0", "base"), ("1", "fs1"), ("3", "fs3")]),
    ("AoI limit / publication period", [("2", "t3ar2"), ("3", "base"), ("5", "t3ar5"), ("10", "t3ar10")]),
]


def fig_sens():
    """ε 0.01의 민감도: 변형별 계층 3의 늦은 첫 수신(로그, Wilson 95% 구간). 판 여섯 개(2 × 3)가 y축을 같이 쓴다.
    방안은 SusPull, PullOnly, SusPull-sel. 기본 설정의 칸은 옅은 회색 띠로 표시한다. 가로 점선은 목표 ε = 0.01.
    행이 없는 (방안, 변형)은 건너뛰고 SKIP을 출력한다(fs1, fs3에는 PullOnly의 실행이 없다)."""
    ms = [m for m in ORDER if m in ("SusPull", "PullOnly", "SusPull-sel")]
    used = {v for _, items in SENS for _, v in items}
    extra = set(S.variant.unique()) - used
    if extra:
        print(f"SKIP fig_sens: 판에 넣지 않은 variant {sorted(extra)}")
    fig, axs = plt.subplots(2, 3, figsize=(W2, 3.75), sharey=True)
    for k, (ax, (xlab, items)) in enumerate(zip(axs.ravel(), SENS)):
        for m in ms:
            xs, ys, lo, hi = [], [], [], []
            for i, (_, var) in enumerate(items):
                r = row(m, EPS0, var)
                if r is None:
                    skip("fig_sens", m, f"variant {var} 행 없음")
                    continue
                xs.append(i)
                ys.append(r.latec_T3)
                lo.append(r.latec_lo_T3)
                hi.append(r.latec_hi_T3)
            if not xs:
                continue
            y, lo, hi = clip0(ys), clip0(lo), clip0(hi)
            ax.errorbar(xs, y, yerr=[np.maximum(y - lo, 0), np.maximum(hi - y, 0)], marker=MARK[m], color=COLOR[m],
                        label=m, ms=4.2, lw=1, capsize=1.5, elinewidth=0.6, zorder=4 if m == "SusPull" else 3)
        ib = [i for i, (_, var) in enumerate(items) if var == "base"][0]
        ax.axvspan(ib - 0.3, ib + 0.3, color="0.88", lw=0, zorder=0)
        ax.axhline(EPS0, ls="--", color="k", lw=0.9, zorder=1)
        ax.set_xticks(range(len(items)), [t for t, _ in items])
        ax.set_xlim(-0.45, len(items) - 0.55)
        ax.set_xlabel(f"({'abcdef'[k]}) {xlab}")
        ax.set_yscale("log")
        ax.set_ylim(5e-8, 0.1)
        ax.set_yticks([1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
        ax.minorticks_off()
    for ax in axs[:, 0]:
        ax.set_ylabel("Layer 3 late first\nreceipt ratio")
    hs = [Line2D([], [], marker=MARK[m], color=COLOR[m], ms=4.2, lw=1, label=m) for m in ms]
    hs += [Line2D([], [], ls="--", color="k", lw=0.9, label="Target ($\\epsilon=0.01$)"),
           Patch(facecolor="0.88", edgecolor="none", label="Default setting")]
    fig.subplots_adjust(top=0.92, wspace=0.07, hspace=0.42)
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.925), ncol=5, frameon=False,
               handletextpad=0.4, columnspacing=1.4)
    save(fig, "fig_sens")
    print("CHECK fig_sens: SusPull rr0.5 = %.4f%%, db0.02__dba0.01 = %.4f%%, t3ar10 = %.5f%%; PullOnly t3ar10 = %.3f%%; "
          "SusPull-sel fs3 = %.4f%%" % (
              100 * row("SusPull", EPS0, "rr0.5").latec_T3, 100 * row("SusPull", EPS0, "db0.02__dba0.01").latec_T3,
              100 * row("SusPull", EPS0, "t3ar10").latec_T3, 100 * row("PullOnly", EPS0, "t3ar10").latec_T3,
              100 * row("SusPull-sel", EPS0, "fs3").latec_T3))


FIGS = {f.__name__: f for f in (fig_late, fig_tradeoff, fig_breakdown, fig_heatmap, fig_sens)}

if __name__ == "__main__":
    for n in (sys.argv[1:] or FIGS):
        FIGS[n]()
