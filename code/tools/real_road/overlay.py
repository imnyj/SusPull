"""real_road/overlay.py: 기존 파일을 고치지 않고, 적용할 변경을 실행 시점에만 덧씌운다.

code/scenario.py와 code/mobility/extract.py의 원문을 읽어 PATCHES의 (이전, 이후) 문자열을 바꾼 뒤 메모리에서
모듈로 만든다(sys.modules에 등록). 각 '이전' 문자열은 원문에 정확히 한 번 있어야 하며 아니면 멈춘다(원문이
바뀌면 조용히 어긋나지 않게). 디스크의 파일은 읽기만 한다. PATCHES는 paper_design/15_real_road.md의 diff와 같다.

  import overlay; overlay.install(data_dir)   # run, engine 등을 import하기 전에 부른다
"""
import os
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]

PATCHES = {
    "scenario.py": [
        ('import json\nimport re\n', 'import json\nimport os\nimport re\n'),
        ('DATA = ROOT / "data"\n',
         'DATA = Path(os.environ.get("LAYEREDAOI_DATA", ROOT / "data"))   # 실제 도로망 자료는 data/real_road\n'
         'ENV_RE = r"d[\\d.]+_v\\d+|[a-z]+_q[\\d.]+"   # 격자 d<밀도>_v<제한속도> | 실제 도로망 <망>_q<출발 대수/h>\n'),
        ('    m = re.fullmatch(r"d([\\d.]+)_v(\\d+)", env)\n    if not m:\n        raise ValueError(f"bad env name {env}")\n'
         '    return float(m.group(1)), int(m.group(2))\n',
         '    m = re.fullmatch(r"d([\\d.]+)_v(\\d+)", env)\n    if m:\n        return float(m.group(1)), int(m.group(2))\n'
         '    m = re.fullmatch(r"[a-z]+_q([\\d.]+)", env)   # 실제 도로망: (출발 대수/h, 0)\n    if not m:\n'
         '        raise ValueError(f"bad env name {env}")\n    return float(m.group(1)), 0\n'),
        ('if p.is_dir() and re.fullmatch(r"d[\\d.]+_v\\d+", p.name)]',
         'if p.is_dir() and re.fullmatch(ENV_RE, p.name)]'),
        ('if (m := re.fullmatch(r"(d[\\d.]+_v\\d+)_s\\d+\\.npz", p.name))})',
         'if (m := re.fullmatch(rf"({ENV_RE})_s\\d+\\.npz", p.name))})'),
    ],
    "mobility/extract.py": [
        ('from mobility.zones import RsuLayout, parse_node\n',
         'from mobility.zones import layout_from_meta\n'),
        ('    layout = RsuLayout.from_meta(meta, radius)\n',
         '    layout = layout_from_meta(meta, radius)\n'),
        ('            plan_role.extend(0 if layout.node_rsu.get(parse_node(e.split("-")[1])) == r else 1 for e in enames)\n',
         '            plan_role.extend(layout.edge_role(e, r) for e in enames)\n'),
        ('    t_node = t_out.copy()\n',
         '    t_node = t_out.copy()\n'
         '    node_internal = layout.rsu_internal_edges(edges)   # RSU 교차로 안 내부 edge(meta 번호)\n'),
        ('        off = np.flatnonzero(seg != ins[0])\n',
         '        on = np.flatnonzero(seg == ins[0])\n'
         '        if len(on):       # 들어오는 구간 위 마지막 표본의 다음(실제 도로망: 구역 진입 때 아직 앞 구간일 수 있다)\n'
         '            off = np.arange(on[-1] + 1, len(seg))\n'
         '        else:             # 들어오는 구간 표본이 없으면 교차로 안 또는 나가는 구간의 첫 표본\n'
         '            past = np.concatenate([plan_edges_a[a:b][plan_role_a[a:b] == 1], node_internal[int(rsu[vi])]])\n'
         '            off = np.flatnonzero(np.isin(seg, past))\n'),
    ],
}


def patched_source(rel):
    src = (CODE / rel).read_text(encoding="utf-8")
    for old, new in PATCHES[rel]:
        if src.count(old) != 1:
            raise RuntimeError(f"{rel}: 덧씌울 원문이 {src.count(old)}번 나온다: {old[:60]!r}")
        src = src.replace(old, new)
    return src


def _exec_module(name, rel):
    mod = types.ModuleType(name)
    mod.__file__ = str(CODE / rel)
    sys.modules[name] = mod
    exec(compile(patched_source(rel), mod.__file__ + " (+real_road overlay)", "exec"), mod.__dict__)
    return mod


def install(data_dir=None):
    """덧씌운 scenario, mobility.extract를 등록한다. mobility.zones에는 layout_from_meta와 edge_role을 더한다."""
    for m in ("scenario", "mobility.extract", "run"):
        if m in sys.modules:
            raise RuntimeError(f"{m}이 이미 import되었다. install()을 먼저 부른다")
    if data_dir is not None:
        os.environ["LAYEREDAOI_DATA"] = str(data_dir)
    for p in (str(CODE), str(HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import mobility.zones as zones
    import zones_real

    # zones.py에 더할 내용(diff): 격자 배치의 edge_role과 배치 선택 함수
    def edge_role(self, edge_name, rsu):
        return 0 if self.node_rsu.get(zones.parse_node(edge_name.split("-")[1])) == rsu else 1

    def rsu_internal_edges(self, meta_edges):
        out = [[] for _ in range(self.n_rsu)]
        for k, e in enumerate(meta_edges):
            r = self.node_rsu.get(zones.parse_node(e[1:])) if e.startswith(":") else None
            if r is not None:
                out[r].append(k)
        return [np.asarray(x, np.int64) for x in out]

    zones.RsuLayout.edge_role = edge_role
    zones.RsuLayout.rsu_internal_edges = rsu_internal_edges
    zones.GraphRsuLayout = zones_real.GraphRsuLayout
    zones.layout_from_meta = zones_real.layout_from_meta
    _exec_module("scenario", "scenario.py")
    ext = _exec_module("mobility.extract", "mobility/extract.py")
    import mobility
    mobility.extract = ext
    return ext
