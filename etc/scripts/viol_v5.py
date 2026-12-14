"""v5 기본 설정의 방안별 위반 시간 비율(viol_T3, viol_T2)과 첫 수신 지연 평균을 단위 결과에서 집계한다(읽기 전용).
출력: data/summary/v5_viol.csv. 값은 단위(환경, seed) 490개의 단순 평균이다(v4의 14번 문서 A-4와 같은 방식인지는 확인하지 않았다)."""
import re
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
rows = []
for d in (ROOT / "data" / "runs_v5").iterdir():
    p = d.name.split("__")
    if len(p) != 4 or not (d / "DONE").exists():   # 기본 설정만(변형 접미사 없음)
        continue
    r = pd.read_csv(d / "row.csv").iloc[0]
    rows.append(dict(env=p[0], code_name=p[1], eps=p[2], seed=p[3], viol_T3=r["viol_T3"], viol_T2=r["viol_T2"],
                     first_ms_T3=r["first_ms_T3"], first_ms_T2=r["first_ms_T2"]))
d = pd.DataFrame(rows)
g = d[d.eps.isin(["0.01", "none"])].groupby(["code_name", "eps"]).agg(n=("env", "size"), viol_T3_pct=("viol_T3", lambda x: 100 * x.mean()),
        viol_T2_pct=("viol_T2", lambda x: 100 * x.mean()), first_ms_T3=("first_ms_T3", "mean"), first_ms_T2=("first_ms_T2", "mean")).reset_index()
g.to_csv(ROOT / "data" / "summary" / "v5_viol.csv", index=False)
pd.set_option("display.width", 200); print(g.to_string(index=False))
