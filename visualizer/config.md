# 그래프 규격 (LayeredAoI)

모델별 색상, 이름, 순서는 4단계에서 사용자 결정을 받아 채운다. 그래프 제목은 넣지 않는다.

| 번호 | RGB | HEX |
|---|---|---|
| 1 | 255, 80, 80 | #FF5050 |
| 2 | 237, 125, 49 | #ED7D31 |
| 3 | 255, 153, 102 | #FF9966 |
| 4 | 255, 192, 0 | #FFC000 |
| 5 | 204, 204, 0 | #CCCC00 |
| 6 | 112, 173, 71 | #70AD47 |
| 7 | 0, 204, 153 | #00CC99 |
| 8 | 51, 153, 255 | #3399FF |
| 9 | 0, 102, 255 | #0066FF |
| 10 | 102, 102, 255 | #6666FF |
| 11 | 204, 102, 255 | #CC66FF |
| 12 | 255, 102, 255 | #FF66FF |
| 13 | 255, 0, 0 | #FF0000 |
| 14 | 64, 64, 64 | #404040 |

## 모델 배정

| 순서 | 방안 | 데이터 키 | 색 번호 | HEX | 표지 |
|---|---|---|---|---|---|
| 1 | SusPull | PullKeepE | 1 | #FF5050 | o |
| 2 | PullOnly | PullOnly | 8 | #3399FF | s |
| 3 | EarlySub | EarlySub | 6 | #70AD47 | ^ |
| 4 | RSUC | RSUC | 4 | #FFC000 | D |
| 5 | ReA | ReA | 11 | #CC66FF | v |
| 6 | StatBound | StatBound | 7 | #00CC99 | P |
| 7 | Oracle | Oracle | 10 | #6666FF | * |
| 8 | PullQ | PullQ | 9 | #0066FF | X |
| 9 | PullKeepQ | PullKeepQ | 12 | #FF66FF | d |
| 10 | EarlySubQ | EarlySubQ | 5 | #CCCC00 | < |
| 11 | SusPull-mean | PullKeepEMean | 2 | #ED7D31 | h |
| 12 | SusPull-sel | ProposedDK | 3 | #FF9966 | p |
| 13 | SusPull-sel-sub | ProposedD | 13 | #FF0000 | > |
| 14 | Oracle-pull | OraclePull | 14 | #404040 | H |



계층 색: Layer 2 #FFC000, Layer 3 #3399FF, Layer 4 #FF5050, 제어 메시지 #70AD47.

## 그림 목록(writer/graph, 데이터 data/figs)
- fig_tradeoff(G2, G3), fig_bh_breakdown(G4, (c) 무선 바이트 계층 2·3, LP1-08 (가)), fig_first_delay(G5, 원고 미사용 예정), fig_push_frac(G6, 12-14: 판정이 없어져 원고에서 뺀다), fig_ctrl(G8), fig_save_ratio(G9, T3·T4 곡선은 4단계 실험 뒤 추가), fig_heatmap(G10).
- 아직 없음: G1(오차 분포), G7(판정 G7-a 불충족으로 그림 없음, 11-23), G11(분포 불일치, 추가 실행 필요).
