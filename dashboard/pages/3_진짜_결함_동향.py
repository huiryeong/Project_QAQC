"""03 진짜 결함 동향 (예방) 페이지 · 담당: 석상필

근거 문서: docs/화면설계서_03_진짜결함동향.md
지난 SEM 리뷰 결과(진짜·유형)로 진짜 결함이 반복되는 자리와 비율 높은 로트를 보고 공정에 점검을 요청한다.
원본만 쓴다 (예측 CSV 필요 없음). 이 파일은 담당자만 수정한다.
"""
import plotly.graph_objects as go
import streamlit as st

from data import COLORS
from wafer import CELL, REPEAT, PROCS, load_raw, 반복자리, 같은자리, 웨이퍼그림

HIGH = 2.0      # 로트 발생률이 같은 공정·제품 평균의 2배 이상이고
MIN_N = 5       # 그 유형 진짜가 5개 이상이면 "비율 높은 로트"
TOP_LOTS = 30   # ④ 막대에 보여 줄 로트 수
RED, GRAY, YELLOW = COLORS["REAL"], "#B0B0B0", "#F2C94C"

st.set_page_config(page_title="진짜 결함 동향", layout="wide")

# ------------------------------------------------------------
# 사이드바 (공정마다 선택지가 달라서 key에 공정·제품을 붙인다)
# ------------------------------------------------------------
raw = load_raw()
proc = st.sidebar.radio("공정", PROCS, key="p3_proc")
prod = st.sidebar.radio("제품", ["A", "B"], key=f"p3_prod_{proc}", horizontal=True,
                        help="CBCMP·PC는 가로길이(A 0.049 / B 0.052), RMG는 가로띠 간격(A 넓음 / B 좁음)으로 나눔")
d = raw[(raw["공정명"] == proc) & (raw["제품"] == prod)]
real = d[d["is_real"] == 1]
유형수 = real["결함유형"].value_counts()
t = st.sidebar.selectbox("결함유형", [int(v) for v in 유형수.index], key=f"p3_type_{proc}_{prod}")
제품이름 = prod

# ------------------------------------------------------------
# 계산
# ------------------------------------------------------------
r, cells = 반복자리(raw, proc, prod, t)

lot_n = d.groupby("배치번호").size()
lot_t = r.groupby("배치번호").size().reindex(lot_n.index, fill_value=0)
rate = lot_t / lot_n * 100
avg = lot_t.sum() / lot_n.sum() * 100          # 합계끼리 나눈 평균
high = (rate >= HIGH * avg) & (lot_t >= MIN_N)
로트 = (rate.rename("발생률").to_frame().assign(후보=lot_n, 진짜=real.groupby("배치번호").size(), 유형=lot_t, 높음=high)
        .fillna({"진짜": 0}).astype({"진짜": int}).sort_values("발생률", ascending=False))

겹침 = {}   # (공정, 유형) -> 진짜 점들. 반복 자리마다 다른 공정 같은 자리를 찾는다
겹친자리 = {}
for (cx, cy) in cells.index:
    for other, t2, o_r in 같은자리(raw, proc, prod, cx, cy):
        겹침[(other, t2)] = o_r
        겹친자리.setdefault((cx, cy), []).append(f"{other} {t2}번")

# ------------------------------------------------------------
# ① KPI
# ------------------------------------------------------------
st.title(f"03. 진짜 결함 동향 — {proc} · 제품 {제품이름} · {t}번")
c = st.columns(4)
c[0].metric("진짜 결함", f"{len(real):,}건")
c[1].metric("가장 많은 유형", f"{유형수.index[0]}번 ({유형수.iloc[0] / len(real) * 100:.0f}%)")
c[2].metric(f"{t}번 반복 자리", f"{len(cells)}곳")
c[3].metric(f"{t}번 비율 높은 로트", f"{int(high.sum())}개")
st.caption(f"반복 자리 = 같은 {CELL}mm 칸에서 웨이퍼 {REPEAT * 100:.0f}% 이상 · "
           f"비율 높은 로트 = 로트 발생률이 평균의 {HIGH:g}배 이상이고 {t}번 진짜 {MIN_N}개 이상 · 원본(SEM 리뷰 결과) 기준")

# ------------------------------------------------------------
# ②+③ 웨이퍼 맵
# ------------------------------------------------------------
left, right = st.columns([1, 1.1])
with left:
    st.subheader(f"② {t}번 진짜 결함 위치 · ③ 다른 공정 같은 자리")
    fig = 웨이퍼그림(460)
    fig.add_trace(go.Scattergl(x=r["x"], y=r["y"], mode="markers", name=f"{proc} {t}번 진짜 {len(r)}",
                               marker=dict(size=4, color=RED, opacity=max(0.08, min(0.35, 1500 / max(len(r), 1))))))   # 점이 많으면 흐리게 (반복 자리 동그라미가 보이게)
    for (other, t2), o_r in 겹침.items():
        fig.add_trace(go.Scattergl(x=o_r["x"], y=o_r["y"], mode="markers", name=f"{other} {t2}번 진짜",
                                   marker=dict(size=5, color=COLORS[other], symbol="diamond-open", opacity=0.6)))
    for (cx, cy), s in cells.items():
        fig.add_shape(type="circle", x0=cx - 8, y0=cy - 8, x1=cx + 8, y1=cy + 8, line=dict(color=YELLOW, width=3))
        fig.add_annotation(x=cx, y=cy + 12, text=f"{s * 100:.0f}%", showarrow=False, font=dict(color=YELLOW, size=13))
    st.plotly_chart(fig, width="stretch")
    if not cells.empty and not 겹침:
        st.caption("다른 공정과 겹치는 반복 자리 없음")

# ------------------------------------------------------------
# ④ 로트별 발생률
# ------------------------------------------------------------
with right:
    st.subheader(f"④ 로트별 {t}번 발생률 (상위 {TOP_LOTS}개)")
    top = 로트.head(TOP_LOTS)
    fig = go.Figure(go.Bar(x=top.index, y=top["발생률"], marker_color=[RED if h else GRAY for h in top["높음"]],
                           marker_line=dict(color=[RED if h else GRAY for h in top["높음"]], width=2),
                           customdata=top[["유형", "후보"]], hovertemplate="%{x}<br>%{y:.1f}% (%{customdata[0]}/%{customdata[1]})<extra></extra>"))
    fig.add_hline(y=avg, line_dash="dot", line_color="#888", annotation_text=f"평균 {avg:.1f}%")
    fig.add_hline(y=avg * HIGH, line_dash="dash", line_color=RED, annotation_text=f"{HIGH:g}배 {avg * HIGH:.1f}%")
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="%", xaxis=dict(type="category"))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"빨강 = 비율 높은 로트 (평균의 {HIGH:g}배 이상, {t}번 진짜 {MIN_N}개 이상) · 발생률 = 로트의 {t}번 진짜 / 로트 후보")
    표 = 로트[로트["높음"]][["후보", "진짜", "유형", "발생률"]].rename(columns={"유형": f"{t}번"})
    if 표.empty:
        st.info(f"평균의 {HIGH:g}배를 넘는 로트가 없습니다. {t}번은 로트에 고르게 나옵니다.")
    else:
        st.dataframe(표.style.format({"발생률": "{:.1f}%"}), width="stretch", height=180)
        st.caption(f"비율 높은 {len(표)}개 로트에 {t}번 진짜의 {표[f'{t}번'].sum() / max(len(r), 1) * 100:.0f}%")

# ------------------------------------------------------------
# ⑤ 조치 요청 문장
# ------------------------------------------------------------
st.subheader("⑤ 조치 요청 문장")
줄 = [f"{proc} 제품 {제품이름} {t}번 진짜 결함 ({len(r)}건)"]
if cells.empty:
    줄.append("- 반복 자리 없음")
else:
    줄.append("- 반복 자리: " + " / ".join(f"({cx:.0f}, {cy:.0f}) 근처 웨이퍼 {s * 100:.0f}%" for (cx, cy), s in cells.head(5).items()))
묶음 = {}   # 이웃 칸이 같은 공정·유형과 겹치면 한 줄로
for (cx, cy), 목록 in 겹친자리.items():
    묶음.setdefault(", ".join(목록), []).append(f"({cx:.0f}, {cy:.0f})")
for 목록, 자리 in 묶음.items():
    공정들 = "·".join([proc] + sorted({m.split()[0] for m in 목록.split(", ")}))
    줄.append(f"- {' '.join(자리)}: {목록}과 같은 자리 → {공정들} 모두 점검 요청")
줄.append("- 비율 높은 로트: " + (", ".join(로트.index[로트["높음"]]) if high.any() else "없음")
          + f" (평균의 {HIGH:g}배 이상)")
줄.append("(원인은 추정, 번호표·이미지로 확인 전)")
st.code("\n".join(줄), language=None)

st.caption("주의: 3시·9시 끝에는 가짜가 모이지만 후보의 절반쯤은 진짜입니다. 위치만 보고 거르지 않습니다. "
           "데이터에 날짜가 없어 시간 추세는 보지 않습니다.")
