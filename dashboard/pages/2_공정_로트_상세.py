"""02 공정·로트 상세 페이지 · 담당: 석상필

근거 문서: docs/화면설계서_02_공정로트상세.md
- 위쪽(①~④): 공정 하나의 모델 성적 (반복 자리는 03 페이지)
- 아래쪽(⑥~⑨): 로트를 고르면 웨이퍼 맵, SEM 리뷰 목록, 요청 요약 (예측 CSV가 있는 공정만)
이 파일은 담당자만 수정한다.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data import COLORS
from report_numbers import PDF
from wafer import load_raw, 반복자리, 웨이퍼그림

# ------------------------------------------------------------
# [1] 설정값 — 설계서의 기준을 한곳에
# ------------------------------------------------------------
LIMIT = 1.5            # 유형별 진짜 손실 한도(%)
DARK_Q = 0.15          # CBCMP: 제품별 로트 명도 중앙값 하위 15% = 어두운 배치
RATIO = 1.5            # RMG·PC: 위험 구역 거름 비율이 공정 평균의 1.5배 이상이면 재확인
RISK_ZONE = {"RMG": (130, 140), "PC": (140, 999)}   # 정리본의 위험 구역(mm)
PRED_DIR = Path(__file__).resolve().parents[2] / "data" / "predictions"
BLUE, GRAY, RED, YELLOW = COLORS["FALSE"], "#B0B0B0", COLORS["REAL"], "#F2C94C"


st.set_page_config(page_title="공정·로트 상세", layout="wide")


# ------------------------------------------------------------
# [2] 데이터
# ------------------------------------------------------------
@st.cache_data
def _load_pred(proc, mtime):   # mtime: CSV를 다시 만들면 캐시도 새로 읽게
    path = PRED_DIR / f"pred_{proc}.csv"
    p = pd.read_csv(path, dtype={"묶음": str})
    raw = load_raw()[["고유키", "x", "y", "거리", "명도수준"]]
    p = p.merge(raw, on="고유키", how="left", validate="1:1")
    assert p["x"].notna().all(), "원본과 붙지 않는 고유키가 있다"
    assert (p["거름"] == (p["가짜확률"] > p["판정선"]).astype(int)).all(), "거름과 판정선이 어긋난다"
    return p


def load_pred(proc):
    path = PRED_DIR / f"pred_{proc}.csv"
    return _load_pred(proc, path.stat().st_mtime) if path.exists() else None


def 구간(proc, 거리):
    if proc == "RMG":
        return pd.cut(거리, [-1, 100, 130, 140, 999], labels=["0~100", "100~130", "130~140", "140~150"])
    return np.where(거리 <= 140, "안쪽 ≤140", "가장자리 >140")


def 성적(p):
    진 = p["is_real"] == 1
    거름 = p["거름"] == 1
    return len(p), (1 - 거름[진].mean()) * 100, 거름[~진].mean() * 100, int((거름 & 진).sum())


def summary(proc, prods):
    """①~④에 쓸 숫자. CBCMP는 예측 CSV(교차검증 묶음 1~5)에서 계산, 나머지는 정리본 숫자"""
    p = load_pred(proc)
    if proc != "CBCMP" or p is None:
        s = PDF[proc]
        제품 = pd.DataFrame(s["제품"], columns=["제품", "규칙", "ML"])
        유형 = pd.DataFrame(s["유형"], columns=["유형", "놓침", "손실"])
        유형["초과"] = 유형["손실"].map(lambda v: bool(v) and float(v.split()[-1]) > LIMIT)
        return s["kpi"], 제품, 유형, s["위치"], "정리본 숫자 (제품 필터 미적용)"
    cv = p[(p["묶음"] != "시험") & p["제품"].isin(prods)]
    제품 = pd.DataFrame([(k, g.loc[g["is_real"] == 0, "규칙거름"].mean() * 100, 성적(g)[2]) for k, g in cv.groupby("제품")],
                       columns=["제품", "규칙", "ML"])
    진 = cv[cv["is_real"] == 1]
    유형 = 진.groupby("결함유형")["거름"].agg(놓침="sum", 진짜="size").reset_index().rename(columns={"결함유형": "유형"})
    유형["손실"] = (유형["놓침"] / 유형["진짜"] * 100).map("{:.2f}".format)
    유형["초과"] = 유형["놓침"] / 유형["진짜"] * 100 > LIMIT
    위치 = (진.assign(구간=구간(proc, 진["거리"]))
            .pivot_table(index="제품", columns="구간", values="거름", aggfunc="mean") * 100).round(2)
    위치 = 위치[sorted(위치.columns, key=lambda c: c.startswith("가장자리"))]   # 안쪽 → 가장자리
    return 성적(cv), 제품, 유형.sort_values("놓침", ascending=False), 위치, "예측 CSV · 교차검증 묶음 1~5"


# ------------------------------------------------------------
# [3] 사이드바
# ------------------------------------------------------------
raw = load_raw()
proc = st.sidebar.radio("공정", ["CBCMP", "PC", "RMG"], key="p2_proc")
prods = st.sidebar.multiselect("제품", ["A", "B"], default=["A", "B"], key="p2_prod")
pred = load_pred(proc)
lots = ["전체"] if pred is None else ["전체"] + sorted(pred.loc[pred["제품"].isin(prods), "배치번호"].unique())
lot = st.sidebar.selectbox("로트", lots, key="p2_lot")
st.sidebar.caption(f"유형별 손실 {LIMIT}%")

st.title(f"02. 공정·로트 상세 — {proc}")
if not prods:
    st.warning("제품을 하나 이상 고르세요.")
    st.stop()

# ------------------------------------------------------------
# [4] 위쪽: 공정 상세 ①~④
# ------------------------------------------------------------
kpi, 제품표, 유형표, 위치표, 출처 = summary(proc, prods)
top = 유형표.sort_values("놓침", ascending=False).iloc[0]
c = st.columns(4)
c[0].metric("검사 후보", f"{kpi[0]:,}")
c[1].metric("REAL 재현율", f"{kpi[1]:.2f}%")
c[2].metric("FALSE 제거율", f"{kpi[2]:.1f}%")
c[3].metric("놓친 진짜", f"{kpi[3]}건")
st.caption(f"가장 많이 놓친 유형: {int(top['유형'])}번 {int(top['놓침'])}건 · 출처: {출처} · 판정선 = 결함유형마다 진짜 손실 {LIMIT}% 이하")

left, right = st.columns(2)
with left:   # ② 제품별 규칙 vs ML
    st.subheader("② 제품별 규칙 vs ML (FALSE 제거율)")
    fig = go.Figure([go.Bar(name="규칙", x=제품표["제품"], y=제품표["규칙"], marker_color=GRAY, text=제품표["규칙"].round(1)),
                     go.Bar(name="ML", x=제품표["제품"], y=제품표["ML"], marker_color=BLUE, text=제품표["ML"].round(1))])
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(range=[0, 105], title="%"))
    st.plotly_chart(fig, width="stretch")
with right:  # ③ 유형별 놓친 진짜
    st.subheader("③ 유형별 놓친 진짜")
    u = 유형표.sort_values("놓침")
    fig = go.Figure(go.Bar(x=u["놓침"], y=u["유형"].astype(int).astype(str) + "번", orientation="h",
                           marker_color=[RED if o else GRAY for o in u["초과"]],
                           text=[f"{n}건  (손실 {s}%)" if s else f"{n}건" for n, s in zip(u["놓침"], u["손실"])]))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="건")
    st.plotly_chart(fig, width="stretch")
    st.caption(f"빨강 = 유형별 손실 {LIMIT}% 초과")

left, right = st.columns(2)
with left:   # ④ 제품 × 위치 구간 손실
    st.subheader("④ 제품 × 위치 구간 진짜 손실 (%)")
    st.dataframe(위치표.style.format("{:.2f}").map(lambda v: f"color: {RED}; font-weight: bold" if v > LIMIT else ""),
                 width="stretch")
    st.caption(f"칸 = 유형을 합친 진짜 손실. {LIMIT}% 넘는 칸은 빨강")
with right:  # 반복 자리는 03 페이지로 옮김, 여기는 개수만 안내
    st.subheader("진짜 결함 반복 자리")
    prod_rep = prods[0] if len(prods) == 1 else None
    real_types = raw[(raw["공정명"] == proc) & (raw["is_real"] == 1)]["결함유형"].unique()
    n_rep = {int(t): len(반복자리(raw, proc, prod_rep, t)[1]) for t in sorted(real_types)}
    st.info(f"{proc} 제품 {prod_rep or 'A+B'}: 반복 자리 {sum(n_rep.values())}곳 ("
            + ", ".join(f"{t}번 {n}" for t, n in n_rep.items() if n) + ") → 자리와 조치 문장은 03 페이지")
    st.page_link("pages/3_진짜_결함_동향.py", label="03 진짜 결함 동향 열기", icon="➡️")

# ------------------------------------------------------------
# [5] 아래쪽: 로트 상세 ⑥~⑨
# ------------------------------------------------------------
st.divider()
st.header("로트 상세")
if pred is None:
    st.info(f"{proc} 예측 파일(data/predictions/pred_{proc}.csv)을 받으면 표시됩니다.")
    st.stop()

p = pred[pred["제품"].isin(prods)].copy()
p["구간"] = 구간(proc, p["거리"])
진짜 = p["is_real"] == 1


def 로트표(p):
    g = p.groupby("배치번호")
    t = pd.DataFrame({"제품": g["제품"].first(), "후보": g.size(), "거름": g["거름"].sum(),
                      "놓친 진짜": p[진짜].groupby("배치번호")["거름"].sum()}).fillna({"놓친 진짜": 0})
    t["SEM"] = t["후보"] - t["거름"]
    t["재확인 이유"] = ""
    if proc == "CBCMP":   # 정답을 쓰지 않는 값: 로트 후보 전체의 명도 중앙값
        명도 = g["명도수준"].median()
        기준 = 명도.groupby(t["제품"]).transform(lambda s: s.quantile(DARK_Q))
        t.loc[명도 <= 기준, "재확인 이유"] = "어두운 배치"
    else:
        lo, hi = RISK_ZONE[proc]
        거른 = p[p["거름"] == 1]
        위험 = ((거른["거리"] > lo) & (거른["거리"] <= hi)).groupby(거른["배치번호"]).mean()
        t.loc[위험.reindex(t.index).fillna(0) >= 위험.mean() * RATIO, "재확인 이유"] = f"{lo}mm 바깥 거름 많음"
    t["놓친 진짜"] = t["놓친 진짜"].astype(int)
    return t[["제품", "후보", "거름", "SEM", "재확인 이유", "놓친 진짜"]].sort_values("놓친 진짜", ascending=False)


로트 = 로트표(p)
st.subheader("⑥ 로트 목록")
c = st.columns(3)
c[0].metric("로트", f"{len(로트)}개")
c[1].metric("재확인 권장", f"{(로트['재확인 이유'] != '').sum()}개")
c[2].metric("재확인 로트의 놓친 진짜", f"{로트.loc[로트['재확인 이유'] != '', '놓친 진짜'].sum()} / {로트['놓친 진짜'].sum()}건")
st.dataframe(로트.style.apply(lambda row: ["background-color: rgba(242, 201, 76, 0.3)" if row["재확인 이유"] else ""] * len(row), axis=1),
             width="stretch", height=280)
st.caption("재확인 이유 = 운영 중에도 알 수 있는 값으로 정함. 놓친 진짜 = 정답이 있어야 아는 값 (재확인 기준이 맞는지 확인용). "
           "시험 20% 로트 포함")

if lot == "전체":
    st.info("왼쪽에서 로트를 고르면 웨이퍼 맵과 SEM 리뷰 목록이 나옵니다.")
    st.stop()

d = p[p["배치번호"] == lot].copy()
d["상태"] = np.where(d["거름"] == 0, "SEM", np.where(d["is_real"] == 1, "놓친 진짜", "거름"))
info = 로트.loc[lot]
st.subheader(f"⑦ 웨이퍼 맵 — {lot} (제품 {info['제품']}, 웨이퍼 {d['웨이퍼키'].nunique()}장 겹침)")
left, right = st.columns([1, 1.2])
with left:
    fig = 웨이퍼그림()
    if proc in RISK_ZONE:
        lo, hi = RISK_ZONE[proc]
        fig.add_shape(type="circle", x0=-min(hi, 150), y0=-min(hi, 150), x1=min(hi, 150), y1=min(hi, 150),
                      line=dict(color=YELLOW, width=1, dash="dot"))
        fig.add_shape(type="circle", x0=-lo, y0=-lo, x1=lo, y1=lo, line=dict(color=YELLOW, width=1, dash="dot"))
    for 상태, 색, 모양 in [("거름", GRAY, "circle"), ("SEM", BLUE, "circle"), ("놓친 진짜", RED, "x")]:
        s = d[d["상태"] == 상태]
        fig.add_trace(go.Scattergl(x=s["x"], y=s["y"], mode="markers", name=f"{상태} {len(s)}",
                                   marker=dict(size=7 if 상태 != "거름" else 5, color=색, symbol=모양)))
    st.plotly_chart(fig, width="stretch")
with right:  # ⑧ SEM 리뷰 목록
    sem = (d[d["거름"] == 0][["고유키", "웨이퍼키", "x", "y", "구간", "가짜확률"]]
           .sort_values("가짜확률", ascending=False).round({"x": 1, "y": 1, "가짜확률": 3}))
    st.subheader(f"⑧ SEM 리뷰 목록 ({len(sem)}건)")
    st.dataframe(sem, width="stretch", height=330, hide_index=True)
    st.download_button("CSV 다운로드", sem.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"SEM목록_{proc}_{lot}.csv", mime="text/csv", key="p2_dl")

st.subheader("⑨ SEM 리뷰 요청 요약")
요약 = f"{lot} ({proc}, 제품 {info['제품']}): 후보 {info['후보']}개 중 {info['SEM']}개 SEM 요청."
if info["재확인 이유"]:
    요약 += f" 재확인 이유 – {info['재확인 이유']}, 거른 후보 {info['거름']}개 중 일부 재확인 요청."
st.code(요약, language=None)
