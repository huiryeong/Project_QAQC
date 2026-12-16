"""대시보드 첫 화면. 실행: 저장소 폴더에서  streamlit run dashboard/app.py"""
import streamlit as st

from data import get_data, process_filter, PROCESS_ORDER

st.set_page_config(page_title="반도체 결함 검사 대시보드", layout="wide")

st.title("반도체 결함 검사 대시보드")
st.caption("2팀 2진수 · 광학 검사 값만으로 진짜 결함(REAL)과 가짜 결함(FALSE)을 구분할 수 있는가?")

df = process_filter(get_data(), key="home")

c1, c2, c3 = st.columns(3)
c1.metric("결함 후보", f"{len(df):,}건")
c2.metric("REAL 비율", f"{df['is_real'].mean() * 100:.1f}%")
c3.metric("웨이퍼", f"{df['웨이퍼키'].nunique():,}장")

st.subheader("공정별 현황")
summary = (df.groupby("공정명")
             .agg(후보수=("is_real", "size"), REAL수=("is_real", "sum"), 웨이퍼수=("웨이퍼키", "nunique"))
             .reindex([p for p in PROCESS_ORDER if p in set(df["공정명"])]))
summary["REAL비율(%)"] = (summary["REAL수"] / summary["후보수"] * 100).round(1)
st.dataframe(summary, width="stretch")
st.bar_chart(summary["REAL비율(%)"], sort=False)  # 공정 순서(PC→RMG→CBCMP) 유지

st.info("왼쪽 메뉴에서 페이지를 고르세요. 페이지는 담당자별로 `dashboard/pages/` 안에 파일 하나씩입니다.")
