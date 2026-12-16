"""공정별 현황 페이지 · 담당: 미정

이 파일은 담당자만 수정한다 (다른 페이지와 충돌 방지).
"""
import streamlit as st

from data import get_data, process_filter, COLORS  # noqa: F401  COLORS: 공정·REAL/FALSE 팀 공통 색

st.title("공정별 현황")
df = process_filter(get_data(), key="1_공정별_현황")

st.info("작업 중인 페이지입니다. 담당: 미정")
st.dataframe(df.head(), width="stretch")
