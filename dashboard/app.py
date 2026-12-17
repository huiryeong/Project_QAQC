"""대시보드 시작 파일: 왼쪽 메뉴만 정한다 (첫 화면 = 01). 실행: 저장소 폴더에서  streamlit run dashboard/app.py
페이지를 더하거나 순서를 바꾸려면 아래 목록만 고친다. 각 페이지 내용은 dashboard/pages/ 안의 파일.
"""
import streamlit as st

st.set_page_config(page_title="반도체 결함 검사 대시보드", layout="wide")   # 모든 페이지 기본값 (페이지가 따로 정하면 그쪽이 우선)
st.navigation([
    st.Page("pages/1_공정별_현황.py", title="공정별 현황", default=True),
    st.Page("pages/2_공정_로트_상세.py", title="공정 로트 상세"),
    st.Page("pages/3_진짜_결함_동향.py", title="진짜 결함 동향"),
    st.Page("pages/4_판정_기준.py", title="판정 기준"),
]).run()
