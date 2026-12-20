"""결함 대시보드 실행 파일. 화면 내용은 모두 결함_대시보드.html 안에 있고, 여기서는 창 전체에 띄우기만 한다.
실행: 저장소 폴더에서  streamlit run dashboard/app.py
"""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="결함 대시보드", layout="wide")
# Streamlit 기본 여백과 윗줄을 없애고 HTML을 창 크기에 꽉 채운다
st.html("""<style>
[data-testid="stHeader"]{display:none}
[data-testid="stMainBlockContainer"]{padding:0;max-width:none}
[data-testid="stMain"]{overflow:hidden}
iframe{position:fixed;inset:0;width:100vw!important;height:100vh!important;border:0}
</style>""")
st.iframe(Path(__file__).with_name("결함_대시보드.html"), height=800, alt="결함 대시보드")
