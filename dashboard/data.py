"""대시보드 공통 데이터. 모든 페이지는 여기서 데이터를 가져다 쓴다.

data_preprocessed.csv는 git에 없으므로, 원본 CSV에서 preprocess.run_all()로 바로 만든다.
@st.cache_data 덕분에 처음 한 번만 계산하고, 이후에는 저장된 결과를 쓴다.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))   # 저장소 루트 (preprocess.py, plot_setup.py)
from preprocess import run_all, PROCESS_ORDER  # noqa: E402
from plot_setup import COLORS  # noqa: E402


@st.cache_data(show_spinner="데이터 불러오는 중...")
def get_data():
    return run_all()


def process_filter(df, key):
    """사이드바 공정 선택. key는 페이지마다 다르게 준다 (예: "home", "p1")."""
    picked = st.sidebar.multiselect("공정", PROCESS_ORDER, default=PROCESS_ORDER, key=key)
    return df[df["공정명"].isin(picked)]
