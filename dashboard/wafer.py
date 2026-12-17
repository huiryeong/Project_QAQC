"""02·03 페이지가 같이 쓰는 원본 불러오기와 웨이퍼 반복 자리 계산 · 담당: 석상필"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data import get_data

CELL = 5        # 반복 자리 칸 크기(mm)
REPEAT = 0.20   # 같은 공정·제품 웨이퍼의 20% 이상에서 같은 칸에 나오면 반복 자리
PROCS = ["CBCMP", "PC", "RMG"]
RMG_PRED = Path(__file__).resolve().parents[1] / "data" / "predictions" / "pred_RMG.csv"


@st.cache_data
def load_raw():
    df = get_data().copy()
    df["x"], df["y"] = df["좌표_x"] / 1000, df["좌표_y"] / 1000     # µm → mm
    df["거리"] = df["중심거리"] / 1000
    # 제품 = 웨이퍼 최소 가로길이 (0.049 = A, 0.052 = B). RMG는 0.066 하나라 조원 모델이 쓴 띠 간격 제품(pred_RMG.csv)
    한칸 = df.groupby("웨이퍼키")["가로길이"].min().round(3)
    df["제품"] = df["웨이퍼키"].map(한칸).map({0.049: "A", 0.052: "B"})
    rmg = pd.read_csv(RMG_PRED, usecols=["웨이퍼키", "제품"]).drop_duplicates("웨이퍼키").set_index("웨이퍼키")["제품"]
    m = df["공정명"] == "RMG"
    df.loc[m, "제품"] = df.loc[m, "웨이퍼키"].map(rmg)
    return df


def 반복자리(raw, proc, prod, t):
    """같은 공정·제품 웨이퍼 중 REPEAT 이상에서 유형 t 진짜가 나온 CELL mm 칸. prod=None이면 제품 안 나눔"""
    d = raw[raw["공정명"] == proc]
    if prod is not None:
        d = d[d["제품"] == prod]
    r = d[(d["is_real"] == 1) & (d["결함유형"] == t)]
    칸 = r.assign(cx=(r["x"] // CELL) * CELL + CELL / 2, cy=(r["y"] // CELL) * CELL + CELL / 2)
    share = 칸.groupby(["cx", "cy"])["웨이퍼키"].nunique() / max(d["웨이퍼키"].nunique(), 1)
    return r, share[share >= REPEAT].sort_values(ascending=False)


def 같은자리(raw, proc, prod, cx, cy):
    """다른 공정의 같은 제품 반복 자리 중 (cx, cy)에서 CELL mm 안에 있는 (공정, 유형, 진짜 점들)"""
    out = []
    for other in [q for q in PROCS if q != proc]:
        for t2 in sorted(raw[(raw["공정명"] == other) & (raw["is_real"] == 1)]["결함유형"].unique()):
            o_r, o_cells = 반복자리(raw, other, prod, t2)
            if any(abs(k[0] - cx) <= CELL and abs(k[1] - cy) <= CELL for k in o_cells.index):
                out.append((other, int(t2), o_r))
    return out


def 웨이퍼그림(height=420):
    fig = go.Figure()
    fig.add_shape(type="circle", x0=-150, y0=-150, x1=150, y1=150, line=dict(color="#888"))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.0, yanchor="bottom"),
                      xaxis=dict(range=[-155, 155], title="x (mm)", constrain="domain"), yaxis=dict(range=[-155, 155], title="y (mm)",
                                                                                 scaleanchor="x"))
    return fig
