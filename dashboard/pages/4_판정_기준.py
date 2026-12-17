"""04 판정 기준 페이지 · 담당: 석상필

근거 문서: docs/화면설계서_04_판정기준.md
3공정의 규칙 대비 모델 성적, 유형별 손실, 설명용 규칙, 한계를 표·글로 모은다. 그래프는 넣지 않는다.
이 파일은 담당자만 수정한다.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

from data import COLORS
from report_numbers import PDF, 결론, 규칙, 성적표, 한계

LIMIT = 1.5     # 유형별 진짜 손실 한도(%)
WARN = 1.0      # 1.0~1.5%는 주의(주황)
PROCS = ["CBCMP", "PC", "RMG"]
RED, ORANGE = COLORS["REAL"], "#F2994A"
PRED_DIR = Path(__file__).resolve().parents[2] / "data" / "predictions"

st.set_page_config(page_title="판정 기준", layout="wide")


@st.cache_data
def load_cv(proc, mtime):   # mtime: CSV를 다시 만들면 캐시도 새로 읽게
    p = pd.read_csv(PRED_DIR / f"pred_{proc}.csv", dtype={"묶음": str})
    assert {"거름", "규칙거름"} <= set(p.columns), f"pred_{proc}.csv에 거름·규칙거름 열이 필요합니다"
    return p[p["묶음"] != "시험"]     # 교차검증 묶음 1~5 (CBCMP만 시험 묶음이 따로 있음)


def 성적(d, c):
    진 = d["is_real"] == 1
    return {"REAL 재현율": (1 - d.loc[진, c].mean()) * 100, "FALSE 제거율": d.loc[~진, c].mean() * 100,
            "놓친 진짜": int(d.loc[진, c].sum()), "SEM 리뷰 감소": d[c].mean() * 100}


# 예측 CSV가 있는 공정은 CSV에서 계산, 없는 공정(RMG)은 정리본 숫자
cvs = {p: load_cv(p, (PRED_DIR / f"pred_{p}.csv").stat().st_mtime) for p in PROCS if (PRED_DIR / f"pred_{p}.csv").exists()}
sel = st.sidebar.radio("공정", ["전체"] + PROCS, key="p4_proc")
보기 = PROCS if sel == "전체" else [sel]


def 굵게(row):
    return ["font-weight: bold" if row.name.split("-")[0] == sel else ""] * len(row)


st.title("04. 판정 기준")
st.caption("이 모델을 믿고 걸러도 되나? 3공정을 같은 기준(결함유형마다 진짜 손실 1.5% 이하, 처음 보는 로트로 평가)으로 모았습니다.")

# ① 3공정 결론
st.subheader("① 3공정 결론")
st.table(결론.style.apply(굵게, axis=1))   # 긴 글이라 줄바꿈되는 표
st.caption("원인 가정은 모두 추정입니다 (결함유형 번호표·이미지로 확인 전).")

# ② 3공정 성적 (규칙 → 모델)
st.subheader("② 3공정 성적 (지금 규칙 → 모델)")
줄 = {}
for proc in PROCS:
    if proc in cvs:
        a, b = 성적(cvs[proc], "규칙거름"), 성적(cvs[proc], "거름")
        s = {"모델": 성적표[proc]["모델"], **{k: (a[k], b[k]) for k in a}}
    else:
        s = 성적표[proc]
    줄[proc] = {"모델": s["모델"],
               **{k: (f"{s[k][0]:.2f}% → {s[k][1]:.2f}%" if k == "REAL 재현율"
                      else f"{s[k][0]} → {s[k][1]}" if k == "놓친 진짜"
                      else f"{s[k][0]:.1f}% → {s[k][1]:.1f}%")
                  for k in ["REAL 재현율", "FALSE 제거율", "놓친 진짜", "SEM 리뷰 감소"]}}
st.dataframe(pd.DataFrame(줄).T.style.apply(굵게, axis=1), width="stretch")
st.caption("SEM 리뷰 감소 = 거른 후보 / 전체 후보. 공정마다 데이터·모델이 달라 공정끼리 순위를 매기지 않습니다. "
           "출처: CBCMP·PC 예측 CSV 교차검증 묶음 1~5 / RMG: RMG 모델링(다빈) 정리본")

# ③ 공정 × 결함유형 손실
st.subheader("③ 공정 × 결함유형 진짜 손실 (모델, %)")
손실 = {}
for proc, cv in cvs.items():
    for 제품, g in cv[cv["is_real"] == 1].groupby("제품"):
        손실[f"{proc}-{제품}"] = (g.groupby("결함유형")["거름"].mean() * 100).to_dict()
for proc in [p for p in PROCS if p not in cvs]:
    for t, _, v in PDF[proc]["유형"]:
        if v:   # 정리본에 %가 있는 칸만. "PC-B 1.60"처럼 앞에 이름이 붙으면 그 행
            행 = v.split()[0] if " " in v else proc
            손실.setdefault(행, {})[t] = float(v.split()[-1])
손실표 = pd.DataFrame(손실).T
손실표 = 손실표[sorted(손실표.columns)]
손실표.columns = [f"{int(c)}번" for c in 손실표.columns]


def 색(v):
    if pd.isna(v):
        return "color: #777"
    return f"color: {RED}; font-weight: bold" if v > LIMIT else f"color: {ORANGE}" if v >= WARN else ""


글표 = 손실표.map(lambda v: "–" if pd.isna(v) else f"{v:.2f}")   # st.dataframe은 na_rep 대신 None을 보여 줘서 글로 바꿈
st.dataframe(글표.style.apply(lambda col: [색(v) for v in 손실표[col.name]]).apply(굵게, axis=1), width="stretch")
st.caption(f"빨강 = {LIMIT}% 초과, 주황 = {WARN}~{LIMIT}%. – = 그 공정에 없는 유형이거나 정리본에 숫자가 없는 칸. "
           "CBCMP는 제품별 판정선을 나머지 4묶음에서 정해, 처음 보는 묶음에서는 1.5%를 넘는 칸이 생길 수 있습니다.")

# ④ 설명용 규칙 · ⑤ 한계
left, right = st.columns(2)
with left:
    st.subheader("④ 설명용 규칙")
    rows = []
    for proc in 보기:
        for 제품, 글 in 규칙[proc]:
            cv = cvs.get(proc)
            제거 = (f"{cv.loc[(cv['제품'] == 제품) & (cv['is_real'] == 0), '규칙거름'].mean() * 100:.1f}%"
                  if cv is not None and 제품 != "전체" else "–")
            rows.append({"공정·제품": f"{proc}-{제품}" if 제품 != "전체" else proc, "규칙 (둘 다 맞으면 가짜로 거름)": 글,
                         "규칙 FALSE 제거율": 제거})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("모델 대신 한 줄로 설명할 때 쓰는 규칙입니다. 판정은 모델로 합니다.")
with right:
    st.subheader("⑤ 한계 · 주의")
    st.markdown("\n".join(f"- **{proc}**: " + " / ".join(한계[proc]) for proc in 보기)
                + "\n- **공통**: 결함 원인 가정은 번호표·이미지로 확인 전 (추정)")
