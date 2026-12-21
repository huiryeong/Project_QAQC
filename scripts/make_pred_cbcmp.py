"""CBCMP 예측 CSV 만들기 → data/predictions/pred_CBCMP.csv

근거: notebooks/10_CBCMP_모델링_방법비교.ipynb (석상필_모델링 브랜치) 2절·7절과 같은 방법
- 모델: HistGradientBoosting (제품 A/B 따로), 입력 27개, 분할 data/cbcmp_split.csv
- 학습 80%: 로트 단위 5묶음 OOF 점수. 판정선은 나머지 4묶음에서 유형별(21·39·56·99번) 손실 1.5%로 정함
- 시험 20%: 학습 80% 전체로 다시 학습, 판정선은 학습 80% OOF 점수에서 유형별 1.5%
- 규칙거름: 노트북 10 7절 규칙 (두 변수 조합, 유형별 1.5%). 학습 80%는 나머지 4묶음에서 찾은 규칙, 시험은 학습 80% 전체 규칙
실행: 저장소 폴더에서  python scripts/make_pred_cbcmp.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from preprocess_모델링 import run_all, model_features  # noqa: E402

손실한도 = 0.015
진짜유형 = [21, 39, 56, 99]
OUT = ROOT / "data" / "predictions" / "pred_CBCMP.csv"

df = run_all()
cb = df[df["공정명"] == "CBCMP"].copy()
한칸 = cb.groupby("웨이퍼키")["가로길이"].min().round(3)
cb["제품"] = cb["웨이퍼키"].map(한칸).map({0.049: "A", 0.052: "B"})
cb = cb.merge(pd.read_csv(ROOT / "data" / "cbcmp_split.csv")[["배치번호", "세트", "fold"]], on="배치번호", how="left")
assert cb["제품"].notna().all() and cb["세트"].notna().all()
입력 = [c for c in model_features(df) if not c.startswith("공정_") and c != "flag_명도포화"]
assert len(입력) == 27, len(입력)


def 모델():
    return HistGradientBoostingClassifier(class_weight="balanced", random_state=42)


def 기준값_유형별(d):
    """진짜 유형마다 점수 하위 1.5% 위치를 구하고 가장 낮은 값 (이보다 낮으면 거름)"""
    진 = d[d["is_real"] == 1]
    return min(np.sort(진.loc[진["결함유형"] == t, "점수"].to_numpy())[int((진["결함유형"] == t).sum() * 손실한도)]
               for t in 진짜유형 if (진["결함유형"] == t).any())


규칙변수 = ["검출면적", "가로길이", "신호강도", "에너지값", "기준편차", "상대강도", "SNR", "점형지수", "영역잡음", "잡음정도", "명도수준"]


def 규칙찾기_유형별(d):
    """노트북 10 7절 그대로: '변수1 ≤ a 이고 변수2 < b 이면 가짜' 중 진짜 유형마다 손실 1.5% 이하로 가짜를 가장 많이 거르는 것"""
    진짜 = d["is_real"].to_numpy() == 1
    유형 = d["결함유형"].to_numpy()
    허용 = {t: int((유형 == t).sum() * 손실한도) for t in 진짜유형 if (유형 == t).any()}
    방향 = {v: 1 if d.loc[진짜, v].median() > d.loc[~진짜, v].median() else -1 for v in 규칙변수}
    값 = {v: d[v].to_numpy() * 방향[v] for v in 규칙변수}
    최고 = (-1, None)
    for v1 in 규칙변수:
        for a in np.unique(np.quantile(값[v1], np.linspace(0.05, 0.95, 19))):
            안 = 값[v1] <= a
            for v2 in 규칙변수:
                if v2 == v1:
                    continue
                b = np.inf
                for t, h in 허용.items():
                    유형값 = np.sort(값[v2][안 & (유형 == t)])
                    if h < len(유형값):
                        b = min(b, 유형값[h])
                거름 = 안 & (값[v2] < b)
                if 거름[~진짜].sum() > 최고[0]:
                    최고 = (거름[~진짜].sum(), (v1, a, v2, b))
    v1, a, v2, b = 최고[1]
    return v1, a, 방향[v1], v2, b, 방향[v2]


def 규칙적용(d, r):
    v1, a, s1, v2, b, s2 = r     # 부호를 맞춘 값으로 비교 (노트북의 ≤/≥, </> 와 같음)
    return ((d[v1] * s1 <= a) & (d[v2] * s2 < b)).astype(int)


cb["규칙거름"] = -1
for 제품, d in cb[cb["세트"] == "train"].groupby("제품"):
    for k in range(5):
        검사 = d[d["fold"] == k]
        cb.loc[검사.index, "규칙거름"] = 규칙적용(검사, 규칙찾기_유형별(d[d["fold"] != k]))
    t = cb[(cb["세트"] == "test") & (cb["제품"] == 제품)]
    최종 = 규칙찾기_유형별(d)
    cb.loc[t.index, "규칙거름"] = 규칙적용(t, 최종)
    print(f"{제품} 최종 규칙: {최종[0]} {'≤' if 최종[2] == 1 else '≥'} {최종[1] * 최종[2]:.4g} & "
          f"{최종[3]} {'<' if 최종[5] == 1 else '>'} {최종[4] * 최종[5]:.4g}")

cb["점수"] = np.nan    # 진짜일 확률 (predict_proba[:, 1])
cb["기준"] = np.nan
for 제품, d in cb[cb["세트"] == "train"].groupby("제품"):
    for k in range(5):     # 1) 처음 보는 묶음에 매긴 점수
        연습, 검사 = d[d["fold"] != k], d[d["fold"] == k]
        cb.loc[검사.index, "점수"] = 모델().fit(연습[입력], 연습["is_real"]).predict_proba(검사[입력])[:, 1]
    d = cb.loc[d.index]
    for k in range(5):     # 2) 판정선은 나머지 4묶음의 점수로
        cb.loc[d.index[d["fold"] == k], "기준"] = 기준값_유형별(d[d["fold"] != k])
    t = cb.index[(cb["세트"] == "test") & (cb["제품"] == 제품)]   # 3) 시험: 학습 80% 전체로
    cb.loc[t, "점수"] = 모델().fit(d[입력], d["is_real"]).predict_proba(cb.loc[t, 입력])[:, 1]
    cb.loc[t, "기준"] = 기준값_유형별(d)

assert cb[["점수", "기준"]].notna().all().all()
거름 = cb["점수"] < cb["기준"]     # 노트북과 같은 비교 (진짜 확률이 판정선보다 낮으면 거름)
out = pd.DataFrame({
    "고유키": cb["고유키"], "공정명": cb["공정명"], "제품": cb["제품"], "배치번호": cb["배치번호"],
    "웨이퍼키": cb["웨이퍼키"], "결함유형": cb["결함유형"], "is_real": cb["is_real"],
    "묶음": np.where(cb["세트"] == "test", "시험", (cb["fold"].astype(int) + 1).astype(str)),
    "가짜확률": 1 - cb["점수"], "판정선": 1 - cb["기준"], "거름": 거름.astype(int), "규칙거름": cb["규칙거름"],
})

# 자기 검사: 노트북 10 7절 숫자가 다시 나오는가
def 성적(d, c="거름"):
    진 = d["is_real"] == 1
    return (round((1 - d.loc[진, c].mean()) * 100, 2), round(d.loc[~진, c].mean() * 100, 1),
            int(d.loc[진, c].sum()), int((d[c].astype(bool) & (d["결함유형"] == 99)).sum()))

cv, te = 성적(out[out["묶음"] != "시험"]), 성적(out[out["묶음"] == "시험"])
print("교차검증 80%:", cv, "/ 시험 20%:", te, " (재현율, 제거율, 놓친 진짜, 그중 99번)")
assert cv == (99.48, 58.7, 76, 50), cv
assert te == (99.44, 60.6, 22, 18), te
rcv, rte = 성적(out[out["묶음"] != "시험"], "규칙거름"), 성적(out[out["묶음"] == "시험"], "규칙거름")
print("규칙 교차검증:", rcv, "/ 규칙 시험:", rte)
assert rcv[:3] == (99.20, 33.6, 117), rcv
assert out["규칙거름"].isin([0, 1]).all()
assert out["고유키"].is_unique and len(out) == len(cb)
assert (out["거름"] == (out["가짜확률"] > out["판정선"])).all(), "1 - p로 바꿔도 같은 판정이어야 함"

OUT.parent.mkdir(exist_ok=True)
out.to_csv(OUT, index=False)
print("저장:", OUT.relative_to(ROOT), len(out), "행")
