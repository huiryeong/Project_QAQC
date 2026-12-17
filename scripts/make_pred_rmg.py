"""RMG 예측 CSV 만들기 → data/predictions/pred_RMG.csv

근거: 윤다빈_RMG_머신러닝 브랜치 코드 그대로 (scripts/rmg/ 에 복사, 고치지 않음)
- 전처리·제품: RMG머신러닝용.py (제품 = 로트 단위 띠 간격, 넓은 간격 A 392 / 좁은 간격 B 75)
- 모델·판정선: RMG_학습_8대2.py 의 LightGBM. 로트 단위 5묶음, 판정선은 학습 80% 안쪽 3묶음에서 유형별 손실 1.5%
- 규칙거름: 정리본 최종 규칙 점형지수 ≤ 6.37 & 영역잡음 ≤ 30.23
실행: 저장소 폴더에서  python scripts/make_pred_rmg.py   (약 1분)
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "반도체_결함_데이터_한글.csv"
OUT = ROOT / "data" / "predictions" / "pred_RMG.csv"
sys.path[:0] = [str(ROOT / "scripts" / "rmg"), str(ROOT / "dashboard")]

import RMG머신러닝용 as prep  # noqa: E402

x = prep.preprocess("RMG", RAW)
tmp = Path(tempfile.mkdtemp()) / "RMG_전처리.csv"
x.to_csv(tmp, index=False, encoding="utf-8-sig")
sys.argv = ["RMG_학습_8대2.py", str(tmp)]   # shortcut: 조원 학습 코드가 import할 때 argv로 CSV를 읽음, 코드를 함수로 바꾸면 고칠 것
import RMG_학습_8대2 as T  # noqa: E402

# 원본과 행 순서가 같아야 고유키를 붙일 수 있다
from data import get_data  # noqa: E402
raw = get_data()
raw = raw[raw["공정명"] == "RMG"].reset_index(drop=True)
assert len(raw) == len(T.x) and (raw["배치번호"].values == T.x["배치번호"].values).all() \
    and (raw["결함유형"].values == T.x["t"].values).all(), "원본과 전처리 행 순서가 다르다"

# RMG_학습_8대2.run_model("LightGBM")과 같은 순서, 판정선을 반올림 없이 남기려고 풀어 씀
X = T.x[T.FEATURES].values
prob, 판정선, 묶음 = np.full(len(X), np.nan), np.full(len(X), np.nan), np.zeros(len(X), int)
for k, (tr, te) in enumerate(T.outer):
    inner = T.StratifiedGroupKFold(n_splits=T.N_INNER, shuffle=True, random_state=T.SEED + k)
    oof = np.zeros(len(tr))
    for itr, ite in inner.split(X[tr], T.strat[tr], T.lot[tr]):
        m = T.MODELS["LightGBM"](); m.fit(X[tr][itr], T.y[tr][itr]); oof[ite] = m.predict_proba(X[tr][ite])[:, 1]
    th = T.pick_threshold(oof, T.t[tr])
    m = T.MODELS["LightGBM"](); m.fit(X[tr], T.y[tr])
    prob[te], 판정선[te], 묶음[te] = m.predict_proba(X[te])[:, 1], th, k + 1

out = pd.DataFrame({
    "고유키": raw["고유키"], "공정명": "RMG", "제품": T.x["g"].map({"앞": "A", "뒤": "B"}),
    "배치번호": raw["배치번호"], "웨이퍼키": raw["웨이퍼키"], "결함유형": raw["결함유형"],
    "is_real": 1 - T.y, "묶음": 묶음, "가짜확률": prob, "판정선": 판정선,
    "거름": (prob >= 판정선).astype(int),
    "규칙거름": ((T.x["점형지수"] <= 6.37) & (T.x["영역잡음"] <= 30.23)).astype(int).values,
})


def 성적(c):
    진, 거름 = out["is_real"] == 1, out[c] == 1
    return (round((1 - 거름[진].mean()) * 100, 2), round(거름[~진].mean() * 100, 1), int((거름 & 진).sum()))


print("모델", 성적("거름"), "규칙", 성적("규칙거름"), "웨이퍼", out.groupby("제품")["웨이퍼키"].nunique().to_dict())
assert out[["제품", "가짜확률", "판정선"]].notna().all().all() and out["고유키"].is_unique
assert 성적("규칙거름") == (99.28, 25.6, 103), "정리본 규칙 숫자와 다르다"
assert 성적("거름")[0] == 99.45 and 성적("거름")[2] == 79, "정리본 모델 손실(79건)과 다르다"
assert (out["거름"] == (out["가짜확률"] > out["판정선"])).all(), "판정선과 같은 확률이 있으면 > / >= 결과가 달라진다"
out.to_csv(OUT, index=False)
print("저장:", OUT, len(out), "행")
