"""팀 공통 데이터 로딩·전처리 모듈.

모든 노트북은 이 모듈로 데이터를 불러와서 같은 기준으로 분석한다.

    from src.preprocess import load_raw, add_features, add_quality_flags

규칙
- 원본 데이터는 data/raw/반도체_결함_데이터_한글.csv 하나만 사용한다.
- 원본 값은 지우거나 덮어쓰지 않는다. 이상치·범위 이탈은 flag 열로 표시만 한다.
- '결함유형'은 SEM 리뷰 후에 붙는 값이라 '불량여부' 예측 입력으로 쓰지 않는다 (LEAKAGE_COLS).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "반도체_결함_데이터_한글.csv"

TARGET = "불량여부"           # REAL / FALSE
GROUP = "배치번호"            # 모델 학습·평가 분할 기준 (같은 로트가 양쪽에 섞이지 않게)
LEAKAGE_COLS = ["결함유형"]    # 예측 입력 금지 (9 = FALSE, 나머지 = REAL)
ID_COLS = ["공정단계", "공정명", "배치번호", "웨이퍼위치", "검사순번"]

# 변수 그룹 (과제 PDF 기준)
SIZE_COLS = ["가로길이", "세로길이", "직경크기", "검출면적"]
OPTICAL_COLS = ["신호강도", "신호극성", "에너지값"]
POSITION_COLS = ["중심거리", "방향각도"]
SIGNAL_QUALITY_COLS = ["기준편차", "명도수준", "잡음정도"]
CHARACTER_COLS = ["정렬정도", "점형지수", "영역잡음", "상대강도", "활성지수", "패치신호"]

# 공정 순서 (공정단계 코드 오름차순, 추정)
PROCESS_ORDER = ["PC", "RMG", "CBCMP"]

# 과제 PDF '컬럼별 상세 설명'에 적힌 범위 (예시 데이터 기준일 수 있음 → 강사님 확인 필요)
SPEC_RANGES = {
    "가로길이": (0.049, 4.467),
    "세로길이": (0.049, 4.467),
    "직경크기": (0.049, 4.467),
    "검출면적": (0.0, 15.7),
    "신호강도": (21, None),
}

WAFER_RADIUS_UM = 150_000   # 300mm 웨이퍼 반지름 (중심거리 단위 µm 추정)
EDGE_START_UM = 135_000     # 가장자리 구간 시작


def load_raw(path=RAW_PATH) -> pd.DataFrame:
    """원본 CSV를 불러오고 타입만 정리한다 (값은 바꾸지 않음)."""
    df = pd.read_csv(path)
    df["공정명"] = pd.Categorical(df["공정명"], categories=PROCESS_ORDER, ordered=True)
    df["is_real"] = (df[TARGET] == "REAL").astype(int)
    df["wafer_id"] = (
        df["공정명"].astype(str) + "_" + df["배치번호"].astype(str) + "_" + df["웨이퍼위치"].astype(str)
    )
    return df


def add_quality_flags(df: pd.DataFrame) -> pd.DataFrame:
    """명세 범위 이탈 여부를 flag 열로 추가한다. 값은 그대로 둔다."""
    out = df.copy()
    flag_cols = []
    for col, (lo, hi) in SPEC_RANGES.items():
        name = f"flag_범위이탈_{col}"
        out[name] = False
        if lo is not None:
            out[name] |= out[col] < lo
        if hi is not None:
            out[name] |= out[col] > hi
        flag_cols.append(name)
    out["flag_범위이탈"] = out[flag_cols].any(axis=1)
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """도메인 기반 파생 변수를 추가한다."""
    out = df.copy()
    # 신호 대 잡음비: 가짜 결함은 신호가 약함 (REAL 1.70 vs FALSE 1.09)
    out["snr"] = out["신호강도"] / out["잡음정도"].replace(0, np.nan)
    # 웨이퍼 좌표 (mm)
    r_mm = out["중심거리"] / 1000
    theta = np.deg2rad(out["방향각도"])
    out["x_mm"] = r_mm * np.cos(theta)
    out["y_mm"] = r_mm * np.sin(theta)
    out["is_edge"] = (out["중심거리"] >= EDGE_START_UM).astype(int)
    out["반경구간"] = pd.cut(
        out["중심거리"], [0, 50_000, 100_000, EDGE_START_UM, WAFER_RADIUS_UM],
        labels=["~50mm", "50~100mm", "100~135mm", "135mm~"], include_lowest=True,
    )
    # 각도는 0°와 359°가 이웃이므로 sin/cos로 표현
    out["angle_sin"] = np.sin(theta)
    out["angle_cos"] = np.cos(theta)
    # 크기: 오른쪽으로 크게 치우쳐 있어 log 변환
    for col in ["가로길이", "세로길이", "검출면적"]:
        out[f"log_{col}"] = np.log10(out[col].clip(lower=1e-4))
    # 길쭉한 정도 (스크래치 등 선 모양 결함)
    out["종횡비"] = out[["가로길이", "세로길이"]].max(axis=1) / out[["가로길이", "세로길이"]].min(axis=1).clip(lower=1e-4)
    return out


def load_processed() -> pd.DataFrame:
    """노트북에서 기본으로 쓰는 함수: 원본 + 품질 flag + 파생 변수."""
    return add_features(add_quality_flags(load_raw()))


def model_feature_cols(df: pd.DataFrame) -> list:
    """불량여부 예측에 써도 되는 숫자 변수 목록 (누수·식별자·중복 제외)."""
    exclude = set(LEAKAGE_COLS + ID_COLS + [TARGET, "is_real", "직경크기", "방향각도"])
    return [c for c in df.select_dtypes("number").columns if c not in exclude]
