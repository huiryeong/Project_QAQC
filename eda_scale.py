"""
EDA 그래프·숫자를 '원래 값'으로 보여주기 위한 도우미 (팀 공용)

원칙
- 분석은 원래 컬럼(예: 기준편차)으로 한다. log_ 컬럼은 모델링(로지스틱·PCA 등)용이다.
- 값이 심하게 쏠린 변수는 그래프 눈금 간격만 로그로 벌리고, 눈금 숫자는 원래 값으로 쓴다.
- log_ 값으로 적어 둔 기준값은 to_original()로 원래 값으로 바꿔 적는다.

사용 예 (notebooks 폴더에서)
    import sys; sys.path.append("..")
    from eda_scale import tv, orig_axis, to_original

    sns.histplot(data=df.assign(_v=tv(df, "패치신호")), x="_v", hue="판정")
    orig_axis(plt.gca(), "패치신호")          # 눈금: -1000, -100, ..., 1000
    to_original(6.5, "패치신호")              # 664.1 (slog_패치신호 ≤ 6.5 → 패치신호 ≤ 664)
"""
import numpy as np
import pandas as pd

# preprocess.py와 같은 변환식
TF = {
    "log1p": np.log1p,                                          # log(1 + 값)
    "size": lambda v: np.log(np.asarray(v, float) + 1e-4),       # 크기: log(값 + 0.0001)
    "slog": lambda v: np.sign(v) * np.log1p(np.abs(v)),          # 패치신호: 부호 유지
}
INV = {   # 거꾸로 되돌리는 식
    "log1p": np.expm1,
    "size": lambda v: np.exp(np.asarray(v, float)) - 1e-4,
    "slog": lambda v: np.sign(v) * np.expm1(np.abs(v)),
}
KIND = {
    "신호강도": "log1p", "에너지값": "log1p", "기준편차": "log1p", "잡음정도": "log1p",
    "상대강도": "log1p", "영역잡음": "log1p", "점형지수": "log1p", "SNR": "log1p", "종횡비": "log1p",
    "가로길이": "size", "세로길이": "size", "검출면적": "size",
    "패치신호": "slog",
}
TICKS = {
    "기준편차": [0, 10, 30, 70, 300, 1000, 3000], "상대강도": [10, 30, 100, 300, 1000, 3000],
    "신호강도": [10, 30, 100, 300, 1000, 3000], "에너지값": [10, 100, 1000, 10000],
    "잡음정도": [30, 100, 300, 1000, 3000], "영역잡음": [3, 10, 30, 100, 300],
    "점형지수": [1, 3, 10, 30], "SNR": [0.3, 1, 2, 5, 10, 30], "종횡비": [1, 2, 5, 10],
    "가로길이": [0.05, 0.1, 0.3, 1, 3], "세로길이": [0.05, 0.1, 0.3, 1, 3],
    "검출면적": [0.0001, 0.001, 0.01, 0.1, 1], "패치신호": [-1000, -100, -10, 0, 10, 100, 1000],
}


def tv(df, col):
    """원래 컬럼 col을 그래프용(로그 간격)으로 바꾼 Series. 원본 데이터는 그대로 둔다."""
    if col not in KIND:
        return df[col]
    return pd.Series(TF[KIND[col]](df[col]), index=df.index, name=col)   # 행 번호를 지켜서 불리언 선택이 되게


def orig_axis(ax, col, axis="x"):
    """tv()로 그린 축의 눈금 숫자를 원래 값으로 표시"""
    if col not in KIND:
        return
    with np.errstate(divide="ignore", invalid="ignore"):
        pos = TF[KIND[col]](np.array(TICKS[col], float))
    lim = ax.get_xlim() if axis == "x" else ax.get_ylim()
    lo, hi = min(lim), max(lim)
    keep = [(p, f"{t:g}") for p, t in zip(pos, TICKS[col]) if np.isfinite(p) and lo <= p <= hi]  # 그림 범위 안 눈금만
    (ax.set_xticks if axis == "x" else ax.set_yticks)([p for p, _ in keep], [t for _, t in keep])
    (ax.set_xlim if axis == "x" else ax.set_ylim)(lim)                                          # 범위는 그대로


def to_original(value, col):
    """log_/slog_ 값으로 정한 기준값을 원래 단위로 바꾼다. 예: to_original(6.5, '패치신호') → 664.1"""
    return float(INV[KIND[col]](value)) if col in KIND else value
