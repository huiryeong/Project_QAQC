"""제품 A·B 열 추가 (팀 공통)

전처리된 데이터(preprocess.py 결과)에 웨이퍼 단위 제품 열을 붙인다.

제품을 정하는 법
- PC, CBCMP: 검사 조건(픽셀 크기)으로 정한다. 0.049 = 제품 A, 0.052 = 제품 B
  (튜터·팀 확인: 같은 공정 안에서 검사 조건 2개 = 제품 2개)
- RMG: 검사 조건이 하나(0.066)라서 스캔 간격으로 정한다.
  웨이퍼마다 결함 y좌표의 반복 간격을 재고(12mm 근처 = B, 20·22.6mm 근처 = A),
  제품은 로트 단위로 바뀌므로 로트 안 다수결로 그 로트의 모든 웨이퍼에 같은 제품을 준다.
- 픽셀 크기는 데이터에 열이 없어서, 웨이퍼별 가로길이 값이 어느 픽셀 크기의 정수배인지로 잰다.

추가되는 열
- 제품: "A" 또는 "B" (그룹별 성적을 낼 때 쓴다)
- 제품_B: 0 또는 1 (모델 입력용)

사용법
    from add_product import add_product
    df = add_product(df, raw_csv="data/반도체_결함_데이터_한글.csv")

df에 공정명, 배치번호, 웨이퍼위치 열이 남아 있어야 한다 (팀 전처리는 키 열을 남겨 둔다).
"""
import numpy as np
import pandas as pd

KEYS = ["공정명", "배치번호", "웨이퍼위치"]
PERIODS = np.arange(8, 32.0001, 0.05)          # 살펴볼 간격 후보 (mm)
PIXEL_TO_PRODUCT = {0.049: "A", 0.052: "B"}    # PC, CBCMP


def _best_pitch(y_mm):
    """y좌표가 가장 강하게 반복되는 간격(mm)과 그 강도 R(0~1)."""
    phase = np.exp(2j * np.pi * y_mm[None, :] / PERIODS[:, None])
    r = np.abs(phase.mean(axis=1))
    k = int(r.argmax())
    return PERIODS[k], r[k]


PIXEL_CANDIDATES = (0.049, 0.052, 0.066)        # 데이터에 있는 검사 조건 3개


def _pixel(widths):
    """가로길이 값들이 어느 픽셀 크기의 정수배에 가장 잘 맞는지로 픽셀 크기를 정한다.
    (최솟값만 보면 1화소 결함이 없는 웨이퍼에서 2화소 값이 잡힌다)"""
    x = np.asarray(widths, dtype=float)
    x = x[x > 0]
    err = [np.abs(x / c - np.round(x / c)).mean() for c in PIXEL_CANDIDATES]
    return PIXEL_CANDIDATES[int(np.argmin(err))]


def product_table(raw_csv):
    """웨이퍼마다 픽셀 크기, 스캔 간격, 제품을 정한 표 (웨이퍼 1장 = 1행)."""
    raw = pd.read_csv(raw_csv, usecols=KEYS + ["가로길이", "중심거리", "방향각도"], encoding="utf-8-sig")
    raw["y_mm"] = raw["중심거리"] / 1000 * np.sin(np.deg2rad(raw["방향각도"]))

    rows = []
    for key, g in raw.groupby(KEYS, sort=False):
        pitch, strength = _best_pitch(g["y_mm"].to_numpy())
        rows.append((*key, _pixel(g["가로길이"]), pitch, strength))
    t = pd.DataFrame(rows, columns=KEYS + ["픽셀", "스캔간격_mm", "주기강도"])
    t["간격_추정"] = np.where(t["스캔간격_mm"] < 15, "B", "A")

    # PC, CBCMP: 검사 조건(픽셀)으로
    t["제품"] = t["픽셀"].map(PIXEL_TO_PRODUCT)

    # RMG: 로트 안 다수결 (동률이면 B: 수가 적은 제품을 놓치지 않으려고)
    rmg = t["공정명"] == "RMG"
    share_b = t[rmg].groupby("배치번호")["간격_추정"].apply(lambda s: (s == "B").mean())
    lot_product = np.where(share_b >= 0.5, "B", "A")
    t.loc[rmg, "제품"] = t.loc[rmg, "배치번호"].map(dict(zip(share_b.index, lot_product)))

    if t["제품"].isna().any():
        missing = t[t["제품"].isna()][KEYS + ["픽셀"]]
        raise ValueError(f"제품을 정하지 못한 웨이퍼가 있다 (픽셀 값 확인):\n{missing}")
    return t


def add_product(df, raw_csv):
    """df에 제품, 제품_B 열을 붙여서 돌려준다. 행 수는 그대로다."""
    t = product_table(raw_csv)[KEYS + ["제품"]]
    n = len(df)
    out = df.merge(t, on=KEYS, how="left", validate="many_to_one")
    assert len(out) == n, "합치는 중에 행 수가 바뀌었다"
    if out["제품"].isna().any():
        raise ValueError("제품이 비어 있는 행이 있다: 키 열(공정명, 배치번호, 웨이퍼위치) 값을 확인")
    out["제품_B"] = (out["제품"] == "B").astype(int)
    return out


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/반도체_결함_데이터_한글.csv"
    t = product_table(path)
    print("공정별 웨이퍼 수 (제품 A / B)")
    print(pd.crosstab(t["공정명"], t["제품"], margins=True))
    print("\n공정별 로트 수 (제품 A / B)")
    print(t.drop_duplicates(["공정명", "배치번호"]).pipe(lambda x: pd.crosstab(x["공정명"], x["제품"])))
    print("\n확인: 픽셀(PC·CBCMP)로 정한 제품과 스캔 간격 추정이 일치하는 비율")
    pc_cb = t[t["공정명"] != "RMG"]
    print(pc_cb.groupby("공정명").apply(lambda g: round((g["제품"] == g["간격_추정"]).mean() * 100, 1)))
