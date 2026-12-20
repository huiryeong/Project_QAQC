"""반도체 결함 데이터 전처리 (팀 공통 기준).

작성: 윤다빈 · 리뷰 반영: 2026-12-07 · flag 4종·공정 내 표준화 추가: 박희령 2026-12-07
· 기준편차 0 처리·공정별 1픽셀·SNR log 방식: 윤다빈 2026-12-10

실행 방법: 원본 CSV를 data/반도체_결함_데이터_한글.csv 에 두고  python preprocess.py
결과: data/data_preprocessed_v2.csv (63,909행 × 68열)
※ 모델링 노트북이 읽는 data/data_preprocessed.csv는 preprocess_모델링.py가 만든다.

노트북에서 함수만 가져다 쓸 수도 있다.
    from preprocess import run_all, model_features
    df = run_all()                      # 모델링용: log_·pz_ 포함

EDA는 원래 단위로 해석해야 하므로 log 변환 전 단계까지만 쓴다. (2026-12-11 박희령)
    from preprocess import load_eda, eda_features
    df = load_eda()                     # EDA용: 원래 단위만 (log_·pz_ 없음)
"""
from pathlib import Path

import pandas as pd
import numpy as np

# 이 파일이 있는 폴더 기준 경로 → 누구 컴퓨터에서든 같은 위치로 동작
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'
RAW_FILE = DATA_DIR / '반도체_결함_데이터_한글.csv'
OUT_FILE = DATA_DIR / 'data_preprocessed_v2.csv'

PROCESS_ORDER = ['PC', 'RMG', 'CBCMP']   # 공정단계 코드 순서 (KB073100 → KB268900 → KB425000)
EDGE_THRESHOLD = 140_000                 # 엣지 기준 (µm). ※ 팀 결정 필요: 135mm vs 140mm

size_cols = ['가로길이', '세로길이', '검출면적']               # 0~1 근처 작은 값 → log(x + 1e-4)
log_cols = ['신호강도', '에너지값', '기준편차', '잡음정도', '상대강도',
            '영역잡음', '점형지수', '종횡비']                  # 큰 값 → log1p
ratio_cols = ['SNR']   # [2026-12-10] 1 근처 비율값 → log(x + 1e-4). log1p는 +1 때문에 왜도 1.56, 이 방식은 -0.30

# [2026-12-10] 공정별 1픽셀 눈금 (가로길이 최솟값). PC·CBCMP는 0.049/0.052 두 그룹이라 큰 쪽(0.052) 기준
PIXEL_1 = {'PC': 0.052, 'RMG': 0.066, 'CBCMP': 0.052}


# ── 1단계: 불러오기 ──────────────────────────
def load(path=RAW_FILE):
    return pd.read_csv(path, encoding='utf-8-sig')


# ── 2단계: 변수 정리 ──────────────────────────
def clean(df):
    df = df.drop(columns=['직경크기', '공정단계']).copy()          # 중복 변수 제거
    df['is_real'] = (df['불량여부'] == 'REAL').astype(int)        # 타깃: REAL=1, FALSE=0  [리뷰] y → is_real (좌표 y와 구분)
    df['웨이퍼키'] = df['공정명'] + '_' + df['배치번호'] + '_' + df['웨이퍼위치'].astype(str)
    df['고유키'] = df['웨이퍼키'] + '_' + df['검사순번'].astype(str)
    # [리뷰] 공정명을 모델에 넣을 수 있게 원-핫 인코딩 (원본 공정명 열은 그룹 분석용으로 유지)
    for p in PROCESS_ORDER:
        df[f'공정_{p}'] = (df['공정명'] == p).astype(int)
    return df


# ── 3단계: 표시(flag) 변수 ──────────────────────
def add_flags(df):
    df = df.copy()
    # ① 측정이상: 면적·신호강도·에너지 중 하나라도 0
    df['flag_측정이상'] = (df[['검출면적', '신호강도', '에너지값']] == 0).any(axis=1).astype(int)

    # ② 명도포화: 12bit 센서 최대값(4095)에 도달
    df['flag_명도포화'] = (df['명도수준'] >= 4095).astype(int)

    # ③ 크기이상치: log 변환 후 IQR 기준을 벗어남 (가로·세로·면적 중 하나라도)
    #    [리뷰] 공정마다 크기 분포가 달라서 IQR 기준을 공정별로 계산
    out = pd.Series(False, index=df.index)
    for c in size_cols:
        x = np.log(df[c] + 1e-4)   # 크기는 0~1 근처라 log1p는 효과가 거의 없음
        grp = x.groupby(df['공정명'])
        q1 = grp.transform(lambda s: s.quantile(0.25))
        q3 = grp.transform(lambda s: s.quantile(0.75))
        iqr = q3 - q1
        out |= (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)
    df['flag_크기이상치'] = out.astype(int)

    # ── [추가 2026-12-07] 데이터 전수 점검에서 나온 flag ──
    # ④ 약한신호: 0은 아니지만 문서 최소(신호강도 21, 에너지 39)보다 작음 → 384건, REAL 8% (0값보다 더 가짜 쪽)
    df['flag_약한신호'] = (((df['신호강도'] > 0) & (df['신호강도'] < 21)) |
                         ((df['에너지값'] > 0) & (df['에너지값'] < 39))).astype(int)

    # ⑤ 1픽셀: 가로·세로 모두 그 공정의 최소 눈금 1칸 → 크기로는 진짜/가짜를 가를 수 없는 구간
    #    [2026-12-10] 0.052 고정이면 RMG 1픽셀(0.066) 1,015건이 빠져서 공정별 눈금으로 수정 (PIXEL_1)
    #    ※ 의미가 공정마다 다름: PC 1픽셀은 거의 FALSE, CBCMP 1픽셀은 REAL 38% (99번·21번)
    tick = df['공정명'].map(PIXEL_1)
    df['flag_1픽셀'] = ((df['가로길이'] <= tick) & (df['세로길이'] <= tick)).astype(int)

    # ⑥ 극성불명: 신호극성 0 (73건, REAL 26%)
    df['flag_극성불명'] = (df['신호극성'] == 0).astype(int)

    # ⑦ 동일위치: 같은 웨이퍼에서 중심거리·방향각도가 똑같은 후보가 2개 (456쌍 912건, 87%가 CBCMP, REAL 77%)
    #    한 결함이 두 번 잡혔을 가능성 → 지우지 않고 표시만 (두 행의 측정값은 서로 다름)
    loc_key = ['웨이퍼키', '중심거리', '방향각도']
    df['flag_동일위치'] = df.duplicated(loc_key, keep=False).astype(int)

    # ⑧ [2026-12-10] 기준편차 0: 옆 칩과 비교를 못 한 값일 가능성 (RMG 446건, 86%가 가장자리)
    #    원본 기준편차는 0 그대로 두고, log_기준편차만 NaN 처리 (5단계)
    df['flag_기준편차0'] = (df['기준편차'] == 0).astype(int)
    return df


# ── 4단계: 파생변수 ──────────────────────────
def add_features(df):
    df = df.copy()
    # ① 신호 품질: 신호 대비 잡음 비율
    df['SNR'] = df['신호강도'] / df['잡음정도']

    # ② 모양: 채움률(바운딩 박스 대비 실제 면적), 종횡비(길쭉한 정도)
    df['채움률'] = df['검출면적'] / (df['가로길이'] * df['세로길이'])
    long_side = df[['가로길이', '세로길이']].max(axis=1)
    short_side = df[['가로길이', '세로길이']].min(axis=1)
    df['종횡비'] = long_side / short_side
    df['flag_면적불일치'] = (df['채움률'] > 1).astype(int)   # 면적 > 바운딩 박스: 측정 불일치

    # ③ 위치: 극좌표 → 직교좌표, 각도는 sin/cos (원형 변수)
    theta = np.deg2rad(df['방향각도'])
    df['좌표_x'] = df['중심거리'] * np.cos(theta)            # [리뷰] x / y좌표 → 좌표_x / 좌표_y
    df['좌표_y'] = df['중심거리'] * np.sin(theta)
    df['각도_sin'] = np.sin(theta)
    df['각도_cos'] = np.cos(theta)

    # ④ 엣지 구간
    df['엣지'] = (df['중심거리'] > EDGE_THRESHOLD).astype(int)

    # ⑤ 패치신호 음수 = 배경보다 약한 쪽 (3,445건, REAL 40%)  ※ 원래 add_log에 있던 것을 EDA에서도 쓰도록 이동
    df['패치음수'] = (df['패치신호'] < 0).astype(int)
    return df


# ── 5단계: log 변환 (원본은 유지, log_ 컬럼 추가) ────────
def add_log(df):
    df = df.copy()
    for c in size_cols:
        df[f'log_{c}'] = np.log(df[c] + 1e-4)
    for c in log_cols:
        df[f'log_{c}'] = np.log1p(df[c])
    for c in ratio_cols:
        df[f'log_{c}'] = np.log(df[c] + 1e-4)   # [2026-12-10] SNR: log1p → log(x + 1e-4)
    # [2026-12-10] 기준편차 0은 측정값이 아니라 비교 실패로 보고 NaN (flag_기준편차0으로 표시)
    #    → NaN을 못 받는 모델(로지스틱·RandomForest 등)은 채우기(impute)가 필요. LightGBM·HistGB는 그대로 가능
    df.loc[df['기준편차'] == 0, 'log_기준편차'] = np.nan
    df['slog_패치신호'] = np.sign(df['패치신호']) * np.log1p(df['패치신호'].abs())   # 음수 포함
    return df


# ── 5-2단계: 공정 내 표준화 (선택) ──────────────────────
# 공정마다 값의 기준선이 다름 (예: 명도 중앙값 CBCMP 911 / PC 2012 / RMG 2588)
# → 공정 안에서 평균 0, 표준편차 1로 맞춘 값을 pz_ 컬럼으로 추가. 통합 모델 실험용.
PZ_COLS = ['log_SNR', 'log_기준편차', 'slog_패치신호', '명도수준', 'log_잡음정도',
           'log_상대강도', 'log_검출면적', 'log_가로길이']


def add_process_norm(df):
    df = df.copy()
    for c in PZ_COLS:
        g = df.groupby('공정명')[c]
        df[f'pz_{c}'] = (df[c] - g.transform('mean')) / g.transform('std')
    return df


# ── 6단계: 모델 입력 컬럼 목록 ──────────────────────
def model_features(df, use_pz=False):
    """불량여부 예측에 쓸 컬럼 (키·타깃·누수·문자열·log 원본 제외).

    use_pz=True 이면 공정 내 표준화(pz_) 컬럼도 포함한다 (통합 모델 실험용).
    검사순번은 ID라서 제외 (단독 AUC 0.44로 약간의 정보가 있지만 의미가 불분명).
    """
    exclude = ['배치번호', '웨이퍼위치', '검사순번', '웨이퍼키', '고유키', '공정명',   # 키·문자열 [리뷰] 공정명 → 공정_ 원-핫으로 대체
               '결함유형', '불량여부', 'is_real',                              # 누수·타깃
               '제품',                                                        # add_product.py의 문자열 열 (모델에는 숫자 열 제품_B를 쓴다)
               '방향각도'] + size_cols + log_cols + ratio_cols + ['패치신호']    # sin/cos·log 버전으로 대체
    cols = [c for c in df.columns if c not in exclude]
    if not use_pz:
        cols = [c for c in cols if not c.startswith('pz_')]
    return cols


# ── EDA용 ──────────────────────────────────────
# EDA는 '원래 단위'로 보고 해석한다. log 변환·공정 내 표준화는 모델링(로지스틱·PCA 등)을 위한 것이라 여기서는 하지 않는다.
# 정리(중복 삭제·키·타깃)·flag·파생변수(SNR·좌표·엣지 등)는 원래 단위라서 EDA에 그대로 쓴다.
def load_eda(path=RAW_FILE):
    """EDA용 데이터: 1~4단계만 실행 (log_·pz_ 컬럼 없음)."""
    return add_features(add_flags(clean(load(path))))


def eda_features(df):
    """EDA에서 구분력·상관을 볼 숫자 변수 (원래 단위). 키·타깃·누수·공정 원-핫·flag 제외."""
    exclude = ['배치번호', '웨이퍼위치', '검사순번', '웨이퍼키', '고유키', '공정명',
               '결함유형', '불량여부', 'is_real', '방향각도', '엣지', '신호극성', '패치음수']
    return [c for c in df.columns
            if c not in exclude and not c.startswith(('flag_', '공정_', 'log_', 'slog_', 'pz_'))
            and pd.api.types.is_numeric_dtype(df[c])]


def run_all(path=RAW_FILE):
    """1~5단계(+공정 내 표준화)를 한 번에 실행해서 전처리된 데이터프레임을 돌려준다."""
    return add_process_norm(add_log(add_features(add_flags(clean(load(path))))))


if __name__ == '__main__':
    df = load()
    print(df.shape)

    df1 = clean(df)
    print('\n[2단계] 변수 정리')
    print(df1.shape)
    print(df1['is_real'].value_counts())
    print('웨이퍼 수:', df1['웨이퍼키'].nunique(), '/ 고유키 중복:', df1['고유키'].duplicated().sum())

    df2 = add_flags(df1)
    print('\n[3단계] 표시(flag) 변수')
    print(df2.shape)
    for f in ['flag_측정이상', 'flag_명도포화', 'flag_크기이상치',
              'flag_약한신호', 'flag_1픽셀', 'flag_극성불명', 'flag_동일위치', 'flag_기준편차0']:
        print(f'{f}: {df2[f].sum()}건 / REAL 비율 {df2.loc[df2[f] == 1, "is_real"].mean():.3f}')
    print(f'전체 REAL 비율: {df2["is_real"].mean():.3f}')

    df3 = add_features(df2)
    print('\n[4단계] 파생변수')
    print(df3.shape)
    print(df3[['SNR', '채움률', '종횡비']].describe().round(3))
    for f in ['flag_면적불일치', '엣지']:
        print(f'{f}: {df3[f].sum()}건 / REAL 비율 {df3.loc[df3[f] == 1, "is_real"].mean():.3f}')
    print('SNR 중앙값  REAL:', round(df3.loc[df3.is_real == 1, 'SNR'].median(), 3),
          '/ FALSE:', round(df3.loc[df3.is_real == 0, 'SNR'].median(), 3))

    df4 = add_log(df3)
    print('\n[5단계] log 변환')
    print(df4.shape)
    before = df4[size_cols + log_cols + ratio_cols].skew()
    after = df4[[f'log_{c}' for c in size_cols + log_cols + ratio_cols]].skew()
    after.index = before.index
    print(pd.DataFrame({'변환 전 왜도': before, '변환 후 왜도': after}).round(2))

    df4 = add_process_norm(df4)
    print('\n[5-2단계] 공정 내 표준화 (pz_ 컬럼, 모델 입력은 선택)')
    print(df4.shape, '/ pz 컬럼:', [c for c in df4.columns if c.startswith('pz_')])

    num = df4.select_dtypes('number')
    print('\n[6단계] 최종 점검')
    na = df4.isna().sum()
    print('결측값:', na.sum(), '(기준편차 0 → NaN 처리한 열만 있어야 정상)')
    print(na[na > 0].to_string())
    print('무한대값:', np.isinf(num).sum().sum())
    print('행 수 유지:', len(df4) == len(df))
    features = model_features(df4)
    print(f'\n모델 입력 변수 {len(features)}개 (pz_ 포함 시 {len(model_features(df4, use_pz=True))}개):')
    print(features)
    print('문자열 컬럼 포함 여부:', any(df4[c].dtype == object or str(df4[c].dtype) == 'str' for c in features))

    df4.to_csv(OUT_FILE, index=False, encoding='utf-8-sig')
    print('\n저장 완료:', OUT_FILE.name, df4.shape)
