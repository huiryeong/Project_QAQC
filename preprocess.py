"""반도체 결함 데이터 전처리.

실행 방법: 원본 CSV를 data/data.csv 에 두고  python preprocess.py
결과: data/data_preprocessed.csv (63,909행 × 51열)
"""
from pathlib import Path

import pandas as pd
import numpy as np

# 이 파일이 있는 폴더 기준 경로 → 누구 컴퓨터에서든 같은 위치로 동작
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'

df = pd.read_csv(DATA_DIR / 'data.csv', encoding='utf-8-sig')
print(df.shape)
print(df.head())

# ── 2단계: 변수 정리 ──────────────────────────
def clean(df):
    df = df.drop(columns=['직경크기', '공정단계']).copy()          # 중복 변수 제거
    df['y'] = (df['불량여부'] == 'REAL').astype(int)              # 타깃: REAL=1, FALSE=0
    df['웨이퍼키'] = df['공정명'] + '_' + df['배치번호'] + '_' + df['웨이퍼위치'].astype(str)
    df['고유키'] = df['웨이퍼키'] + '_' + df['검사순번'].astype(str)
    return df

df1 = clean(df)

print('\n[2단계] 변수 정리')
print(df1.shape)
print(df1['y'].value_counts())
print('웨이퍼 수:', df1['웨이퍼키'].nunique(), '/ 고유키 중복:', df1['고유키'].duplicated().sum())

# ── 3단계: 표시(flag) 변수 ──────────────────────
def add_flags(df):
    df = df.copy()
    # ① 측정이상: 면적·신호강도·에너지 중 하나라도 0
    df['flag_측정이상'] = (df[['검출면적', '신호강도', '에너지값']] == 0).any(axis=1).astype(int)

    # ② 명도포화: 12bit 센서 최대값(4095)에 도달
    df['flag_명도포화'] = (df['명도수준'] >= 4095).astype(int)

    # ③ 크기이상치: log 변환 후 IQR 기준을 벗어남 (가로·세로·면적 중 하나라도)
    out = np.zeros(len(df), dtype=bool)
    for c in ['가로길이', '세로길이', '검출면적']:
        x = np.log(df[c] + 1e-4)   # 크기는 0~1 근처라 log1p는 효과가 거의 없음
        q1, q3 = x.quantile([0.25, 0.75])
        iqr = q3 - q1
        out |= (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)
    df['flag_크기이상치'] = out.astype(int)
    return df

df2 = add_flags(df1)

print('\n[3단계] 표시(flag) 변수')
print(df2.shape)
flags = ['flag_측정이상', 'flag_명도포화', 'flag_크기이상치']
for f in flags:
    print(f'{f}: {df2[f].sum()}건 / REAL 비율 {df2.loc[df2[f] == 1, "y"].mean():.3f}')
print(f'전체 REAL 비율: {df2["y"].mean():.3f}')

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
    df['x'] = df['중심거리'] * np.cos(theta)
    df['y좌표'] = df['중심거리'] * np.sin(theta)
    df['각도_sin'] = np.sin(theta)
    df['각도_cos'] = np.cos(theta)

    # ④ 엣지 구간: 중심에서 140mm 초과
    df['엣지'] = (df['중심거리'] > 140000).astype(int)
    return df

df3 = add_features(df2)

print('\n[4단계] 파생변수')
print(df3.shape)
print(df3[['SNR', '채움률', '종횡비']].describe().round(3))
for f in ['flag_면적불일치', '엣지']:
    print(f'{f}: {df3[f].sum()}건 / REAL 비율 {df3.loc[df3[f] == 1, "y"].mean():.3f}')
print('SNR 중앙값  REAL:', round(df3.loc[df3.y == 1, 'SNR'].median(), 3),
      '/ FALSE:', round(df3.loc[df3.y == 0, 'SNR'].median(), 3))

# ── 5단계: log 변환 (원본은 유지, log_ 컬럼 추가) ────────
size_cols = ['가로길이', '세로길이', '검출면적']               # 0~1 근처 작은 값 → log(x + 1e-4)
log_cols = ['신호강도', '에너지값', '기준편차', '잡음정도', '상대강도',
            '영역잡음', '점형지수', 'SNR', '종횡비']           # 큰 값 → log1p

def add_log(df):
    df = df.copy()
    for c in size_cols:
        df[f'log_{c}'] = np.log(df[c] + 1e-4)
    for c in log_cols:
        df[f'log_{c}'] = np.log1p(df[c])
    df['slog_패치신호'] = np.sign(df['패치신호']) * np.log1p(df['패치신호'].abs())   # 음수 포함
    return df

df4 = add_log(df3)

print('\n[5단계] log 변환')
print(df4.shape)
before = df4[size_cols + log_cols].skew()
after = df4[[f'log_{c}' for c in size_cols + log_cols]].skew()
after.index = before.index
print(pd.DataFrame({'변환 전 왜도': before, '변환 후 왜도': after}).round(2))

# ── 6단계: 최종 점검 + 저장 ──────────────────────
# ① 최종 점검
num = df4.select_dtypes('number')
print('\n[6단계] 최종 점검')
print('결측값:', df4.isna().sum().sum())
print('무한대값:', np.isinf(num).sum().sum())
print('행 수 유지:', len(df4) == len(df))

# ② 모델 입력 컬럼 목록 (키·타깃·누수·log 원본 제외)
exclude = ['배치번호', '웨이퍼위치', '검사순번', '웨이퍼키', '고유키',   # 키
           '결함유형', '불량여부', 'y',                              # 누수·타깃
           '방향각도'] + size_cols + log_cols + ['패치신호']           # sin/cos·log 버전으로 대체
features = [c for c in df4.columns if c not in exclude]
print(f'\n모델 입력 변수 {len(features)}개:')
print(features)

# ③ 저장
df4.to_csv(DATA_DIR / 'data_preprocessed.csv', index=False, encoding='utf-8-sig')
print('\n저장 완료: data_preprocessed.csv', df4.shape)