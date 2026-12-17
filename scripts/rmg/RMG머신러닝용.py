"""
공정별 전처리 코드 (2팀 2진수, 2026-12-15)

구조
  [공통]  원본 읽기 → 웨이퍼 ID → 파생 특징 → 정답·로트·가장자리 → 머신러닝 특징
  [공정별] 그룹 나누기 + 진짜 불량 번호
           - RMG   : 제품 (띠 간격 넓은 / 좁은). 검사 조건이 0.066 하나뿐이라서
           - PC    : 검사 조건 (픽셀 0.049 / 0.052)
           - CBCMP : 검사 조건 (픽셀 0.049 / 0.052)

사용법
  python 전처리.py RMG   [원본 csv 경로] [저장할 csv 경로]
  python 전처리.py PC
  python 전처리.py CBCMP

출력 열
  wafer, 공정명, 배치번호, 웨이퍼위치, lot, g, 그룹, t, is9, edge, X, Y, 픽셀_검사조건 + 특징 24개
  - lot : 학습/테스트를 나눌 때 groups로 쓰는 값 (배치번호 "." 앞부분). 모델 입력에는 넣지 않는다.
  - g   : 그룹 코드 (RMG: 앞/뒤, PC·CBCMP: 0.049/0.052)
"""
import sys
import numpy as np
import pandas as pd

# ===============================================================
# 공정별 설정
# ===============================================================
CONFIG = {
    'RMG':   {'불량': [10, 20, 21, 39], '그룹': '제품(띠 간격)', '조건': [0.066]},
    'PC':    {'불량': [14, 17, 22, 28], '그룹': '검사 조건',     '조건': [0.049, 0.052]},
    'CBCMP': {'불량': [21, 39, 56, 99], '그룹': '검사 조건',     '조건': [0.049, 0.052]},
}

FEATURES = ['가로길이', '세로길이', '검출면적', '직경크기', '신호강도', '신호극성', '에너지값',
            '기준편차', '명도수준', '잡음정도', '중심거리', '각sin', '각cos', '정렬정도',
            '점형지수', '영역잡음', '상대강도', '활성지수', '패치신호',
            '가로칸', '세로칸', '종횡비', '채움률', 'SNR']


# ===============================================================
# [공통] 1. 원본 읽기 + 파생 특징
# ===============================================================
def load_common(src):
    d = pd.read_csv(src)

    # 웨이퍼 ID: 공정 + 배치번호 "전체" + 슬롯
    #   다른 공정과 같은 웨이퍼를 찾을 때도 이 방식 ("." 앞부분만 맞추면 다른 웨이퍼가 섞인다)
    d['wafer'] = d['공정명'] + '_' + d['배치번호'] + '_' + d['웨이퍼위치'].astype(str)

    # 픽셀 크기: 웨이퍼 안에서 가장 작은 가로길이 = 1칸
    #   (기존 코드와 같은 방식. 몇몇 웨이퍼는 1칸짜리 후보가 없어서 2칸 값이 잡힌다 → 아래 픽셀_검사조건 참고)
    d['px'] = d.groupby('wafer')['가로길이'].transform('min')
    d['가로칸'] = (d['가로길이'] / d['px']).round()
    d['세로칸'] = (d['세로길이'] / d['px']).round()
    d['종횡비'] = np.maximum(d['가로길이'], d['세로길이']) / np.minimum(d['가로길이'], d['세로길이'])
    d['채움률'] = d['검출면적'] / (d['가로길이'] * d['세로길이'])
    d['SNR'] = d['신호강도'] / d['잡음정도'].replace(0, np.nan)
    d['어두움'] = (d['신호극성'] < 0).astype(int)
    d['엣지'] = d['중심거리'] / 1000                      # mm

    ang = np.deg2rad(d['방향각도'])
    d['X'] = d['엣지'] * np.cos(ang)                       # mm
    d['Y'] = d['엣지'] * np.sin(ang)
    d['각sin'] = np.sin(ang)                               # 0도와 359도가 붙어 있으므로 sin·cos
    d['각cos'] = np.cos(ang)
    return d


# ===============================================================
# [공통] 2. 공정 고르기 + 정답·로트·가장자리
# ===============================================================
def select_process(d, proc):
    x = d[d['공정명'] == proc].copy()
    x['t'] = x['결함유형'].astype(int)
    x['is9'] = (x['t'] == 9).astype(int)                  # 정답: 9번(오검출)=1, 진짜 불량=0
    x['lot'] = x['배치번호'].astype(str).str.split('.').str[0]   # 나눌 때 groups (모델 입력 X)
    x['edge'] = x['중심거리'] > 140000                     # 맨 가장자리 (140mm 밖)

    # 검사 조건 픽셀: 2칸 값이 잡힌 웨이퍼(예: 0.132 = 2 x 0.066)를 원래 조건으로 맞춘다
    conds = np.array(CONFIG[proc]['조건'])
    def snap(px):
        k = np.maximum(np.round(px / conds), 1)
        return conds[np.argmin(np.abs(px / conds - k))]
    wpx = x.groupby('wafer')['px'].first().apply(snap)
    x['픽셀_검사조건'] = x['wafer'].map(wpx)
    return x


# ===============================================================
# [공정별] 3. 그룹 나누기
# ===============================================================
def strongest_period(v, lo, hi, step=0.02):
    periods = np.arange(lo, hi, step)
    power = [abs(np.exp(2j * np.pi * v / p).mean()) for p in periods]
    i = int(np.argmax(power))
    return power[i], periods[i]


def group_rmg(x):
    """RMG: 띠 간격으로 제품 나누기 (로트 단위).
    후보의 Y 좌표가 12mm 근처 주기와 23mm 근처 주기 중 어느 쪽으로 더 뚜렷하게 몰리는지 본다.
    12mm 쪽이 뚜렷한 로트(비율 > 1.2) = 좁은 간격 제품(칩이 큼)."""
    rows = []
    for w, g in x.groupby('wafer'):
        r12, _ = strongest_period(g['Y'].values, 11, 13.5)
        r23, _ = strongest_period(g['Y'].values, 21, 25)
        rows.append(dict(wafer=w, lot=g['lot'].iloc[0], ratio=r12 / r23))
    pitch = pd.DataFrame(rows)
    lot_ratio = pitch.groupby('lot')['ratio'].median()
    narrow = set(lot_ratio[lot_ratio > 1.2].index)
    x['g'] = np.where(x['lot'].isin(narrow), '뒤', '앞')
    x['그룹'] = np.where(x['g'] == '뒤', '좁은 간격', '넓은 간격')
    return x


def group_condition(x):
    """PC·CBCMP: 검사 조건(픽셀 크기)이 곧 그룹."""
    x['g'] = x['픽셀_검사조건'].map(lambda v: f'{v:.3f}')
    x['그룹'] = '픽셀 ' + x['g']
    return x


GROUPERS = {'RMG': group_rmg, 'PC': group_condition, 'CBCMP': group_condition}


# ===============================================================
# 실행
# ===============================================================
def preprocess(proc, src):
    d = load_common(src)
    x = select_process(d, proc)
    x = GROUPERS[proc](x)
    keep = ['wafer', '공정명', '배치번호', '웨이퍼위치', 'lot', 'g', '그룹', 't', 'is9', 'edge',
            'X', 'Y', '픽셀_검사조건'] + FEATURES
    return x[keep]


def summary(x, proc):
    print(f'== {proc}')
    print(f'행 {len(x):,} / 로트 {x.lot.nunique()} / 웨이퍼 {x.wafer.nunique()}')
    print(f'9번 {x.is9.sum():,} ({x.is9.mean():.1%}) / 진짜 불량 {(1 - x.is9).sum():,}')
    print('불량 번호별:', {k: int((x.t == k).sum()) for k in CONFIG[proc]['불량']})
    print('그룹별 웨이퍼:', x.groupby('그룹').wafer.nunique().to_dict())
    print('특징', len(FEATURES), '개')


if __name__ == '__main__':
    proc = sys.argv[1].upper() if len(sys.argv) > 1 else 'RMG'
    if proc not in CONFIG:
        sys.exit(f'공정 이름은 {list(CONFIG)} 중 하나')
    src = sys.argv[2] if len(sys.argv) > 2 else '반도체_결함_데이터_한글.csv'
    out = sys.argv[3] if len(sys.argv) > 3 else f'{proc}_전처리.csv'
    x = preprocess(proc, src)
    x.to_csv(out, index=False, encoding='utf-8-sig')
    print(f'저장: {out}')
    summary(x, proc)
