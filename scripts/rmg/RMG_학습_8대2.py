"""
RMG 학습 8 : 테스트 2 (로트 단위 5겹 교차검증)  — 윤다빈, 2026-12-15

입력: RMG_전처리.csv  (python 전처리.py RMG ... 로 만든 파일)
출력: RMG_8대2_결과.csv (모델별 성적), RMG_8대2_묶음별.csv (묶음별 성적)

사용법
  python RMG_학습_8대2.py [RMG_전처리.csv 경로]

나누는 방법
  - 로트(lot 열, 배치번호 "." 앞부분) 단위로 5묶음 → 매번 1묶음(20%) 테스트, 4묶음(80%) 학습
  - StratifiedGroupKFold: 같은 로트는 한쪽에만, 묶음마다 "제품 x 9번 여부" 비율이 비슷하게
  - 5번 돌려서 모든 행이 한 번씩 테스트가 된다 → 성적은 5번의 테스트 결과를 모아서 계산

기준값 (어디부터 9번으로 거를지)
  - 학습 80% 안에서 다시 로트 단위 3묶음으로 나눠 예측 → 그 예측으로 기준값 고르기
  - 조건: 10·20·21·39번 각각의 손실 <= 1.5% (목표 2%에 여유)  → 그 안에서 9번을 가장 많이 거르는 값
  - 테스트 20%는 기준값 고를 때 전혀 안 본다
"""
import sys, time, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
warnings.filterwarnings('ignore')

# ===============================================================
# 고정값 (여기만 바꾸면 된다)
# ===============================================================
SEED = 0            # 로트 섞는 순서
N_OUTER = 5         # 바깥 묶음 수 (5 = 학습 8 : 테스트 2)
N_INNER = 3         # 기준값 고를 때 안쪽 묶음 수
MAX_LOSS = 0.015    # 기준값 조건: 진짜 불량 유형별 손실 상한
REAL = [10, 20, 21, 39]
FEATURES = ['가로길이', '세로길이', '검출면적', '직경크기', '신호강도', '신호극성', '에너지값',
            '기준편차', '명도수준', '잡음정도', '중심거리', '각sin', '각cos', '정렬정도',
            '점형지수', '영역잡음', '상대강도', '활성지수', '패치신호',
            '가로칸', '세로칸', '종횡비', '채움률', 'SNR']

slog = FunctionTransformer(lambda a: np.sign(a) * np.log1p(np.abs(a)))
MODELS = {
    '로지스틱': lambda: make_pipeline(slog, StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
    '결정 나무 깊이4': lambda: DecisionTreeClassifier(max_depth=4, min_samples_leaf=100, class_weight={0: 5, 1: 1}, random_state=SEED),
    '결정 나무 깊이5': lambda: DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, class_weight={0: 5, 1: 1}, random_state=SEED),
    '부스팅 (sklearn)': lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                              min_samples_leaf=40, l2_regularization=1.0, random_state=SEED),
    'XGBoost': lambda: XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                                     min_child_weight=5, reg_lambda=1.0, tree_method='hist', n_jobs=8, random_state=SEED, verbosity=0),
    'LightGBM': lambda: LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=63, min_child_samples=40, subsample=0.8,
                                       subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=8, random_state=SEED, verbose=-1),
}
# LightGBM 설정 = 그리드서치(RMG_그리드서치_LGBM_8대2.py)에서 안쪽 손실 최저 조합 (12/15, 원래 0.05/31/40)
# 부스팅에 제품(0/1)을 특징으로 더 넣은 버전
MODELS['부스팅 + 제품'] = MODELS['부스팅 (sklearn)']

# ===============================================================
# 데이터
# ===============================================================
SRC = sys.argv[1] if len(sys.argv) > 1 else 'RMG_전처리.csv'
x = pd.read_csv(SRC)
x['제품코드'] = (x['g'] == '뒤').astype(int)          # 1 = 좁은 간격
y = x['is9'].values
t = x['t'].values
lot = x['lot'].values
narrow = x['제품코드'].values == 1
strat = x['제품코드'].values * 2 + y                  # 묶음 나눌 때 맞출 비율: 제품 x 9번 여부

outer = list(StratifiedGroupKFold(n_splits=N_OUTER, shuffle=True, random_state=SEED).split(x, strat, lot))
for k, (tr, te) in enumerate(outer):
    assert not set(lot[tr]) & set(lot[te])           # 같은 로트가 양쪽에 없는지 확인


# ===============================================================
# 기준값 고르기
# ===============================================================
def pick_threshold(p, types):
    """유형별 손실이 모두 MAX_LOSS 이하인 가장 낮은 기준값 (= 9번을 가장 많이 거름)"""
    cand = np.unique(np.quantile(p, np.linspace(0.3, 0.999, 300)))
    best = 1.01                                       # 조건을 못 맞추면 아무것도 안 거름
    for th in cand[::-1]:
        cut = p >= th
        if max(cut[types == k].mean() for k in REAL) <= MAX_LOSS:
            best = th
        else:
            break
    return best


def fit_rule(idx):
    """규칙: 점형지수 <= a 그리고 영역잡음 <= b. 학습 데이터에서 a, b를 찾는다."""
    d = x.iloc[idx]
    q1 = np.unique(np.quantile(d['점형지수'], np.linspace(0.02, 0.98, 49)))
    q2 = np.unique(np.quantile(d['영역잡음'], np.linspace(0.02, 0.98, 49)))
    is9 = d['is9'].values == 1; ty = d['t'].values
    m1 = {a: (d['점형지수'] <= a).values for a in q1}; m2 = {b: (d['영역잡음'] <= b).values for b in q2}
    best = (0, -np.inf, -np.inf)
    for a, ma in m1.items():
        for b, mb in m2.items():
            m = ma & mb; r9 = m[is9].mean()
            if r9 <= best[0]:
                continue
            if max(m[ty == k].mean() for k in REAL) <= MAX_LOSS:
                best = (r9, a, b)
    return best[1], best[2]


# ===============================================================
# 실행
# ===============================================================
def run_model(name):
    feats = FEATURES + (['제품코드'] if name == '부스팅 + 제품' else [])
    X = x[feats].values
    pred = np.zeros(len(x), bool); prob = np.full(len(x), np.nan); info = []
    for k, (tr, te) in enumerate(outer):
        if name == '규칙 (재학습)':
            a, b = fit_rule(tr)
            pred[te] = ((x['점형지수'].values[te] <= a) & (x['영역잡음'].values[te] <= b))
            info.append(f'{a:.2f}/{b:.2f}')
            continue
        if name == '규칙 (최종 고정 6.37/30.23)':
            pred[te] = ((x['점형지수'].values[te] <= 6.37) & (x['영역잡음'].values[te] <= 30.23))
            continue
        # 안쪽: 학습 80%를 로트 단위 3묶음으로 → 기준값
        inner = StratifiedGroupKFold(n_splits=N_INNER, shuffle=True, random_state=SEED + k)
        oof = np.zeros(len(tr))
        for itr, ite in inner.split(X[tr], strat[tr], lot[tr]):
            m = MODELS[name](); m.fit(X[tr][itr], y[tr][itr]); oof[ite] = m.predict_proba(X[tr][ite])[:, 1]
        th = pick_threshold(oof, t[tr])
        m = MODELS[name](); m.fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        prob[te] = p; pred[te] = p >= th; info.append(f'{th:.3f}')
    return pred, prob, info


def score(name, pred, prob, info):
    r = y == 0
    o = {'모델': name, '9번 제거%': pred[~r].mean() * 100, '불량 손실%': pred[r].mean() * 100}
    for k in REAL:
        o[f'{k}번 손실%'] = pred[t == k].mean() * 100
    o['최대 유형 손실%'] = max(o[f'{k}번 손실%'] for k in REAL)
    for g, msk in [('넓은', ~narrow), ('좁은', narrow)]:
        o[f'{g} 9번 제거%'] = pred[msk & ~r].mean() * 100
        o[f'{g} 불량 손실%'] = pred[msk & r].mean() * 100
        o[f'{g} 최대 유형%'] = max(pred[msk & (t == k)].mean() for k in REAL) * 100
    lots_loss = pd.Series(pred[r]).groupby(lot[r]).mean()
    o['손실>2% 로트'] = int((lots_loss > 0.02).sum())
    o['AUC'] = roc_auc_score(y, prob) if not np.isnan(prob).any() else np.nan
    o['AUC 넓은'] = roc_auc_score(y[~narrow], prob[~narrow]) if not np.isnan(prob).any() else np.nan
    o['AUC 좁은'] = roc_auc_score(y[narrow], prob[narrow]) if not np.isnan(prob).any() else np.nan
    fold9 = [pred[te][y[te] == 1].mean() * 100 for _, te in outer]
    o['묶음별 9번 제거% (최소~최대)'] = f'{min(fold9):.1f}~{max(fold9):.1f}'
    o['묶음별 기준값'] = ', '.join(info) if info else '-'
    return o, fold9


if __name__ == '__main__':
    print(f'데이터 {len(x):,}행 / 로트 {len(set(lot))} / 웨이퍼 {x.wafer.nunique()}')
    for k, (tr, te) in enumerate(outer):
        print(f'  묶음{k+1}: 테스트 로트 {len(set(lot[te]))}, 웨이퍼 {x.wafer.iloc[te].nunique()} '
              f'(좁은 간격 {x.iloc[te][narrow[te]].wafer.nunique()}), '
              f'행 {len(te):,} ({len(te)/len(x):.1%}), 9번 비율 {y[te].mean():.1%}')
    order = ['규칙 (최종 고정 6.37/30.23)', '규칙 (재학습)', '로지스틱', '결정 나무 깊이4', '결정 나무 깊이5',
             '부스팅 (sklearn)', '부스팅 + 제품', 'XGBoost', 'LightGBM']
    rows, folds, preds = [], [], {}
    for name in order:
        t0 = time.time()
        pred, prob, info = run_model(name)
        preds[name] = pred
        o, f9 = score(name, pred, prob, info); rows.append(o)
        folds.append({'모델': name, **{f'묶음{i+1}': v for i, v in enumerate(f9)}})
        print(f'{name}: 9번 제거 {o["9번 제거%"]:.1f}% / 손실 {o["불량 손실%"]:.2f}% ({time.time()-t0:.0f}s)', flush=True)
    R = pd.DataFrame(rows)
    R.to_csv('RMG_8대2_결과.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(folds).to_csv('RMG_8대2_묶음별.csv', index=False, encoding='utf-8-sig')
    pd.set_option('display.width', 320); pd.set_option('display.max_columns', 40)
    print(R.round(2).to_string())

    # -----------------------------------------------------------
    # 보고용 표: 제품별 REAL 재현율 / FALSE(9번) 제거율 / 놓친 불량 번호별 개수
    #   REAL 재현율 = 진짜 불량 중 SEM으로 보내는(거르지 않은) 비율 = 1 - 손실률
    #   손실률 = 진짜 불량 중 9번으로 잘못 걸러진 비율 (= 놓친 합계 / 진짜 불량 수)
    #   FALSE 제거율 = 9번 중 거른 비율
    #   놓친 N번 = 9번으로 잘못 걸러서 SEM에 안 가는 N번 불량 개수
    # -----------------------------------------------------------
    SHOW = {'규칙 (최종 고정 6.37/30.23)': '규칙 (점형≤6.37 & 영역≤30.23)', '로지스틱': '로지스틱',
            '결정 나무 깊이5': '결정 나무 (깊이 5)', '부스팅 (sklearn)': 'HistGradientBoosting',
            'XGBoost': 'XGBoost', 'LightGBM': 'LightGBM (최종)'}
    rep = []
    for prod, msk in [('넓은 간격', ~narrow), ('좁은 간격', narrow), ('전체', np.ones(len(x), bool))]:
        for name, show in SHOW.items():
            p = preds[name]; r = msk & (y == 0); f = msk & (y == 1)
            row = {'제품': prod, '방법': show,
                   'REAL 재현율': f'{(1 - p[r].mean()) * 100:.1f}%',
                   '손실률': f'{p[r].mean() * 100:.2f}%',
                   'FALSE 제거율': f'{p[f].mean() * 100:.1f}%'}
            for k in REAL:
                row[f'놓친 {k}번'] = int((p & msk & (t == k)).sum())
            row['놓친 합계'] = int((p & r).sum())
            rep.append(row)
    REP = pd.DataFrame(rep)
    REP.to_csv('RMG_8대2_보고표.csv', index=False, encoding='utf-8-sig')
    print(REP.to_string(index=False))
