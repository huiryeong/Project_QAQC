"""PC 공정 오검출(9번) 필터링 모델링 — 팀 공통 조건 최종 버전.

노션 「PC 모델링 정리 (팀 공통 조건)」의 Q1~Q7 표를 그대로 재현한다.

팀 공통 조건
- 데이터    : preprocess.run_all() (68열) + 제품(PC-A/PC-B) + 제품_B → 70열
- 정답      : is_real (REAL = 1, 9번 = 0). 결함유형은 입력에서 뺀다 (정답 유출)
- 입력 변수 : process_features(df, 'PC') — 공정 안에서 값이 하나뿐인 열 제외 + 제품_B
- 제품      : 모델은 하나, 제품_B로 구분 → 성적은 PC-A·B 따로
- 나누기    : 로트(배치번호) 단위 5묶음 (학습 8 : 평가 2). 같은 로트가 학습·평가에 같이 들어가지 않음
- 튜닝      : 그리드서치, GroupKFold(5), roc_auc, groups = 배치번호
- 판정선    : 0.5가 아님. 학습 묶음 안 GroupKFold(5) 예측에서
              "결함 유형마다 진짜 손실 ≤ 1.5%"를 지키며 가장 많이 거르는 선
- 비교 기준선: 지금 규칙 (EDA 기반, PC-A·B 다른 규칙). 같은 1.5% 규칙으로 학습 묶음에서 임계값

실행
    폴더 구성:  preprocess.py (팀 공통 전처리)
                pc_modeling.py (이 파일)
                data/반도체_결함_데이터_한글.csv
    python pc_modeling.py              # 전체 (약 10분)
    python pc_modeling.py --skip-tune  # 튜닝 생략, 노션에 적힌 최적값 사용 (약 5분)

결과: 화면 출력 + out/ 폴더 (표 CSV, results.json)

※ make_folds 는 팀 함수가 없어 같은 규칙(로트 단위, 묶음마다 PC-B 로트 고르게)으로 직접 구현했다.
※ 튜닝은 PC 전체로 1회 수행한다 (판정선과 달리 튜닝에는 평가 묶음이 섞여 있음 — 한계로 기록).
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from preprocess import run_all, model_features  # noqa: E402  (팀 공통 전처리)

OUT = BASE / 'out'
OUT.mkdir(exist_ok=True)

# ── 설정 ─────────────────────────────────────────────
N_FOLDS = 5            # 로트 5묶음 = 학습 8 : 평가 2
LOSS = 0.015           # 유형별 진짜 손실 한도 1.5%
LOSS_LOOSE = 0.02      # 참고용: 한도 2%
REAL_TYPES = [14, 17, 22, 28]   # PC REAL 결함 유형 (9번 = FALSE)
EDGE_MM = 140_000      # 가장자리 기준 (µm) — preprocess.EDGE_THRESHOLD 와 같음
SEED = 42
FINAL = 'LightGBM'     # 결론 모델

# PC-A/B 구분: 가로·세로길이의 측정 격자 (EDA, 배치 단위 다수결)
GRID = {'PC-A': 0.04966, 'PC-B': 0.05238}

# 지금 규칙 (EDA): 두 조건을 모두 만족하면 9번으로 보고 거름
RULES = {'PC-A': [('패치신호', '<='), ('SNR', '<=')],
         'PC-B': [('명도수준', '>='), ('패치신호', '<=')]}

# 튜닝 그리드 (--skip-tune 이면 TUNED 사용)
GRIDS = {
    '로지스틱 회귀': {'logisticregression__C': [0.1, 1, 10]},
    '의사결정나무': {'max_depth': [4, 6, 8, 10], 'min_samples_leaf': [1, 20]},
    '랜덤포레스트': {'n_estimators': [300], 'max_depth': [None, 12], 'min_samples_leaf': [1, 5]},
    'HistGradientBoosting': {'learning_rate': [0.05, 0.1], 'max_depth': [None, 6], 'max_iter': [300, 500]},
    'XGBoost': {'learning_rate': [0.05, 0.1], 'max_depth': [4, 6, 8], 'n_estimators': [300, 500]},
    'LightGBM': {'learning_rate': [0.05, 0.1], 'num_leaves': [15, 31, 63], 'n_estimators': [300, 500]},
}
TUNED = {  # 노션에 적힌 튜닝 결과
    '로지스틱 회귀': {'C': 1},
    '의사결정나무': {'max_depth': 8, 'min_samples_leaf': 20},
    '랜덤포레스트': {'n_estimators': 300, 'max_depth': 12, 'min_samples_leaf': 1},
    'HistGradientBoosting': {'learning_rate': 0.05, 'max_depth': None, 'max_iter': 300},
    'XGBoost': {'learning_rate': 0.05, 'max_depth': 8, 'n_estimators': 300},
    'LightGBM': {'learning_rate': 0.05, 'num_leaves': 31, 'n_estimators': 300},
}


def make_model(name, params=None):
    p = params or {}
    if name == '로지스틱 회귀':   # log_기준편차 NaN → 중앙값 채움
        return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                             LogisticRegression(max_iter=3000, **p))
    if name == '의사결정나무':
        return DecisionTreeClassifier(random_state=SEED, **p)
    if name == '랜덤포레스트':
        return RandomForestClassifier(random_state=SEED, n_jobs=-1, **p)
    if name == 'HistGradientBoosting':
        return HistGradientBoostingClassifier(random_state=SEED, **p)
    if name == 'XGBoost':
        return XGBClassifier(random_state=SEED, n_jobs=-1, eval_metric='logloss', **p)
    if name == 'LightGBM':
        return LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1, **p)
    raise ValueError(name)


# ── 데이터 준비 ───────────────────────────────────────
def split_ab(pc):
    """가로·세로길이가 어느 격자(0.049/0.052)의 정수배인지로 배치 단위 PC-A/B 판정."""
    hit = {k: (np.abs(pc['가로길이'] - np.round(pc['가로길이'] / s) * s) <= 0.0012) &
              (np.abs(pc['세로길이'] - np.round(pc['세로길이'] / s) * s) <= 0.0012)
           for k, s in GRID.items()}
    a = (hit['PC-A'] & ~hit['PC-B']).groupby(pc['배치번호']).sum()
    b = (hit['PC-B'] & ~hit['PC-A']).groupby(pc['배치번호']).sum()
    lot_prod = pd.Series(np.where(a >= b, 'PC-A', 'PC-B'), index=a.index)
    return pc['배치번호'].map(lot_prod)


def process_features(df, process):
    """공정 안에서 값이 하나뿐인 열은 빼고 제품_B는 넣는다."""
    d = df[df['공정명'] == process]
    cols = [c for c in model_features(df) if c not in ('제품', '제품_B') and d[c].nunique(dropna=False) > 1]
    return cols + ['제품_B']


def make_folds(d, n=N_FOLDS, seed=SEED):
    """로트 단위 n묶음. 제품별로 로트를 섞어 번갈아 배정 → 묶음마다 PC-B 로트 수가 고르게."""
    rng = np.random.default_rng(seed)
    fold_of = {}
    for prod in ['PC-A', 'PC-B']:
        lots = np.array(sorted(d.loc[d['제품'] == prod, '배치번호'].unique()))
        rng.shuffle(lots)
        for i, lot in enumerate(lots):
            fold_of[lot] = i % n
    f = d['배치번호'].map(fold_of).values
    return [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(n)]


# ── 판정선 · 규칙 ─────────────────────────────────────
def threshold_by_type(scores, types, loss=LOSS):
    """유형마다 진짜 손실 ≤ loss 를 지키는 가장 높은 판정선 (scores = REAL 확률)."""
    cands = []
    for ty in REAL_TYPES:
        s = np.sort(scores[types == ty])
        cands.append(s[int(np.floor(loss * len(s)))])
    return min(cands) - 1e-12


def rule_mask(d, rule, th):
    m = np.ones(len(d), bool)
    for (col, op), v in zip(rule, th):
        m &= (d[col] <= v).values if op == '<=' else (d[col] >= v).values
    return m   # True = 9번으로 보고 거름


def fit_rule(d, rule, loss=LOSS):
    """격자 탐색: 유형별 손실 ≤ loss 중 9번을 가장 많이 거르는 임계값."""
    t = d['결함유형'].values
    qs = np.linspace(0, 1, 61)
    c1 = np.unique(d[rule[0][0]].quantile(qs).values)
    c2 = np.unique(d[rule[1][0]].quantile(qs).values)
    best, best_th = -1, None
    for a in c1:
        for b in c2:
            m = rule_mask(d, rule, (a, b))
            if any((m & (t == ty)).sum() > np.floor(loss * (t == ty).sum()) for ty in REAL_TYPES):
                continue
            removed = (m & (t == 9)).sum()
            if removed > best:
                best, best_th = removed, (a, b)
    return best_th


# ── 평가 ─────────────────────────────────────────────
def summarize(t, keep):
    """keep = SEM으로 보냄. 거른 후보 = ~keep."""
    real = t != 9
    r = {'n': len(t), 'n_real': int(real.sum()), 'n_false': int((~real).sum()),
         'recall': float(keep[real].mean()), 'false_removal': float((~keep[~real]).mean()),
         'miss': int((~keep & real).sum()), 'sem_reduction': float((~keep).mean())}
    for ty in REAL_TYPES:
        n = int((t == ty).sum())
        r[f'miss_{ty}'] = int((~keep & (t == ty)).sum())
        r[f'loss_{ty}'] = r[f'miss_{ty}'] / n if n else 0.0
    r['worst_type'] = max(REAL_TYPES, key=lambda ty: r[f'loss_{ty}'])
    r['worst_loss'] = r[f"loss_{r['worst_type']}"]
    return r


def by_product(t, keep, prod):
    out = {'전체': summarize(t, keep)}
    for p in ['PC-A', 'PC-B']:
        m = prod == p
        out[p] = summarize(t[m], keep[m])
    return out


def evaluate_model(name, params, X, y, t, g, folds, losses=(LOSS,)):
    """묶음마다: 학습 묶음 안 GroupKFold(5) 예측으로 판정선 → 학습 묶음 전체로 학습 → 평가 묶음 판정."""
    keeps = {L: np.zeros(len(y), bool) for L in losses}
    score = np.zeros(len(y))
    thr = []
    for tr, te in folds:
        oof = np.zeros(len(tr))
        for itr, ite in GroupKFold(5).split(X.iloc[tr], y[tr], g[tr]):
            oof[ite] = make_model(name, params).fit(X.iloc[tr[itr]], y[tr[itr]]).predict_proba(X.iloc[tr[ite]])[:, 1]
        s = make_model(name, params).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        score[te] = s
        for L in losses:
            th = threshold_by_type(oof, t[tr], L)
            keeps[L][te] = s >= th
            if L == LOSS:
                thr.append(1 - th)   # 가짜 확률 기준선
    return keeps, score, thr


def evaluate_rule(pc, folds):
    keep = np.zeros(len(pc), bool)
    prod = pc['제품'].values
    for tr, te in folds:
        for p in ['PC-A', 'PC-B']:
            train_p = pc.iloc[tr][pc.iloc[tr]['제품'] == p]
            idx = te[prod[te] == p]
            keep[idx] = ~rule_mask(pc.iloc[idx], RULES[p], fit_rule(train_p, RULES[p]))
    return keep


def pct(x, d=1):
    return f'{x * 100:.{d}f}%'


def main(skip_tune=False):
    # Q1. 데이터
    df = run_all()
    pc = df[df['공정명'] == 'PC'].copy().reset_index(drop=True)
    pc['제품'] = split_ab(pc)
    pc['제품_B'] = (pc['제품'] == 'PC-B').astype(int)
    feats = process_features(pc, 'PC')
    X, y, t, g = pc[feats], pc['is_real'].values, pc['결함유형'].values, pc['배치번호'].values
    prod, edge = pc['제품'].values, (pc['중심거리'] > EDGE_MM).values
    folds = make_folds(pc, N_FOLDS)
    folds_alt = make_folds(pc, 10)   # 교차 확인용 (9:1)
    print(f'[Q1] {pc.shape[1]}열 · {len(pc):,}행 · 웨이퍼 {pc.groupby(["배치번호", "웨이퍼위치"]).ngroups}장 · '
          f'로트 {pc["배치번호"].nunique()}개 · 진짜 {y.sum():,} · 가짜 {(y == 0).sum():,} · 입력 {len(feats)}개')
    for p in ['PC-A', 'PC-B']:
        s = pc[pc['제품'] == p]
        print(f'     {p}: {s.groupby(["배치번호", "웨이퍼위치"]).ngroups}장 · {s["배치번호"].nunique()}로트 · 후보 {len(s):,}')
    print('     묶음별 PC-B 로트 수:', [int(pc.iloc[te].loc[pc.iloc[te]['제품'] == 'PC-B', '배치번호'].nunique()) for _, te in folds])

    # 튜닝
    params = {}
    for name, grid in GRIDS.items():
        if skip_tune:
            params[name] = TUNED[name]
            continue
        gs = GridSearchCV(make_model(name), grid, scoring='roc_auc', cv=GroupKFold(5), n_jobs=1).fit(X, y, groups=g)
        params[name] = {k.replace('logisticregression__', ''): v for k, v in gs.best_params_.items()}
        print(f'     튜닝 {name}: {params[name]} (CV AUC {gs.best_score_:.3f})')

    # 규칙 임계값 (전체 데이터 기준 최종값)
    rule_final = {p: fit_rule(pc[pc['제품'] == p], RULES[p]) for p in RULES}
    print('     지금 규칙:', {p: tuple(round(float(v), 2) for v in th) for p, th in rule_final.items()})

    # 모델 7종 평가
    keeps, scores, thrs, res = {}, {}, {}, {}
    for name in GRIDS:
        k, s, th = evaluate_model(name, params[name], X, y, t, g, folds, (LOSS, LOSS_LOOSE))
        keeps[name], scores[name], thrs[name] = k[LOSS], s, th
        res[name] = {'l15': by_product(t, k[LOSS], prod), 'l20': summarize(t, k[LOSS_LOOSE]),
                     'auc': float(roc_auc_score(y, s)), 'thr': th}
        print(f'     {name} 완료')
    keeps['지금 규칙'] = evaluate_rule(pc, folds)
    res['지금 규칙'] = {'l15': by_product(t, keeps['지금 규칙'], prod)}
    rule, fin = res['지금 규칙']['l15'], res[FINAL]['l15']

    # 결론
    print('\n=== 결론 ===')
    print(f"{FINAL}: 놓친 진짜 {rule['전체']['miss']} → {fin['전체']['miss']}개 · "
          f"9번 제거율 {pct(rule['전체']['false_removal'])} → {pct(fin['전체']['false_removal'])} "
          f"({fin['전체']['false_removal'] / rule['전체']['false_removal']:.2f}배) · "
          f"SEM 리뷰 감소 {pct(rule['전체']['sem_reduction'])} → {pct(fin['전체']['sem_reduction'])}")
    th = thrs[FINAL]
    print(f'판정선 (가짜 확률): 약 {np.median(th):.3f} 이상 거름 (묶음별 {min(th):.3f} ~ {max(th):.3f})')

    # Q2. 지금 규칙 vs 결론 모델 (+ 10묶음 교차 확인)
    k_alt, _, _ = evaluate_model(FINAL, params[FINAL], X, y, t, g, folds_alt)
    alt = by_product(t, k_alt[LOSS], prod)
    q2 = []
    for scope in ['전체', 'PC-A', 'PC-B']:
        q2.append({'범위': scope,
                   '지금 규칙': f"{pct(rule[scope]['false_removal'])} · {rule[scope]['miss']}개",
                   f'{FINAL} 5묶음(8:2)': f"{pct(fin[scope]['false_removal'])} · {fin[scope]['miss']}개",
                   f'{FINAL} 10묶음(9:1)': f"{pct(alt[scope]['false_removal'])} · {alt[scope]['miss']}개"})
    q2.append({'범위': '가장 많이 잃은 유형',
               **{col: f"{r['worst_type']}번 {pct(r['worst_loss'], 2)} ({r['miss_' + str(r['worst_type'])]}개)"
                  for col, r in [('지금 규칙', rule['전체']), (f'{FINAL} 5묶음(8:2)', fin['전체']),
                                 (f'{FINAL} 10묶음(9:1)', alt['전체'])]}})
    q2 = pd.DataFrame(q2)
    print('\n[Q2] 지금 규칙 vs 모델 (9번 제거율 · 놓친 진짜)\n', q2.to_string(index=False))

    # Q3. 판정선 0.5 vs 1.5%
    k05 = scores[FINAL] >= 0.5
    r05 = summarize(t, k05)
    q3 = pd.DataFrame([
        {'판정선': '0.5', '놓친 진짜': r05['miss'], '14번 손실': pct(r05['loss_14'], 2),
         '9번 제거율': pct(r05['false_removal']), '정확도': pct((k05.astype(int) == y).mean())},
        {'판정선': f'손실 한도 {LOSS * 100:.1f}%', '놓친 진짜': fin['전체']['miss'], '14번 손실': pct(fin['전체']['loss_14'], 2),
         '9번 제거율': pct(fin['전체']['false_removal']), '정확도': pct((keeps[FINAL].astype(int) == y).mean())}])
    print('\n[Q3] 판정선 0.5 vs 손실 한도\n', q3.to_string(index=False))

    # Q4. 같은 손실 비교 + 7종 표
    boost = ['HistGradientBoosting', 'XGBoost', 'LightGBM']
    points = sorted({res[n]['l15']['전체']['miss'] for n in boost} | {rule['전체']['miss']})
    q4a = []
    for N in points:
        row = {'잃는 진짜': N}
        for n in boost:
            s = scores[n]
            thr_n = np.sort(s[y == 1])[N]       # 진짜를 N개 잃는 선
            row[n] = pct((~(s >= thr_n))[y == 0].mean())
        vals = [float(row[n][:-1]) for n in boost]
        row['최대 차이'] = f'{max(vals) - min(vals):.1f}%p'
        q4a.append(row)
    q4a = pd.DataFrame(q4a)
    print('\n[Q4] 같은 손실에서 9번 제거율 (5묶음 평가 예측)\n', q4a.to_string(index=False))
    q4b = []
    for name in ['지금 규칙'] + list(GRIDS):
        r = res[name]['l15']['전체']
        q4b.append({'모델': name, '9번 제거율': pct(r['false_removal']), '놓친 진짜': r['miss'],
                    'SEM 리뷰 감소': pct(r['sem_reduction']),
                    '가장 많이 잃은 유형': f"{r['worst_type']}번 {pct(r['worst_loss'], 2)}" if r['miss'] else '—',
                    '한도 2%': f"{pct(res[name]['l20']['false_removal'])} · {res[name]['l20']['miss']}" if 'l20' in res[name] else '—',
                    'ROC-AUC': f"{res[name]['auc']:.3f}" if 'auc' in res[name] else '—'})
    q4b = pd.DataFrame(q4b)
    print('\n[Q4] 모델 7종 (한도 1.5%)\n', q4b.to_string(index=False))

    # Q5. 유형별 · 위치별
    q5a = []
    for p in ['PC-A', 'PC-B']:
        for name in ['지금 규칙', FINAL]:
            r = res[name]['l15'][p]
            q5a.append({'제품': p, '방법': name, 'REAL 재현율': pct(r['recall'], 2), '9번 제거율': pct(r['false_removal']),
                        '놓친 진짜 (14/17/22/28번)': f"{r['miss']} ({' / '.join(str(r[f'miss_{ty}']) for ty in REAL_TYPES)})"})
    q5a = pd.DataFrame(q5a)
    print('\n[Q5] 결함 유형별 누락\n', q5a.to_string(index=False))
    q5b = []
    for p in ['PC-A', 'PC-B']:
        for zone, zm in [('안쪽 (≤ 140mm)', ~edge), ('가장자리 (> 140mm)', edge)]:
            m = (prod == p) & zm
            kr, km = keeps['지금 규칙'], keeps[FINAL]
            q5b.append({'제품 · 위치': f'{p} {zone}', '9번 개수': int((m & (y == 0)).sum()),
                        '9번 제거율': f"{pct((~kr[m & (y == 0)]).mean())} → {pct((~km[m & (y == 0)]).mean())}",
                        '진짜 손실': f"{pct((~kr[m & (y == 1)]).mean())} → {pct((~km[m & (y == 1)]).mean())}",
                        '놓친 진짜': f"{int((~kr & m & (y == 1)).sum())} → {int((~km & m & (y == 1)).sum())}"})
    q5b = pd.DataFrame(q5b)
    print('\n[Q5] 웨이퍼 위치별 (규칙 → 모델)\n', q5b.to_string(index=False))

    # Q6. 로트별
    lots = pd.DataFrame({'lot': g, 'rule': (~keeps['지금 규칙']) & (y == 1), 'model': (~keeps[FINAL]) & (y == 1)}
                        ).groupby('lot').sum()
    top5_rule = lots.sort_values('rule', ascending=False).head(5)
    q6 = pd.DataFrame([
        {'항목': f'진짜를 하나도 안 놓친 로트 ({len(lots)}개 중)', '지금 규칙': int((lots.rule == 0).sum()),
         FINAL: int((lots.model == 0).sum())},
        {'항목': '규칙이 가장 많이 놓친 5개 로트에서 놓친 진짜', '지금 규칙': int(top5_rule.rule.sum()),
         FINAL: int(top5_rule.model.sum())},
        {'항목': '누락이 가장 많은 5개 로트에 몰린 개수',
         '지금 규칙': f"{int(lots.rule.sort_values(ascending=False).head(5).sum())} / {int(lots.rule.sum())}",
         FINAL: f"{int(lots.model.sort_values(ascending=False).head(5).sum())} / {int(lots.model.sum())}"}])
    print('\n[Q6] 로트별\n', q6.to_string(index=False))

    # Q7. 변수 중요도 (평가 묶음에서 섞었을 때 AUC 하락, 묶음 평균)
    imps = []
    for tr, te in folds:
        mdl = make_model(FINAL, params[FINAL]).fit(X.iloc[tr], y[tr])
        imps.append(permutation_importance(mdl, X.iloc[te], y[te], scoring='roc_auc', n_repeats=5,
                                           random_state=SEED, n_jobs=-1).importances_mean)
    q7 = pd.Series(np.mean(imps, 0), index=feats).sort_values(ascending=False).head(10).round(4)
    print('\n[Q7] 변수 중요도\n', q7.to_string())

    # 저장
    for name, tbl in [('Q2_규칙vs모델', q2), ('Q3_판정선', q3), ('Q4_같은손실', q4a), ('Q4_모델7종', q4b),
                      ('Q5_유형별', q5a), ('Q5_위치별', q5b), ('Q6_로트별', q6)]:
        tbl.to_csv(OUT / f'{name}.csv', index=False, encoding='utf-8-sig')
    q7.to_csv(OUT / 'Q7_변수중요도.csv', header=['중요도'], encoding='utf-8-sig')
    json.dump({'params': params, 'rule_final': {p: [float(v) for v in th] for p, th in rule_final.items()},
               'results': res, 'final_threshold_false_prob': thrs[FINAL]},
              open(OUT / 'results.json', 'w'), ensure_ascii=False, indent=1, default=str)
    print(f'\n저장 완료: {OUT}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-tune', action='store_true', help='튜닝 생략, 노션에 적힌 최적값 사용')
    main(ap.parse_args().skip_tune)