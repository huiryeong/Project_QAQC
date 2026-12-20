"""RMG LightGBM 그리드서치 (로트 단위 학습 8 : 테스트 2) — 윤다빈, 2026-12-15
사용법: python RMG_그리드서치_LGBM_8대2.py [RMG_전처리.csv]   (RMG_학습_8대2.py가 같은 폴더에 있어야 함)

- 바깥: 로트 단위 5묶음 (RMG_학습_8대2.py와 같은 나누기)
- 조합마다: 학습 80% 안에서 로트 3묶음 → 기준값(유형별 손실 1.5% 이하) → 안쪽 손실·9번 제거
- 조합 고르기: 안쪽 손실이 가장 낮은 조합 (같으면 9번 제거가 높은 쪽)  ← 손실 최저 우선 원칙
- 테스트 20%는 조합 고를 때 안 본다. 조합별 테스트 성적은 참고용으로만 같이 저장
출력: RMG_그리드서치_LGBM_결과.csv (조합별), RMG_그리드서치_LGBM_선택.csv (묶음별 선택 + 최종 성적)
"""
import itertools, time, pickle
import sys; sys.argv = ['x', sys.argv[1] if len(sys.argv) > 1 else 'RMG_전처리.csv']
exec(open('RMG_학습_8대2.py', encoding='utf-8').read().split("if __name__ == '__main__':")[0])

GRID = [dict(learning_rate=a, num_leaves=b, min_child_samples=c)
        for a, b, c in itertools.product([0.03, 0.05, 0.1], [15, 31, 63], [20, 40, 100])]
BASE = dict(learning_rate=0.05, num_leaves=31, min_child_samples=40)     # 지금 쓰는 설정


def mk(p):
    return LGBMClassifier(n_estimators=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                          n_jobs=8, random_state=SEED, verbose=-1, **p)


X = x[FEATURES].values
r9 = y == 1
inner_res = {}            # (k, gi) -> (안쪽 손실, 안쪽 9번 제거)
test_pred = {gi: np.zeros(len(x), bool) for gi in range(len(GRID))}
t0 = time.time()
for k, (tr, te) in enumerate(outer):
    splits = list(StratifiedGroupKFold(n_splits=N_INNER, shuffle=True, random_state=SEED + k).split(X[tr], strat[tr], lot[tr]))
    for gi, p in enumerate(GRID):
        oof = np.zeros(len(tr))
        for itr, ite in splits:
            m = mk(p); m.fit(X[tr][itr], y[tr][itr]); oof[ite] = m.predict_proba(X[tr][ite])[:, 1]
        th = pick_threshold(oof, t[tr]); c = oof >= th
        inner_res[(k, gi)] = (c[y[tr] == 0].mean() * 100, c[y[tr] == 1].mean() * 100)
        m = mk(p); m.fit(X[tr], y[tr]); test_pred[gi][te] = m.predict_proba(X[te])[:, 1] >= th
    print(f'묶음{k+1} 끝 ({time.time()-t0:.0f}s)', flush=True)

# 조합별 성적 (참고용: 모든 묶음에서 같은 조합을 썼을 때)
rows = []
for gi, p in enumerate(GRID):
    pr = test_pred[gi]
    o = {**p, '지금 설정': '◀' if p == BASE else '',
         '안쪽 손실%': np.mean([inner_res[(k, gi)][0] for k in range(N_OUTER)]),
         '안쪽 9번 제거%': np.mean([inner_res[(k, gi)][1] for k in range(N_OUTER)]),
         '테스트 손실%': pr[~r9].mean() * 100, '테스트 9번 제거%': pr[r9].mean() * 100,
         '테스트 최대 유형 손실%': max(pr[t == kk].mean() for kk in REAL) * 100}
    rows.append(o)
G = pd.DataFrame(rows).sort_values('안쪽 손실%')
G.to_csv('RMG_그리드서치_LGBM_결과.csv', index=False, encoding='utf-8-sig')

# 중첩 선택: 묶음마다 안쪽 손실 최저 조합
sel = np.zeros(len(x), bool); pick = []
for k, (tr, te) in enumerate(outer):
    gi = min(range(len(GRID)), key=lambda g: (round(inner_res[(k, g)][0], 3), -inner_res[(k, g)][1]))
    sel[te] = test_pred[gi][te]; pick.append(GRID[gi])
o, _ = score('LightGBM (튜닝, 손실 최저 선택)', sel, np.full(len(x), np.nan), [str(p) for p in pick])
pd.DataFrame([o]).to_csv('RMG_그리드서치_LGBM_선택.csv', index=False, encoding='utf-8-sig')
pickle.dump({'grid': GRID, 'test_pred': test_pred, 'sel': sel, 'pick': pick, 'inner': inner_res}, open('RMG_그리드서치_LGBM.pkl', 'wb'))
pd.set_option('display.width', 250)
print(G.round(2).to_string(index=False))
print('묶음별 선택:', pick)
print(f"튜닝 결과: 9번 제거 {o['9번 제거%']:.2f}% / 손실 {o['불량 손실%']:.2f}% / 최대 유형 {o['최대 유형 손실%']:.2f}%")
