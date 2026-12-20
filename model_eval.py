"""모델 평가 공통 함수 (팀 공통)

팀 규칙
- 정답: is_real (REAL=1). 필터는 'REAL일 확률'이 낮은 후보를 가짜로 거른다.
- 나누기: 로트(배치번호) 단위 10묶음. 묶음마다 제품 B 로트가 섞이게 나눈다.
- 합격 조건: 결함 유형마다 REAL 손실이 한도(기본 2%) 이하.
- 판정선: 0.5가 아니라, 학습 묶음 안에서 한도를 지키는 가장 공격적인 선을 고른다.
- 성적: 9번 거름 비율, REAL 손실, 유형별 손실, SEM 리뷰 감소, 제품 A·B 따로.

사용 예
    from model_eval import make_folds, cross_validate_filter, score
    folds = make_folds(df)                      # 행마다 묶음 번호 (0~9)
    res = cross_validate_filter(model, X, df, folds, caps=(0.02,))
    res["table"]                                # 성적표
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, StratifiedKFold

FALSE_TYPE = 9          # 9번 = FALSE (리뷰에서 결함으로 확인되지 않은 후보)
LOT = "배치번호"


# ── 1. 로트 단위 묶음 ─────────────────────────────
def make_folds(df, n_splits=10, seed=42):
    """로트마다 묶음 번호를 정해 행마다 돌려준다. 제품 B 로트가 묶음마다 고르게 들어간다."""
    lots = df.groupby(LOT)["제품"].agg(lambda s: s.mode().iat[0]).reset_index()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_of_lot = {}
    for k, (_, idx) in enumerate(skf.split(lots, lots["제품"])):
        for lot in lots.loc[idx, LOT]:
            fold_of_lot[lot] = k
    return df[LOT].map(fold_of_lot).astype(int)


# ── 2. 판정선 고르기 ─────────────────────────────
def pick_threshold(p_false, types, cap=0.02):
    """가짜일 확률(p_false)이 판정선 이상이면 거른다.
    모든 REAL 유형의 손실이 cap 이하인 범위에서 가장 많이 거르는 판정선을 돌려준다.
    거를 수 있는 게 없으면 np.inf (아무것도 거르지 않음)."""
    p = np.asarray(p_false, dtype=float)
    t = np.asarray(types)
    order = np.argsort(-p, kind="stable")
    p_sorted, t_sorted = p[order], t[order]
    n = len(p)
    ok = np.ones(n, dtype=bool)                      # 위에서 k+1개를 걸렀을 때 한도를 지키는가
    for ty in np.unique(t[t != FALSE_TYPE]):
        is_ty = (t_sorted == ty)
        lost = np.cumsum(is_ty)
        ok &= lost <= cap * is_ty.sum()
    # 같은 확률값끼리는 함께 걸러지므로, 값이 바뀌는 자리에서만 끊을 수 있다
    boundary = np.r_[p_sorted[:-1] > p_sorted[1:], True]
    feasible = np.where(ok & boundary)[0]
    # ok는 앞에서부터 한 번 깨지면 다시 True가 될 수 있으므로, 처음 깨지기 전까지만 인정
    first_bad = np.argmax(~ok) if (~ok).any() else n
    feasible = feasible[feasible < first_bad]
    if len(feasible) == 0:
        return np.inf
    return p_sorted[feasible[-1]]


# ── 3. 성적표 한 줄 ─────────────────────────────
def score(filtered, types, product=None):
    """filtered: 거른 후보(True/False), types: 결함유형. 성적을 dict로."""
    f = np.asarray(filtered, dtype=bool)
    t = np.asarray(types)
    is_false = t == FALSE_TYPE
    out = {
        "9번 거름 %": 100 * (f & is_false).sum() / max(is_false.sum(), 1),
        "REAL 손실 %": 100 * (f & ~is_false).sum() / max((~is_false).sum(), 1),
        "REAL 손실 개수": int((f & ~is_false).sum()),
        "SEM 리뷰 감소 %": 100 * f.mean(),
    }
    for ty in np.unique(t[~is_false]):
        m = t == ty
        out[f"{ty}번 손실 %"] = 100 * (f & m).sum() / m.sum()
    if product is not None:
        prod = np.asarray(product)
        for g in ("A", "B"):
            m = prod == g
            out[f"제품{g} 9번 거름 %"] = 100 * (f & m & is_false).sum() / max((m & is_false).sum(), 1)
            out[f"제품{g} REAL 손실 %"] = 100 * (f & m & ~is_false).sum() / max((m & ~is_false).sum(), 1)
    return out


# ── 4. 로트 10묶음 검증 ─────────────────────────────
def _p_false(model, X):
    return 1 - model.predict_proba(X)[:, list(model.classes_).index(1)]


def cross_validate_filter(model, X, df, folds, caps=(0.02,), inner_splits=5):
    """묶음 하나씩 빼고 학습 → 판정선은 학습 묶음 안에서만(안쪽 5묶음 예측으로) 고른다 → 뺀 묶음에 적용.

    돌려주는 것
    - p_false: 행마다 뺀 묶음에서 나온 가짜일 확률 (곡선·AUC용)
    - filtered: {cap: 행마다 걸렀는지}
    - thresholds: {cap: 묶음마다 고른 판정선}
    """
    y = df["is_real"].to_numpy()
    types = df["결함유형"].to_numpy()
    lots = df[LOT].to_numpy()
    p_out = np.full(len(df), np.nan)
    filtered = {c: np.zeros(len(df), dtype=bool) for c in caps}
    thresholds = {c: [] for c in caps}
    for k in sorted(np.unique(folds)):
        te = np.asarray(folds == k)
        tr = ~te
        # 안쪽: 학습 묶음만으로 판정선을 고를 예측값을 만든다
        p_inner = np.full(tr.sum(), np.nan)
        X_tr, y_tr, lots_tr = X[tr], y[tr], lots[tr]
        for in_tr, in_va in GroupKFold(n_splits=inner_splits).split(X_tr, y_tr, lots_tr):
            m = clone(model).fit(X_tr.iloc[in_tr], y_tr[in_tr])
            p_inner[in_va] = _p_false(m, X_tr.iloc[in_va])
        # 바깥: 학습 묶음 전체로 다시 학습해서 뺀 묶음을 예측
        m = clone(model).fit(X_tr, y_tr)
        p_out[te] = _p_false(m, X[te])
        for c in caps:
            th = pick_threshold(p_inner, types[tr], cap=c)
            thresholds[c].append(th)
            filtered[c][te] = p_out[te] >= th
    return {"p_false": p_out, "filtered": filtered, "thresholds": thresholds}


def tradeoff_curve(p_false, types, n_points=200):
    """판정선을 바꿔 가며 (REAL 손실 %, 9번 거름 %, 가장 많이 잃는 유형의 손실 %)를 잰다."""
    t = np.asarray(types)
    is_false = t == FALSE_TYPE
    qs = np.unique(np.quantile(p_false, np.linspace(0, 1, n_points)))
    rows = []
    for th in qs[::-1]:
        f = p_false >= th
        worst = max(100 * (f & (t == ty)).sum() / (t == ty).sum() for ty in np.unique(t[~is_false]))
        rows.append((100 * (f & ~is_false).sum() / (~is_false).sum(),
                     100 * (f & is_false).sum() / is_false.sum(), worst))
    return pd.DataFrame(rows, columns=["REAL 손실 %", "9번 거름 %", "최대 유형 손실 %"])
