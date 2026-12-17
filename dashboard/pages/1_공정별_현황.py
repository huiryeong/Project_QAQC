"""공정별 현황 페이지 (1페이지: 종합 품질 현황) · 담당: PC

이 파일은 담당자만 수정한다 (다른 페이지와 충돌 방지).

필요한 파일: Project_QAQC/data/predictions/pred_PC.csv, pred_RMG.csv, pred_CBCMP.csv
  열: 고유키 · 공정명 · 제품(A/B) · 배치번호 · 웨이퍼키 · 결함유형 · is_real · 묶음 · 가짜확률 · 판정선 · 거름
  선택 열: 규칙거름 (지금 규칙이 거른 후보 = 1). 없으면 아래 RULES(설명용 규칙)로 계산.
  없는 공정은 화면에 "—" 로 나온다.
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from data import get_data, process_filter, COLORS  # noqa: F401  COLORS: 공정·REAL/FALSE 팀 색

# ── 설정 ──────────────────────────────────────────
PRED_DIR = Path(__file__).resolve().parents[2] / 'data' / 'predictions'
PROCESSES = ['PC', 'RMG', 'CBCMP']
PRED_COLS = ['고유키', '공정명', '제품', '배치번호', '웨이퍼키', '결함유형', 'is_real', '묶음', '가짜확률', '판정선', '거름']
LOSS_LIMIT = 0.015
RULE_COLOR, ML_COLOR = '#B8BEC8', '#4A7DB5'

# 설명용 규칙: 둘 다 맞으면 가짜로 거름. (공정, 제품) — 제품 None = 공정 전체
RULES = {
    ('RMG', None): [('점형지수', '<=', 6.37), ('영역잡음', '<=', 30.23)],
    ('PC', 'A'): [('패치신호', '<=', 50), ('SNR', '<=', 0.87)],
    ('PC', 'B'): [('명도수준', '>=', 2438), ('패치신호', '<=', 432)],
    ('CBCMP', 'A'): [('에너지값', '<=', 360), ('영역잡음', '<', 16.0)],
    ('CBCMP', 'B'): [('영역잡음', '<=', 41.1), ('에너지값', '<', 378)],
}

# 재확인 권장 기준 (※ 숫자는 팀에서 확정 필요 — 지금은 임시값)
RECHECK = {
    'PC': {'기준': '140mm 바깥에서 거른 후보가 많은 로트',
           '근거': '가장자리는 규칙이 안 놓치던 진짜를 모델이 놓침 (PC-A 2개, PC-B 1개)',
           'r_min': 140_000, 'r_max': None, 'min_count': 20},
    'RMG': {'기준': '130~140mm에서 거른 후보가 많은 로트',
            '근거': '모델이 놓친 79개 중 29개가 이 구역 (9번과 10번이 섞인 곳)',
            'r_min': 130_000, 'r_max': 140_000, 'min_count': 20},
    'CBCMP': {'기준': '어두운 배치 (99번 명도 중앙값이 낮은 배치)',
              '근거': '시험에서 A가 놓친 20건 중 9건이 한 배치 (F04BX.1, 명도 728 vs 898)',
              'dark_type': 99, 'dark_max': 800},
}
GRID, GRID_TOL = {'A': 0.04966, 'B': 0.05238}, 0.0012   # 예측 CSV가 없는 공정의 제품 추정용


# ── 데이터 ────────────────────────────────────────
@st.cache_data
def load_predictions():
    """공정별 예측 CSV를 읽어 하나로 합친다. (예측, 공정별 상태 메시지)"""
    preds, status = [], {}
    for proc in PROCESSES:
        path = PRED_DIR / f'pred_{proc}.csv'
        if not path.exists():
            status[proc] = (False, f'{path.name} 없음')
            continue
        p = pd.read_csv(path, encoding='utf-8-sig')
        miss = [c for c in PRED_COLS if c not in p.columns]
        if miss:
            status[proc] = (False, f'{path.name} 열 없음: {", ".join(miss)}')
            continue
        p['제품'] = p['제품'].astype(str).str.replace(f'{proc}-', '', regex=False)
        bad = int((p['거름'] != (p['가짜확률'] >= p['판정선']).astype(int)).sum())
        status[proc] = (True, f'{path.name}: {len(p):,}행 · 거름 검산 어긋남 {bad}')
        preds.append(p[['고유키', '제품', '거름'] + (['규칙거름'] if '규칙거름' in p.columns else [])])
    pred = pd.concat(preds) if preds else pd.DataFrame(columns=['고유키', '제품', '거름'])
    return pred, status


def estimate_product(d):
    hit = {k: (np.abs(d['가로길이'] - np.round(d['가로길이'] / s) * s) <= GRID_TOL) &
              (np.abs(d['세로길이'] - np.round(d['세로길이'] / s) * s) <= GRID_TOL) for k, s in GRID.items()}
    key = [d['공정명'], d['배치번호']]
    a = (hit['A'] & ~hit['B']).groupby(key).sum()
    b = (hit['B'] & ~hit['A']).groupby(key).sum()
    lot = pd.Series(np.where(a >= b, 'A', 'B'), index=a.index)
    return pd.Series(lot.reindex(pd.MultiIndex.from_arrays(key)).values, index=d.index)


def apply_rules(d):
    out = pd.Series(0, index=d.index)
    for (proc, prod), conds in RULES.items():
        hit = d['공정명'].eq(proc) & (d['제품'].eq(prod) if prod else True)
        for col, op, v in conds:
            x = d[col]
            hit &= {'<=': x <= v, '<': x < v, '>=': x >= v, '>': x > v}[op]
        out[hit] = 1
    return out


def attach(df, pred):
    """원본(get_data)에 예측을 고유키로 붙이고 제품·규칙거름을 채운다."""
    old_prod = df['제품'].astype(str).str[-1] if '제품' in df.columns else None
    d = df.drop(columns=[c for c in ['제품', '거름', '규칙거름'] if c in df.columns]).merge(pred, on='고유키', how='left')
    d['예측있음'] = d['거름'].notna()
    if old_prod is not None:
        d['제품'] = d['제품'].fillna(pd.Series(old_prod.values, index=d.index))
    d['제품'] = d['제품'].fillna(estimate_product(d))
    rule = apply_rules(d)
    d['규칙거름'] = d['규칙거름'].fillna(rule) if '규칙거름' in d.columns else rule
    return d


def metrics(d, col='거름'):
    d = d[d['예측있음']]
    if d.empty:
        return None
    real, cut = d['is_real'] == 1, d[col] == 1
    n_real, n_false = int(real.sum()), int((~real).sum())
    return {'REAL 재현율': 1 - (cut & real).sum() / n_real if n_real else np.nan,
            'FALSE 제거율': (cut & ~real).sum() / n_false if n_false else np.nan,
            'SEM 감소율': cut.mean(), '놓친 진짜': int((cut & real).sum()),
            '손실률': (cut & real).sum() / n_real if n_real else np.nan}


def recheck_lots(d):
    """재확인 권장 로트 (운영 중에도 알 수 있는 값만 사용)."""
    rows = []
    for proc, cfg in RECHECK.items():
        p = d[(d['공정명'] == proc) & d['예측있음']]
        for (lot, prod), g in p.groupby(['배치번호', '제품']):
            cut = g['거름'] == 1
            row = {'공정명': proc, '배치번호': lot, '제품': prod, '후보': len(g), '거름': int(cut.sum()), 'SEM': int((~cut).sum())}
            if 'dark_max' in cfg:
                ty = g[g['결함유형'] == cfg['dark_type']]
                v = ty['명도수준'].median() if len(ty) else np.nan
                row['재확인'], row['이유'] = bool(v < cfg['dark_max']), (f"{cfg['dark_type']}번 명도 중앙값 {v:,.0f}" if len(ty) else '')
            else:
                r = g['중심거리']
                zone = (r > cfg['r_min']) & ((r <= cfg['r_max']) if cfg['r_max'] else True)
                n = int((zone & cut).sum())
                row['재확인'], row['이유'] = n >= cfg['min_count'], f'{zone_text(cfg)}에서 거른 후보 {n}개'
            rows.append(row)
    return pd.DataFrame(rows, columns=['공정명', '배치번호', '제품', '후보', '거름', 'SEM', '재확인', '이유'])


def zone_text(cfg):
    return f"{cfg['r_min'] // 1000}mm 바깥" if not cfg['r_max'] else f"{cfg['r_min'] // 1000}~{cfg['r_max'] // 1000}mm"


def rule_text(proc):
    cfg = RECHECK[proc]
    if 'dark_max' in cfg:
        return f"{cfg['dark_type']}번 명도 중앙값 {cfg['dark_max']:,} 미만"
    return f"{zone_text(cfg)}에서 거른 후보 {cfg['min_count']}개 이상"


def pct(x, d=1):
    return '—' if x is None or pd.isna(x) else f'{x * 100:.{d}f}%'


# ── 화면 스타일 ───────────────────────────────────
st.markdown("""
<style>
.kpi {border: 1px solid #E3E6EB; border-radius: 10px; padding: 14px 18px;}
.kpi .label {color: #5B6472; font-size: 0.95rem;}
.kpi .value {font-size: 1.9rem; font-weight: 700; margin-top: 4px;}
.kpi .sub {color: #8A93A1; font-size: 0.8rem; margin-top: 2px;}
table.loss {width: 100%; border-collapse: separate; border-spacing: 8px 6px; border: none;}
table.loss th, table.loss td {border: none !important;}
table.loss th {font-weight: 500; text-align: center; padding: 6px;}
table.loss td.row {text-align: left; font-weight: 500; width: 60px;}
table.loss td.cell {text-align: center; border-radius: 6px; padding: 10px; font-size: 1.05rem; color: #1F2430;}
</style>
""", unsafe_allow_html=True)


def kpi(col, label, value, sub=''):
    col.markdown(f"<div class='kpi'><div class='label'>{label}</div><div class='value'>{value}</div>"
                 f"<div class='sub'>{sub}&nbsp;</div></div>", unsafe_allow_html=True)


# ── 데이터 + 필터 ─────────────────────────────────
st.title('종합 품질 현황')
st.caption('기존 검사 방식 대비 모델 적용 효과')

pred, status = load_predictions()
df = attach(process_filter(get_data(), key='1_공정별_현황'), pred)

with st.sidebar:
    prod_sel = st.radio('제품', ['전체', 'A', 'B'], key='1_제품')
    lot_sel = st.selectbox('로트 상태', ['전체', '재확인 권장'], key='1_로트상태')
    st.caption(f'판정 기준: 유형별 손실 {LOSS_LIMIT * 100:.1f}% · 로트 단위 5묶음 평가')
    with st.expander('예측 파일 상태'):
        for p in PROCESSES:
            ok, msg = status[p]
            st.caption(('✅ ' if ok else '⚠️ ') + msg)

procs = [p for p in PROCESSES if p in set(df['공정명'])]
d = df if prod_sel == '전체' else df[df['제품'] == prod_sel]
lots = recheck_lots(d)
if lot_sel == '재확인 권장':
    d = d.merge(lots.loc[lots['재확인'], ['공정명', '배치번호']], on=['공정명', '배치번호'])

# ── KPI ──────────────────────────────────────────
m = metrics(d)
with_pred = [p for p in procs if status[p][0]]
note = '' if len(with_pred) == len(procs) else '* 예측 반영: ' + (', '.join(with_pred) or '없음')
star = '*' if note else ''
c1, c2, c3, c4 = st.columns(4)
kpi(c1, '검사 후보', f'{len(d):,}')
kpi(c2, 'REAL 재현율' + star, pct(m and m['REAL 재현율'], 2), note)
kpi(c3, 'FALSE 제거율' + star, pct(m and m['FALSE 제거율']), note)
kpi(c4, 'SEM 감소율' + star, pct(m and m['SEM 감소율']), note)
st.write('')

# ── 규칙 vs ML 막대 ───────────────────────────────
rows = []
for p in procs:
    dp = d[d['공정명'] == p]
    for name, mx in [('규칙', metrics(dp, '규칙거름')), ('ML', metrics(dp, '거름'))]:
        rows.append({'공정': p, '방식': name,
                     'FALSE 제거율': None if mx is None else round(mx['FALSE 제거율'] * 100, 1),
                     'SEM 감소율': None if mx is None else round(mx['SEM 감소율'] * 100, 1)})
bars = pd.DataFrame(rows, columns=['공정', '방식', 'FALSE 제거율', 'SEM 감소율'])


def bar_chart(data, field):
    data = data.copy()
    data['표시'] = data[field].map(lambda v: '—' if pd.isna(v) else f'{v:.1f}')
    data['값'] = data[field].fillna(0)
    base = alt.Chart(data).encode(
        x=alt.X('공정:N', sort=procs, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=12)),
        xOffset=alt.XOffset('방식:N', sort=['규칙', 'ML']))
    color = alt.Color('방식:N', sort=['규칙', 'ML'], scale=alt.Scale(domain=['규칙', 'ML'], range=[RULE_COLOR, ML_COLOR]),
                      legend=alt.Legend(orient='bottom', title=None, labelFontSize=12))
    b = base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, size=28).encode(
        y=alt.Y('값:Q', axis=None, scale=alt.Scale(domain=[0, 100])), color=color,
        tooltip=['공정', '방식', alt.Tooltip(f'{field}:Q', title=f'{field} (%)')])
    t = base.mark_text(dy=-8, fontSize=12).encode(y='값:Q', text='표시:N')
    return (b + t).properties(height=240).configure_view(stroke=None)


g1, g2 = st.columns(2)
with g1.container(border=True):
    st.markdown('**규칙 vs ML FALSE 제거율 (%)**')
    st.altair_chart(bar_chart(bars, 'FALSE 제거율'), width='stretch')
with g2.container(border=True):
    st.markdown('**SEM 리뷰 감소율 (%)**')
    st.altair_chart(bar_chart(bars, 'SEM 감소율'), width='stretch')

# ── 공정 × 제품 손실률 ───────────────────────────
def cell_color(v):
    if v is None or pd.isna(v):
        return '#F3F4F6'
    if v > LOSS_LIMIT:
        return '#F4C7C3'                                   # 한도 초과만 빨강
    lo, hi = np.array([238, 242, 248]), np.array([150, 178, 214])
    r, g, b = (lo + (hi - lo) * min(v / LOSS_LIMIT, 1)).astype(int)
    return f'rgb({r},{g},{b})'


html = "<table class='loss'><tr><th></th>" + ''.join(f'<th>{p}</th>' for p in procs) + '</tr>'
for prod in (['A', 'B'] if prod_sel == '전체' else [prod_sel]):
    html += f"<tr><td class='row'>{prod}</td>"
    for p in procs:
        mx = metrics(d[(d['공정명'] == p) & (d['제품'] == prod)])
        v = None if mx is None else mx['손실률']
        tip = '' if mx is None else f"놓친 진짜 {mx['놓친 진짜']}개"
        html += f"<td class='cell' title='{tip}' style='background:{cell_color(v)}'>{pct(v, 2)}</td>"
    html += '</tr>'
html += '</table>'
with st.container(border=True):
    st.markdown('**공정 × 제품 REAL 손실률**')
    st.markdown(html, unsafe_allow_html=True)
    st.caption(f'ML 판정 기준. 진할수록 손실이 큼, {LOSS_LIMIT * 100:.1f}% 초과는 빨강. 칸에 마우스를 올리면 놓친 개수')

# ── 주요 품질 위험 및 재확인 기준 ────────────────
with st.container(border=True):
    st.markdown('**주요 품질 위험 및 재확인 기준**')
    for p in procs:
        a, b = st.columns([5, 1])
        lp = lots[lots['공정명'] == p]
        cnt = f" · 재확인 권장 로트 **{int(lp['재확인'].sum())}개** / {len(lp)}개" if len(lp) else ''
        a.markdown(f"**{p}**  \n{RECHECK[p]['기준']}{cnt}")
        with b.popover('상세', width='stretch'):
            st.markdown(f"**{p} 재확인 기준**  \n조건: {rule_text(p)}  \n근거: {RECHECK[p]['근거']}")
            if len(lp):
                show = lp[lp['재확인']].sort_values('거름', ascending=False)
                st.dataframe(show[['배치번호', '제품', '후보', '거름', 'SEM', '이유']], hide_index=True, width='stretch')
            else:
                st.caption('예측 CSV가 없어 계산할 수 없음')
