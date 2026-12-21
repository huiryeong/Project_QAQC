"""
eda_utils.py — 원단위 EDA 공용 함수

원칙
  1. EDA는 원본 CSV에서 한다. 전처리 결과(log 컬럼, NaN 처리, flag)는 쓰지 않는다.
     → 전처리 결정이 EDA 결과에 섞여 들어가지 않게 하기 위해서.
  2. 값은 원래 값 그대로 두고, 치우친 변수는 '축 눈금만' log 간격으로 그린다.
     → 그래프 모양은 log 그래프와 같고, 숫자는 원래 단위로 읽힌다. 기준값도 원래 단위로 나온다.
  3. 순위 기반 지표(AUC, 스피어만, 분위수)를 쓴다. 평균·피어슨은 치우친 변수에서 소수 극단값에 끌려간다.

노트북에서: from eda_utils import *
"""
import string

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import cbook, font_manager
from sklearn.metrics import roc_auc_score

# ── 기본 설정 ─────────────────────────────────────────────────────────────────
PROCS = ['PC', 'RMG', 'CBCMP']
C_REAL, C_FALSE = '#257de0', '#f47230'
C_GREY, C_TEXT, C_TEXT2, C_GRID = '#bdbdbd', '#191919', '#666666', '#e6e6e6'
NUM_COLS = ['가로길이', '세로길이', '검출면적', '신호강도', '에너지값', '기준편차', '명도수준', '잡음정도',
            '정렬정도', '점형지수', '영역잡음', '상대강도', '활성지수', '패치신호', 'SNR', '채움률', '종횡비', '중심거리']
UNITS = {'가로길이': 'µm 추정', '세로길이': 'µm 추정', '검출면적': 'µm² 추정', '중심거리': 'mm', 'r_mm': 'mm'}

EPS = 1e-4
# 변수별 축 눈금 방식: linear(그대로) / log_eps(크기: log(x+0.0001)) / log1p(log(1+x)) / slog(부호 유지 log)
SCALE = {'가로길이': 'log_eps', '세로길이': 'log_eps', '직경크기': 'log_eps', '검출면적': 'log_eps',
         '신호강도': 'log1p', '에너지값': 'log1p', '기준편차': 'log1p', '잡음정도': 'log1p', '영역잡음': 'log1p',
         '상대강도': 'log1p', '점형지수': 'log1p', 'SNR': 'log1p', '종횡비': 'log1p', '채움률': 'log1p',
         '패치신호': 'slog',
         '명도수준': 'linear', '정렬정도': 'linear', '활성지수': 'linear', '중심거리': 'linear', 'r_mm': 'linear'}
TRANSFORMS = {
    'linear': (lambda x: np.asarray(x, float), lambda y: np.asarray(y, float)),
    'log_eps': (lambda x: np.log(np.clip(np.asarray(x, float) + EPS, 1e-12, None)),
                lambda y: np.exp(np.asarray(y, float)) - EPS),
    'log1p': (lambda x: np.log1p(np.clip(np.asarray(x, float), -0.999999, None)),
              lambda y: np.expm1(np.asarray(y, float))),
    'slog': (lambda x: np.sign(x) * np.log1p(np.abs(np.asarray(x, float))),
             lambda y: np.sign(y) * np.expm1(np.abs(np.asarray(y, float)))),
}
_TICKS = {
    'log_eps': [0.0001, 0.001, 0.01, 0.1, 1, 10, 100],
    'log1p': [0, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000],
    'slog': [-1000, -100, -10, 0, 10, 100, 1000, 10000],
}


def setup_korean_font():
    """Windows 맑은 고딕, Mac AppleGothic, Linux 나눔/Noto 중 있는 것으로 한글 폰트를 맞춘다."""
    names = {f.name for f in font_manager.fontManager.ttflist}
    for n in ['Malgun Gothic', 'AppleGothic', 'NanumGothic', 'Noto Sans CJK KR', 'Noto Sans KR']:
        if n in names:
            matplotlib.rcParams['font.family'] = n
            break
    matplotlib.rcParams['axes.unicode_minus'] = False
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 11,
                         'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'figure.dpi': 110})


# ── 불러오기 ──────────────────────────────────────────────────────────────────
def b36(s):
    d = string.digits + string.ascii_uppercase
    v = 0
    for ch in s:
        v = v * 36 + d.index(ch)
    return v


def load_raw(path):
    """원본 CSV + EDA에 필요한 최소 파생 컬럼. 원본 값은 하나도 바꾸지 않는다."""
    df = pd.read_csv(path, encoding='utf-8-sig')
    df['is_real'] = (df['불량여부'] == 'REAL').astype(int)
    df['판정'] = df['불량여부'].map({'REAL': 'REAL', 'FALSE': 'FALSE'})
    df['공정명'] = pd.Categorical(df['공정명'], PROCS, ordered=True)
    df['웨이퍼키'] = df['공정명'].astype(str) + '_' + df['배치번호'] + '_' + df['웨이퍼위치'].astype(str)
    th = np.deg2rad(df['방향각도'])
    df['r_mm'] = df['중심거리'] / 1000
    df['x_mm'] = df['r_mm'] * np.cos(th)
    df['y_mm'] = df['r_mm'] * np.sin(th)
    df['엣지140'] = (df['r_mm'] > 140).astype(int)
    df['SNR'] = df['신호강도'] / df['잡음정도']
    df['채움률'] = df['검출면적'] / (df['가로길이'] * df['세로길이'])
    df['종횡비'] = df[['가로길이', '세로길이']].max(axis=1) / df[['가로길이', '세로길이']].min(axis=1)
    pix = df.groupby('웨이퍼키')['가로길이'].transform('min').round(3)
    df['픽셀그룹'] = pix.replace({0.099: 0.049, 0.104: 0.052, 0.132: 0.066})
    base = df['배치번호'].str.split('.').str[0]
    df['로트순서'] = np.where(base.str[:2] == 'F0', base.str[2:].map(lambda s: b36(s) if s.isalnum() else np.nan), np.nan)
    return df


# ── 축 ────────────────────────────────────────────────────────────────────────
def set_raw_axis(ax, col, axis='x', data=None, kind=None):
    """원래 값으로 그린 그래프의 축을 변수에 맞는 눈금으로 바꾼다 (log 간격, 숫자는 원래 단위)."""
    k = kind or SCALE.get(col, 'linear')
    label = f'{col} ({UNITS[col]})' if col in UNITS else col
    if k == 'linear':
        (ax.set_xlabel if axis == 'x' else ax.set_ylabel)(label)
        return ax
    fwd, inv = TRANSFORMS[k]
    (ax.set_xscale if axis == 'x' else ax.set_yscale)('function', functions=(fwd, inv))
    if data is not None:
        lo, hi = np.nanmin(data), np.nanmax(data)
        lo_t, hi_t = fwd(lo), fwd(hi)
        pad = 0.03 * (hi_t - lo_t)
        lim = (float(inv(lo_t - pad)), float(inv(hi_t + pad)))
        ax.set_xlim(*lim) if axis == 'x' else ax.set_ylim(*lim)
    else:
        lo, hi = ax.get_xlim() if axis == 'x' else ax.get_ylim()
    ticks = [t for t in _TICKS[k] if lo <= t <= hi]
    (ax.set_xticks if axis == 'x' else ax.set_yticks)(ticks, [f'{t:g}' for t in ticks])
    (ax.set_xlabel if axis == 'x' else ax.set_ylabel)(label + ', log 눈금')
    return ax


def to_raw(col, value, kind=None):
    """예전 log 변환값 기준 → 원래 값. 예: to_raw('패치신호', 6.5) = 664.1"""
    k = kind or SCALE.get(col, 'log1p')
    return float(TRANSFORMS[k][1](value))


def to_log(col, value, kind=None):
    k = kind or SCALE.get(col, 'log1p')
    return float(TRANSFORMS[k][0](value))


# ── 그래프 ────────────────────────────────────────────────────────────────────
def hist_raw(df, col, ax=None, bins=40, thresholds=None, legend=True):
    """REAL/FALSE 히스토그램 (각 그룹 안 비율). 구간은 변수의 눈금 방식에서 같은 간격."""
    k = SCALE.get(col, 'linear')
    fwd, inv = TRANSFORMS[k]
    v = df[col].values.astype(float)
    v = v[np.isfinite(v)]
    t = fwd(v)
    edges = inv(np.linspace(np.nanmin(t), np.nanmax(t), bins + 1))
    ax = ax or plt.gca()
    for lab, c in [(0, C_FALSE), (1, C_REAL)]:
        s = df.loc[df['is_real'] == lab, col].values.astype(float)
        s = s[np.isfinite(s)]
        if len(s):
            ax.hist(s, bins=edges, weights=np.full(len(s), 1 / len(s)), color=c, alpha=0.55,
                    label=f'{"REAL" if lab else "FALSE"} ({len(s):,})')
    for th in thresholds or []:
        ax.axvline(th, color='#444444', lw=1, ls='--')
    set_raw_axis(ax, col, 'x', data=v)
    ax.set_ylabel('그룹 안 비율')
    if legend:
        ax.legend(frameon=False, fontsize=8)
    return ax


def hist_grid(df, cols, procs=PROCS, bins=40, by='공정명'):
    """행 = 변수, 열 = 그룹(기본: 공정). 그룹마다 REAL/FALSE 분포를 원래 단위로 비교.
    by='제품', procs=['A', 'B'] 처럼 다른 그룹 컬럼으로도 쓸 수 있다."""
    fig, axes = plt.subplots(len(cols), len(procs), figsize=(4.6 * len(procs), 2.6 * len(cols)), squeeze=False)
    for i, c in enumerate(cols):
        for j, p in enumerate(procs):
            ax = axes[i, j]
            sub = df[df[by] == p]
            hist_raw(sub, c, ax=ax, bins=bins, legend=(i == 0))
            auc = auc_of(sub, c)
            ax.set_title(f'{p} · {c} (AUC {auc:.2f})')
            if j > 0:
                ax.set_ylabel('')
    fig.tight_layout()
    return fig


def box_raw(df, col, by='공정명', ax=None, whis=1.5):
    """REAL/FALSE 박스플롯. 사분위·수염은 변수의 눈금 공간에서 계산해 원래 값으로 되돌린다."""
    k = SCALE.get(col, 'linear')
    fwd, inv = TRANSFORMS[k]
    ax = ax or plt.gca()
    groups = [g for g in pd.unique(df[by]) if pd.notna(g)]
    if hasattr(df[by], 'cat'):
        groups = [g for g in df[by].cat.categories if g in groups]
    stats, pos, cols = [], [], []
    for i, g in enumerate(groups):
        sub = df[df[by] == g]
        for lab, c, off in [(1, C_REAL, -0.18), (0, C_FALSE, 0.18)]:
            vals = sub.loc[sub['is_real'] == lab, col].dropna().values
            if len(vals) == 0:
                continue
            s = cbook.boxplot_stats(fwd(vals), whis=whis)[0]
            for key in ('med', 'q1', 'q3', 'whislo', 'whishi', 'mean'):
                s[key] = float(inv(s[key]))
            s['fliers'] = inv(s['fliers'])
            s['label'] = ''
            stats.append(s); pos.append(i + off); cols.append(c)
    b = ax.bxp(stats, positions=pos, widths=0.3, patch_artist=True,
               flierprops=dict(marker='.', ms=2, alpha=0.25, mec='#9a9a9a'))
    for patch, c in zip(b['boxes'], cols):
        patch.set_facecolor(c); patch.set_alpha(0.55); patch.set_edgecolor(c)
    for m in b['medians']:
        m.set_color(C_TEXT)
    ax.set_xticks(range(len(groups)), groups)
    set_raw_axis(ax, col, 'y', data=df[col].dropna().values)
    return ax


def box_grid(df, cols, by='공정명', ncol=3):
    n = len(cols)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.4 * nrow), squeeze=False)
    for ax, c in zip(axes.flat, cols):
        box_raw(df, c, by=by, ax=ax)
        ax.set_title(c)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    axes.flat[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_REAL, alpha=0.55, label='REAL'),
                                 plt.Rectangle((0, 0), 1, 1, color=C_FALSE, alpha=0.55, label='FALSE')],
                        frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def scatter_raw(df, xcol, ycol, ax=None, n=6000, seed=0):
    """REAL/FALSE 산점도 (원래 값, 축만 log 눈금). 점이 많으면 n개만 뽑아 그린다."""
    ax = ax or plt.gca()
    d = df.sample(min(n, len(df)), random_state=seed)
    ax.scatter(d[xcol], d[ycol], c=np.where(d['is_real'] == 1, C_REAL, C_FALSE), s=4, alpha=0.35, lw=0)
    set_raw_axis(ax, xcol, 'x', data=d[xcol].values)
    set_raw_axis(ax, ycol, 'y', data=d[ycol].values)
    return ax


# ── 표 ────────────────────────────────────────────────────────────────────────
def auc_of(d, col):
    s = d[[col, 'is_real']].dropna()
    if s['is_real'].nunique() < 2:
        return np.nan
    return roc_auc_score(s['is_real'], s[col])


def auc_table(df, cols, procs=PROCS, by='공정명'):
    """변수 하나로 REAL/FALSE를 가르는 힘. 0.5 = 못 가름, 1 = REAL 쪽이 큼, 0 = FALSE 쪽이 큼.
    순위로 계산하므로 log를 하든 안 하든 값이 같다."""
    out = {'전체': {c: auc_of(df, c) for c in cols}}
    for p in procs:
        out[p] = {c: auc_of(df[df[by] == p], c) for c in cols}
    t = pd.DataFrame(out)
    t['그룹별 최대 구분력'] = t[procs].apply(lambda r: (r - 0.5).abs().max() + 0.5, axis=1)
    return t.sort_values('그룹별 최대 구분력', ascending=False).round(3)


def describe_raw(df, col, by='공정명'):
    """원래 단위 요약표. 분위수는 log를 하든 안 하든 같은 값이다."""
    g = df.groupby([by, '판정'], observed=True)[col]
    out = g.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack()
    out.columns = ['5%', '25%', '중앙값', '75%', '95%']
    out['평균'] = g.mean()
    out['건수'] = g.size()
    return out


def spearman_heatmap(df, cols, ax=None, title=''):
    """스피어만 상관 히트맵. 순위 상관이라 log 변환과 무관하고, 극단값에 덜 끌려간다."""
    ax = ax or plt.gca()
    c = df[cols].corr(method='spearman')
    im = ax.imshow(c.values, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=8)
    ax.set_yticks(range(len(cols)), cols, fontsize=8)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = c.values[i, j]
            if abs(v) >= 0.7 and i != j:
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=6,
                        color='white' if abs(v) > 0.85 else C_TEXT)
    ax.set_title(title)
    return im, c


def high_corr_pairs(df, cols, thr=0.8, by='공정명'):
    """공정별로 |스피어만| ≥ thr 인 변수 쌍."""
    rows = []
    for p, g in df.groupby(by, observed=True):
        c = g[cols].corr(method='spearman')
        for i, a in enumerate(cols):
            for b in cols[i + 1:]:
                if abs(c.loc[a, b]) >= thr:
                    rows.append({'공정': p, '변수1': a, '변수2': b, '스피어만': round(c.loc[a, b], 3)})
    return pd.DataFrame(rows).sort_values(['공정', '스피어만'], key=lambda s: s.abs() if s.name == '스피어만' else s,
                                          ascending=[True, False])


def rate_table(df, by, col='is_real'):
    """그룹별 건수와 REAL 비율."""
    g = df.groupby(by, observed=True)[col]
    return pd.DataFrame({'건수': g.size(), 'REAL 비율': g.mean().round(3)})


# ── 웨이퍼 ────────────────────────────────────────────────────────────────────
def wafer_outline(ax, edge_mm=140):
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(150 * np.cos(t), 150 * np.sin(t), color='#9a9a9a', lw=1)
    ax.plot(edge_mm * np.cos(t), edge_mm * np.sin(t), color='#c8c8c8', lw=0.8, ls='--')
    ax.set_xlim(-158, 158); ax.set_ylim(-158, 158); ax.set_aspect('equal')
    ax.set_xticks([-150, 0, 150]); ax.set_yticks([-150, 0, 150])
    for s in ax.spines.values():
        s.set_visible(False)


def wafer_map(df, ax=None, title='', s=2, alpha=0.35, seed=0):
    """여러 웨이퍼를 겹친 결함 위치 (REAL 파랑, FALSE 주황). 점선 = 140mm."""
    ax = ax or plt.gca()
    wafer_outline(ax)
    d = df.sample(frac=1, random_state=seed)
    ax.scatter(d['x_mm'], d['y_mm'], c=np.where(d['is_real'] == 1, C_REAL, C_FALSE), s=s, alpha=alpha, lw=0)
    ax.set_title(title)
    return ax


def real_rate_map(df, ax=None, title='', bin_mm=10, min_n=20):
    """10mm 칸마다 REAL 비율 (주황=FALSE 많음, 파랑=REAL 많음). 결함이 min_n개 미만인 칸은 비움."""
    ax = ax or plt.gca()
    edges = np.arange(-150, 151, bin_mm)
    n, _, _ = np.histogram2d(df['x_mm'], df['y_mm'], bins=[edges, edges])
    r, _, _ = np.histogram2d(df['x_mm'], df['y_mm'], bins=[edges, edges], weights=df['is_real'])
    with np.errstate(invalid='ignore', divide='ignore'):
        rate = np.where(n >= min_n, r / n, np.nan)
    im = ax.imshow(rate.T, origin='lower', extent=[-150, 150, -150, 150], cmap='RdYlBu', vmin=0, vmax=1)
    wafer_outline(ax)
    ax.set_title(title)
    return im


def ring_sector_table(df, rings=(0, 100, 120, 130, 140, 150)):
    """반경 고리 × 방향(3·6·9·12시 ±20°)별 REAL 비율."""
    a = df['방향각도']
    sector = np.select([(a <= 20) | (a >= 340), (a >= 70) & (a <= 110), (a >= 160) & (a <= 200), (a >= 250) & (a <= 290)],
                       ['3시', '12시', '9시', '6시'], '그 외')
    d = df.assign(방향=sector, 고리=pd.cut(df['r_mm'], list(rings)))
    return d.pivot_table(index=['공정명', '고리'], columns='방향', values='is_real', aggfunc='mean', observed=True).round(3)
