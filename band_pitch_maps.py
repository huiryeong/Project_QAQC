"""
스캔 띠 간격(밴드 피치) 웨이퍼 맵 + 웨이퍼별 피치 표

VS Code에서 실행:
    python band_pitch_maps.py --csv 반도체_결함_데이터_한글.csv --out figs

만드는 것
  figs/fig5_band_pitch_rmg.png   RMG 세 제품군(12 / 20 / 22.6mm) 대표 웨이퍼 맵
  figs/fig6_same_wafer.png       같은 웨이퍼가 두 공정에서 같은 간격을 갖는지
  figs/wafer_pitch.csv           웨이퍼별 추정 간격, 주기 강도(R), 제품군, 픽셀, REAL 비율

방법 (한 줄): 웨이퍼마다 y 좌표를 간격 P로 접었을 때 결함이 한 위상에 몰리는 정도
R(P) = |mean(exp(2πi·y/P))| 를 8~32mm 범위에서 계산해, R이 가장 큰 P를 그 웨이퍼의 간격으로 본다.
"""
import argparse
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

REAL_C, FALSE_C = "#257de0", "#f47230"
WAFER_R = 150.0  # mm


def setup_font():
    for name in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"]:
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def load(path):
    df = pd.read_csv(path)
    df["is_real"] = (df["결함유형"] != 9).astype(int)
    th = np.deg2rad(df["방향각도"])  # 0° = 3시 방향으로 가정
    df["x_mm"] = df["중심거리"] / 1000 * np.cos(th)
    df["y_mm"] = df["중심거리"] / 1000 * np.sin(th)
    df["wafer"] = df["공정명"] + "_" + df["배치번호"] + "_" + df["웨이퍼위치"].astype(str)
    # 픽셀 크기(검사 조건): 가로길이의 최소 단위
    pix = df.groupby("wafer")["가로길이"].min().round(3)
    df["pix"] = df["wafer"].map(pix)
    return df


PERIODS = np.arange(8, 32.0001, 0.05)


def best_pitch(y):
    z = np.exp(2j * np.pi * y[:, None] / PERIODS[None, :]).mean(axis=0)
    R = np.abs(z)
    k = int(R.argmax())
    phase = np.angle(z[k])
    return PERIODS[k], R[k], phase


def pitch_group(p):
    if p < 11:
        return "<11"
    if p < 14.5:
        return "12"
    if p < 18.5:
        return "15-18"
    if p < 21.25:
        return "20"
    if p < 25:
        return "22.6"
    return ">25"


def pitch_table(df, min_n=30):
    rows = []
    for w, g in df.groupby("wafer"):
        if len(g) < min_n:
            continue
        P, R, ph = best_pitch(g["y_mm"].to_numpy())
        rows.append(dict(wafer=w, 공정명=g["공정명"].iat[0], 배치번호=g["배치번호"].iat[0],
                         웨이퍼위치=g["웨이퍼위치"].iat[0], n=len(g), pitch_mm=round(P, 2),
                         R=round(R, 3), phase=ph, pix=g["pix"].iat[0], real_rate=round(g["is_real"].mean(), 3)))
    t = pd.DataFrame(rows)
    t["제품군"] = t["pitch_mm"].map(pitch_group)
    return t


def draw_wafer(ax, g, P, phase, title):
    ax.add_patch(plt.Circle((0, 0), WAFER_R, fill=False, lw=1, color="#888"))
    # 띠 중심선: 2π·y/P = phase + 2πk  →  y = P·(phase/2π + k)
    k = np.arange(-15, 16)
    for yc in P * (phase / (2 * np.pi) + k):
        if abs(yc) < WAFER_R:
            half = np.sqrt(WAFER_R**2 - yc**2)
            ax.plot([-half, half], [yc, yc], ls="--", lw=0.6, color="#999", zorder=1)
    f, r = g[g.is_real == 0], g[g.is_real == 1]
    ax.scatter(f.x_mm, f.y_mm, s=7, c=FALSE_C, label=f"FALSE {len(f)}", zorder=2, alpha=0.85)
    ax.scatter(r.x_mm, r.y_mm, s=7, c=REAL_C, label=f"REAL {len(r)}", zorder=3, alpha=0.85)
    ax.set_xlim(-160, 160)
    ax.set_ylim(-160, 160)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right", fontsize=7, frameon=False)


def folded(v, P, phase):
    """좌표를 간격 P로 접어 띠 중심 기준 위치(-0.5~0.5 띠)로 바꾼다."""
    return ((2 * np.pi * v / P - phase) / (2 * np.pi) + 0.5) % 1 - 0.5


def fig_rmg(df, t, out):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.4), gridspec_kw=dict(height_ratios=[1.6, 1]))
    bins = np.linspace(-0.5, 0.5, 21)
    for j, grp in enumerate(["12", "20", "22.6"]):
        c = t[(t["공정명"] == "RMG") & (t["제품군"] == grp) & (t["n"] >= 60)].sort_values("R", ascending=False)
        row = c.iloc[0]
        g = df[df.wafer == row.wafer]
        draw_wafer(axes[0, j], g, row.pitch_mm, row.phase,
                   f"RMG {row.배치번호} #{row.웨이퍼위치}\n간격 {row.pitch_mm:.2f}mm · R {row.R:.2f} · 제품군 {grp}")
        # 아래 줄: 이 제품군 웨이퍼 전체를 접은 분포
        # 대조군 = 같은 개수의 점을 웨이퍼 위에 무작위로 뿌리고 똑같이 '가장 잘 맞는 간격'을 고른 결과.
        # 간격을 데이터에 맞춰 고르기만 해도 가운데로 몰려 보이므로(약 67%), 50%가 아니라 이 선과 비교해야 공정하다.
        rng = np.random.default_rng(0)
        uy, un = [], []
        for _, w in t[(t["공정명"] == "RMG") & (t["제품군"] == grp)].iterrows():
            gw = df[df.wafer == w.wafer]
            uy.append(folded(gw.y_mm.to_numpy(), w.pitch_mm, w.phase))
            rr = WAFER_R * np.sqrt(rng.random(len(gw)))
            yy = rr * np.sin(rng.random(len(gw)) * 2 * np.pi)
            Pn, _, phn = best_pitch(yy)
            un.append(folded(yy, Pn, phn))
        uy, un = np.concatenate(uy), np.concatenate(un)
        ax = axes[1, j]
        ax.hist(uy, bins=bins, density=True, color="#257de0", alpha=0.75,
                label=f"실제 결함: 가운데 절반에 {np.mean(np.abs(uy) < 0.25):.0%}")
        ax.hist(un, bins=bins, density=True, histtype="step", color="#444", lw=1.4,
                label=f"무작위 점(대조): {np.mean(np.abs(un) < 0.25):.0%}")
        ax.axhline(1, color="#999", ls=":", lw=1)
        ax.set_xlabel("띠 중심에서의 위치 (띠 1개 = 1)")
        ax.set_yticks([])
        ax.set_title(f"제품군 {grp} 웨이퍼 {len(t[(t['공정명'] == 'RMG') & (t['제품군'] == grp)])}장 합산", fontsize=9)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("RMG: 같은 검사 조건(0.066)인데 결함이 늘어선 가로 띠 간격이 세 가지다\n"
                 "위: 대표 웨이퍼(점선 = 추정 띠 중심) · 아래: 웨이퍼별 간격으로 접은 위치 분포, 무작위 점과 비교", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93], h_pad=3.0)
    p = os.path.join(out, "fig5_band_pitch_rmg.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_same_wafer(df, t, out):
    t2 = t.copy()
    t2["phys"] = t2["배치번호"] + "#" + t2["웨이퍼위치"].astype(str)
    multi = t2.groupby("phys").filter(lambda s: s["공정명"].nunique() >= 2)
    picks = []
    for grp in ["12", "20"]:
        cand = multi[multi["제품군"] == grp].groupby("phys")["R"].min().sort_values(ascending=False)
        if len(cand):
            picks.append(cand.index[0])
    fig, axes = plt.subplots(len(picks), 2, figsize=(9, 4.6 * len(picks)), squeeze=False)
    for i, phys in enumerate(picks):
        rows = multi[multi.phys == phys].sort_values("공정명")
        for j, (_, row) in enumerate(rows.head(2).iterrows()):
            g = df[df.wafer == row.wafer]
            draw_wafer(axes[i, j], g, row.pitch_mm, row.phase,
                       f"{row.공정명} {phys} (픽셀 {row.pix})\n간격 {row.pitch_mm:.2f}mm · R {row.R:.2f}")
    fig.suptitle("같은 웨이퍼는 공정이 달라도 띠 간격이 같다 → 간격은 웨이퍼(제품)의 성질", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p = os.path.join(out, "fig6_same_wafer.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="반도체_결함_데이터_한글.csv")
    ap.add_argument("--out", default="figs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    setup_font()
    df = load(a.csv)
    t = pitch_table(df)
    t.drop(columns="phase").to_csv(os.path.join(a.out, "wafer_pitch.csv"), index=False, encoding="utf-8-sig")
    print(pd.crosstab([t["공정명"], t["pix"]], t["제품군"]))
    print(fig_rmg(df, t, a.out))
    print(fig_same_wafer(df, t, a.out))


if __name__ == "__main__":
    main()
