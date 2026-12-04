"""한글 폰트와 그래프 기본 스타일 설정. 노트북 첫 셀에서 `import src.plot_setup` 한 줄이면 된다."""
import platform

import matplotlib.pyplot as plt
from matplotlib import font_manager

_CANDIDATES = {
    "Windows": ["Malgun Gothic"],
    "Darwin": ["AppleGothic", "Apple SD Gothic Neo"],
}.get(platform.system(), []) + ["NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"]

_installed = {f.name for f in font_manager.fontManager.ttflist}
for name in _CANDIDATES:
    if name in _installed:
        plt.rcParams["font.family"] = name
        break

plt.rcParams["axes.unicode_minus"] = False   # 마이너스 기호 깨짐 방지
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

COLORS = {"REAL": "#E5484D", "FALSE": "#3A6EA5", "PC": "#3A6EA5", "RMG": "#F2A93B", "CBCMP": "#0FA3B1"}
