"""02 공정·로트 상세 페이지가 설계서 완료 기준을 지키는지 자동 검사
실행: 저장소 폴더에서  python tests/check_page02.py
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")
PAGE = "pages/2_공정_로트_상세.py"
결과 = []


def 확인(이름, ok, 값=""):
    결과.append(ok)
    print(("통과" if ok else "실패"), 이름, 값)


def 열기():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.switch_page(PAGE).run()
    assert not at.exception, at.exception
    return at


def 카드(at):
    return {m.label: m.value for m in at.metric}


def 글(at):
    return "\n".join([c.value for c in at.code] + [m.value for m in at.markdown] + [s.value for s in at.subheader])


# 1. CBCMP 기본 (A+B, 로트 전체): 10 노트북 7절 교차검증 숫자
at = 열기()
k = 카드(at)
확인("메뉴 기본 공정 CBCMP", at.title[0].value.endswith("CBCMP"))
확인("CBCMP ① 99.48% / 58.7% / 76건", (k["REAL 재현율"], k["FALSE 제거율"], k["놓친 진짜"]) == ("99.48%", "58.7%", "76건"), k)
확인("CBCMP ③ 최다 99번 50건", any("99번 50건" in c.value for c in at.caption))

# 2. PC: 예측 CSV (조원 pred_PC.csv)
at.sidebar.radio(key="p2_proc").set_value("PC").run()
k = 카드(at)
확인("PC ① 99.55% / 87.1% / 13건", (k["REAL 재현율"], k["FALSE 제거율"], k["놓친 진짜"]) == ("99.55%", "87.1%", "13건"), k)
확인("PC 로트 상세 표시 (대기 안내 없음)", not any("pred_PC.csv" in i.value for i in at.info) and not at.exception)

# 3. RMG
at.sidebar.radio(key="p2_proc").set_value("RMG").run()
k = 카드(at)
확인("RMG ① 41.2% / 79건 (pred_RMG.csv)", (k["FALSE 제거율"], k["놓친 진짜"]) == ("41.2%", "79건"), k)

# 4. 반복 자리는 03으로 옮기고 개수 안내만 남김
at = 열기()
at.sidebar.multiselect(key="p2_prod").set_value(["B"]).run()
확인("반복 자리 → 03 페이지 안내", any("반복 자리" in i.value and "03 페이지" in i.value for i in at.info))

# 5. ⑥ 로트: F04BX.1이 어두운 배치로 잡히고, 고르면 ⑦~⑨가 나온다
at = 열기()
at.sidebar.selectbox(key="p2_lot").set_value("F04BX.1").run()
assert not at.exception, at.exception
t = 글(at)
확인("⑥ F04BX.1 재확인 권장 (어두운 배치)", "재확인 이유 – 어두운 배치" in t)
확인("⑨ 요약 문장", "F04BX.1 (CBCMP, 제품 A)" in t)
확인("⑧ SEM 목록 다운로드 버튼", len(at.get("download_button")) == 1)

print(f"\n{sum(결과)}/{len(결과)} 통과")
sys.exit(0 if all(결과) else 1)
