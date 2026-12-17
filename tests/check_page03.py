"""03 진짜 결함 동향 페이지가 설계서 완료 기준을 지키는지 자동 검사
실행: 저장소 폴더에서  python tests/check_page03.py
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")
PAGE = "pages/3_진짜_결함_동향.py"
결과 = []


def 확인(이름, ok, 값=""):
    결과.append(ok)
    print(("통과" if ok else "실패"), 이름, 값)


def 열기(proc="CBCMP", prod="A", t=None):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.switch_page(PAGE).run()
    if proc != "CBCMP":
        at.sidebar.radio(key="p3_proc").set_value(proc).run()
    if prod != "A":
        at.sidebar.radio(key=f"p3_prod_{proc}").set_value(prod).run()
    if t is not None:
        at.sidebar.selectbox(key=f"p3_type_{proc}_{prod}").set_value(t).run()
    assert not at.exception, at.exception
    return at


def 카드(at):
    return {m.label: m.value for m in at.metric}


def 문장(at):
    return "\n".join(c.value for c in at.code)


at = 열기()
확인("기본 공정 CBCMP", "CBCMP" in at.title[0].value, at.title[0].value)

at = 열기("CBCMP", "A", 21)
t = 문장(at)
확인("CBCMP A 21번 (78, -118) 반복", "(78, -118)" in t or "(77, -118)" in t, t.splitlines()[1])
확인("CBCMP A 21번 정중앙 반복", any(f"({x}, {y})" in t for x in ("2", "-2", "3", "-3") for y in ("2", "-2", "3", "-3")))

at = 열기("CBCMP", "B", 21)
t = 문장(at)
확인("CBCMP B 21번 (52, -128) 반복", "(52, -128)" in t or "(53, -128)" in t)
확인("CBCMP B 21번 PC 28번 같은 자리", "PC 28번" in t, t)

at = 열기("CBCMP", "A", 99)
k = 카드(at)
확인("CBCMP A 99번 (142, 22) 근처 반복", "(142, 22)" in 문장(at) or "(143, 22)" in 문장(at) or "(142, 23)" in 문장(at))
확인("CBCMP A 99번 비율 높은 로트 13개", k["99번 비율 높은 로트"] == "13개", k)

at = 열기("PC", "A", 17)
확인("PC A 17번 비율 높은 로트 3개", 카드(at)["17번 비율 높은 로트"] == "3개", 카드(at))

at = 열기("RMG", "A", 10)
확인("RMG 제품 A/B (띠 간격)", at.sidebar.radio(key="p3_prod_RMG").options == ["A", "B"])
확인("RMG A 10번 반복 자리 2곳", 카드(at)["10번 반복 자리"] == "2곳", 카드(at))

at = 열기("RMG", "B", 21)
확인("RMG B 21번 (52, -128) = CBCMP B 21번·PC 28번 자리", "(52, -128)" in 문장(at) and "CBCMP 21번" in 문장(at), 문장(at))

print(f"\n{sum(결과)}/{len(결과)} 통과")
sys.exit(0 if all(결과) else 1)
