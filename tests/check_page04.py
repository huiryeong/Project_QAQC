"""04 판정 기준 페이지가 설계서 완료 기준을 지키는지 자동 검사
실행: 저장소 폴더에서  python tests/check_page04.py
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")
PAGE = "pages/4_판정_기준.py"
결과 = []


def 확인(이름, ok, 값=""):
    결과.append(ok)
    print(("통과" if ok else "실패"), 이름, 값)


at = AppTest.from_file(APP, default_timeout=120)
at.run()
at.switch_page(PAGE).run()
assert not at.exception, at.exception
표 = [d.value for d in at.dataframe]
성적, 글손실, 규칙 = 표[0], 표[1], 표[2]
손실 = 글손실.replace("–", float("nan")).astype(float)

c = 성적.loc["CBCMP"]
확인("② CBCMP 99.20 → 99.48 / 33.6 → 58.7 / 117 → 76",
     (c["REAL 재현율"], c["FALSE 제거율"], c["놓친 진짜"]) == ("99.20% → 99.48%", "33.6% → 58.7%", "117 → 76"), dict(c))
확인("② CBCMP SEM 리뷰 감소 11.8 → 20.0", c["SEM 리뷰 감소"] == "11.8% → 20.0%", c["SEM 리뷰 감소"])
확인("② PC 87.1 / RMG 40.7", 성적.loc["PC", "FALSE 제거율"].endswith("87.1%") and 성적.loc["RMG", "FALSE 제거율"].endswith("40.7%"))
확인("③ PC-B 17번 1.60", round(손실.loc["PC-B", "17번"], 2) == 1.60)
확인("③ CBCMP-A 99번 1.56 / CBCMP-B 21번 1.81 (처음 보는 묶음에서 1.5% 초과)",
     (round(손실.loc["CBCMP-A", "99번"], 2), round(손실.loc["CBCMP-B", "21번"], 2)) == (1.56, 1.81))
초과 = [(r, k) for r in 손실.index for k in 손실.columns if 손실.loc[r, k] > 1.5]
확인("③ 1.5% 초과 칸은 이 셋뿐", sorted(초과) == [("CBCMP-A", "99번"), ("CBCMP-B", "21번"), ("PC-B", "17번")], 초과)
확인("④ 전체일 때 규칙 5줄, CBCMP-A 29.7%", len(규칙) == 5 and 규칙.iloc[0]["규칙 FALSE 제거율"] == "29.7%", 규칙)

at.sidebar.radio(key="p4_proc").set_value("PC").run()
확인("PC 고르면 ④ 규칙 2줄, ⑤ PC 한계만", len(at.dataframe[2].value) == 2 and "**PC**" in at.markdown[-1].value
     and "**RMG**" not in at.markdown[-1].value)

print(f"\n{sum(결과)}/{len(결과)} 통과")
sys.exit(0 if all(결과) else 1)
