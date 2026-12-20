"""대시보드가 에러 없이 뜨는지 확인. 실행: 저장소 폴더에서  python tests/check_dashboard.py"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

앱 = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
at = AppTest.from_file(str(앱), default_timeout=60).run()
assert not at.exception, at.exception
assert len(at.get("iframe")) == 1, "HTML이 화면에 없음"
print("통과")
