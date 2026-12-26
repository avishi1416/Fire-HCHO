from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.mark.parametrize("page", ["india_page", "aqi_page", "hotspot_page", "series_page", "scores_page"])
def test_page_opens(page):
    code = Path(APP).read_text(encoding="utf8").split("st.navigation(")[0].replace("Path(__file__)", f"Path({APP!r})") + f"\n{page}()\n"
    at = AppTest.from_string(code, default_timeout=60).run()
    assert not at.exception, at.exception
    for box in range(len(at.selectbox)):  # every choice must draw, not only the first
        for option in at.selectbox[box].options:
            at.selectbox[box].select(option).run()
            assert not at.exception, (option, at.exception)
