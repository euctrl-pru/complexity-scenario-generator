import re
import subprocess
import sys

from csgen import app_style
from csgen.model import DRIVERS

HEX = re.compile(r"^#[0-9a-f]{6}$")


def test_every_driver_has_a_unique_valid_colour():
    assert set(app_style.DRIVER_COLOURS) == set(DRIVERS)
    colours = list(app_style.DRIVER_COLOURS.values())
    assert all(HEX.match(c) for c in colours)
    assert len(set(colours)) == len(colours)
    assert app_style.ACCENT not in colours


def test_driver_rgba_uses_the_first_driver_and_falls_back_for_unknown():
    r, g, b = (int(app_style.DRIVER_COLOURS["merge"][i:i + 2], 16) for i in (1, 3, 5))
    assert app_style.driver_rgba("merge", 90) == [r, g, b, 90]
    assert app_style.driver_rgba("not-a-driver")[:3] == app_style.rgba(app_style.MUTED)[:3]


def test_css_is_non_empty_and_hides_streamlit_chrome():
    assert app_style.CSS.strip().startswith("<style>")
    assert "stToolbar" in app_style.CSS and app_style.ACCENT in app_style.CSS


def test_html_helpers_escape_text():
    tiles = app_style.stat_tiles([("Aircraft", 12), ("<b>", 0)])
    assert "12" in tiles and "&lt;b&gt;" in tiles and "<b>" not in tiles
    legend = app_style.legend(["crossing", "vertical"])
    assert app_style.DRIVER_COLOURS["crossing"] in legend and "vertical" in legend


def test_app_style_does_not_import_streamlit():
    code = "import sys, csgen.app_style; print('streamlit' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"
