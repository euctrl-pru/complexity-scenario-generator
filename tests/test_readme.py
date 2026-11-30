"""The README's preset table lists exactly the presets that exist, with their evidence statistics."""

import re
from pathlib import Path

from csgen.config import list_presets, load_preset

README = Path(__file__).resolve().parents[1] / "README.md"
ROW = re.compile(r"^\| `(\w+)` \|.*\| `(\w+)` \|$")


def test_readme_preset_table_matches_the_presets():
    rows = [m.groups() for line in README.read_text().splitlines() if (m := ROW.match(line))]
    assert sorted(name for name, _ in rows) == list_presets()
    assert {name: evidence for name, evidence in rows} == {n: load_preset(n).evidence for n in list_presets()}
