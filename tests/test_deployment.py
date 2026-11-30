"""Deployment files (final review I6): what Streamlit Community Cloud installs is pinned and complete."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_PACKAGES = {"streamlit", "pydeck", "altair"}


def _requirements() -> list[str]:
    lines = (ROOT / "requirements.txt").read_text().splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


def _locked() -> dict[str, str]:
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    return {p["name"]: p["version"] for p in lock["package"]}


def test_requirements_install_the_checkout_in_editable_mode():
    assert _requirements()[0] == "-e ."


def test_app_packages_are_pinned_to_the_locked_versions_in_both_files():
    locked = _locked()
    pins = dict(ln.split("==") for ln in _requirements()[1:])
    assert set(pins) == APP_PACKAGES
    assert pins == {name: locked[name] for name in APP_PACKAGES}
    extra = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]["app"]
    assert sorted(extra) == sorted(f"{name}=={version}" for name, version in pins.items())


def test_every_third_party_import_of_the_app_is_declared():
    """The page and its helpers import nothing that only arrives as another package's dependency."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    declared = {re.split(r"[=<>!~ ]", d)[0].lower() for d in project["dependencies"]} | APP_PACKAGES
    declared |= {"yaml"}  # pyyaml
    imported = set()
    for path in (ROOT / "streamlit_app.py", ROOT / "src/csgen/app_style.py", ROOT / "src/csgen/app_view.py"):
        for m in re.finditer(r"^\s*(?:import|from)\s+([a-zA-Z_][\w]*)", path.read_text(), flags=re.M):
            imported.add(m.group(1))
    import sys

    third_party = {m for m in imported if m not in sys.stdlib_module_names and m != "csgen"}
    assert third_party <= declared, third_party - declared
    assert "altair" in third_party
