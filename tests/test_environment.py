"""Checks that the container matches the pinned environment."""

import sys
from importlib.metadata import version
from pathlib import Path

import dhm

ROOT = Path(__file__).resolve().parents[1]


def test_python_version():
    assert sys.version_info[:2] == (3, 12)


def test_package_is_imported_from_the_working_tree():
    assert Path(dhm.__file__).resolve() == ROOT / "dhm" / "__init__.py"


def test_installed_versions_match_lock_file():
    lines = (ROOT / "requirements.lock").read_text().splitlines()
    pins = dict(line.split("==") for line in lines if line and not line.startswith("#"))
    assert pins
    assert {name: version(name) for name in pins} == pins
