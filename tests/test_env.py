"""Smoke test compiled and principal ML imports; no data or model downloads."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "check_env", Path(__file__).resolve().parents[1] / "scripts" / "check_env.py"
)
check_env = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_env)


@pytest.mark.parametrize("module", check_env.PACKAGES.values())
def test_dependency_import(module):
    assert __import__(module) is not None
