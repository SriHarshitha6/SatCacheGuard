"""Run SatCacheGuard built-in self-tests.

These tests call the same --self-test checks the user runs
manually. They do not download data and do not change the
science, program names, or run order.
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

SELF_TEST_PROGRAMS = [
    "link_budget.py",
    "weather.py",
    "scheduler.py",
    "carbon.py",
    "predict.py",
    "weather_sample.py",
    "predict_uncertainty.py",
    "dashboard.py",
]


@pytest.mark.parametrize("program", SELF_TEST_PROGRAMS)
def test_program_self_test(program):
    result = subprocess.run(
        [sys.executable, program, "--self-test"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, (
        f"{program} --self-test failed\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )
    assert "PASSED" in result.stdout


def test_main_programs_exist():
    programs = [
        "explore_satellites.py",
        "check_tle_epoch.py",
        "contact_windows.py",
        "check_windows.py",
        "link_budget.py",
        "weather.py",
        "scheduler.py",
        "carbon.py",
        "predict.py",
        "weather_sample.py",
        "predict_uncertainty.py",
        "dashboard.py",
    ]
    missing = [p for p in programs if not (ROOT / p).exists()]
    assert missing == []
