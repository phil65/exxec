"""PEP 723 scripts in the local environment."""

import logging
import os
import sys
from typing import TYPE_CHECKING

import pytest

from exxec import LocalExecutionEnvironment
from exxec.pep723 import DependencyError


if TYPE_CHECKING:
    from pathlib import Path


posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell script")

SCRIPT = """\
# /// script
# requires-python = "{python}"
# dependencies = [{dependencies}]
# ///
import os
print("ran")
_result = os.getpid()
"""


def script(*dependencies: str, python: str = ">=3") -> str:
    return SCRIPT.format(python=python, dependencies=", ".join(map(repr, dependencies)))


@pytest.fixture
def interpreter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A `python3` that logs what `pip install` gets instead of installing it."""
    log = tmp_path / "installed"
    python = tmp_path / "python3"
    python.write_text(
        "#!/bin/sh\n"
        f'if [ "$1 $2" = "-m pip" ]; then shift 3; echo "$@" >> "{log}"; exit; fi\n'
        f'exec "{sys.executable}" "$@"\n'
    )
    python.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    return log


@posix_only
async def test_script_with_missing_dependencies_runs_isolated(interpreter: Path) -> None:
    for code in (script("no-such-package-exxec"), script("no-such-package-exxec, x")):
        result = await LocalExecutionEnvironment.execute_script(code)
        assert result.success, result.error
        assert result.result != os.getpid()
    stream = LocalExecutionEnvironment.execute_script_stream(
        script("no-such-package-exxec").replace("\n", "\r\n")
    )
    assert "".join([chunk async for chunk in stream]).split() == ["ran"]
    assert interpreter.read_text().splitlines() == [
        "no-such-package-exxec",
        "no-such-package-exxec, x",
        "no-such-package-exxec",
    ]


async def test_script_whose_dependencies_are_installed_stays_in_process() -> None:
    for code in (script(), script("pytest")):
        assert (await LocalExecutionEnvironment.execute_script(code)).result == os.getpid()


async def test_dependencies_skipped_on_request_are_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    code = script("no-such-package-exxec")
    with caplog.at_level(logging.WARNING):
        result = await LocalExecutionEnvironment.execute_script(code, isolated=False)
    assert result.success
    assert "no-such-package-exxec" in caplog.text


@pytest.mark.parametrize("isolated", [True, False])
async def test_requires_python_is_checked(isolated: bool) -> None:
    code = script(python=">=9.0")
    with pytest.raises(DependencyError, match=r"requires Python >=9\.0"):
        await LocalExecutionEnvironment.execute_script(code, isolated=isolated)
    with pytest.raises(DependencyError, match=r"requires Python >=9\.0"):
        [_ async for _ in LocalExecutionEnvironment.execute_script_stream(code, isolated=isolated)]
    result = await LocalExecutionEnvironment.execute_script(script(), isolated=isolated)
    assert result.success, result.error
