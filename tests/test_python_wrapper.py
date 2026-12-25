"""The script `wrap_python_code()` builds, run by a real interpreter."""

import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest

from exxec import LocalExecutionEnvironment
from exxec.parse_output import parse_output, strip_result_line, wrap_python_code


if TYPE_CHECKING:
    from pathlib import Path


def run(code: str, directory: Path) -> tuple[Any, dict[str, Any] | None, str]:
    """Run wrapped code from a file; return its result, error and output."""
    script = directory / "script.py"
    script.write_text(wrap_python_code(code), encoding="utf-8")
    process = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=60, check=False
    )
    assert process.returncode == 0, process.stderr
    return *parse_output(process.stdout), strip_result_line(process.stdout)


@pytest.mark.parametrize(
    "code",
    [
        "def main():\n    print('ran')\n    return 5\n\nif __name__ == '__main__':\n    main()",
        "import asyncio\nasync def main():\n    print('ran')\n    return 5\n\nasyncio.run(main())",
        "def main(number):\n    print('ran')\n    return number\n\nmain(5)",
        "def main():\n    print('ran')\n    return 5",
        "async def main():\n    print('ran')\n    return 5",
    ],
    ids=["guard", "async-call", "call-with-argument", "no-guard", "async-no-guard"],
)
def test_main_runs_once_and_gives_the_result(code: str, tmp_path: Path) -> None:
    assert run(code, tmp_path) == (5, None, "ran\n")


def test_guard_that_does_not_call_main_still_runs(tmp_path: Path) -> None:
    code = "def run():\n    print('ran')\n\nif __name__ == '__main__':\n    run()\n    _result = 5"
    assert run(code, tmp_path) == (5, None, "ran\n")


def test_future_imports(tmp_path: Path) -> None:
    code = (
        '"""Docstring."""\n'
        "from __future__ import annotations\n"
        "def function(x: undefined): ...\n"
        "_result = [__doc__, function.__annotations__['x']]"
    )
    assert run(code, tmp_path) == (["Docstring.", "undefined"], None, "")


def test_traceback_shows_the_codes_own_lines(tmp_path: Path) -> None:
    script = tmp_path / "script.py"
    code = "\n\ndef main():\n    raise ValueError('boom')"
    script.write_text(wrap_python_code(code), encoding="utf-8")
    output = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, check=True
    )
    assert "line 4, in main\\n    raise ValueError('boom')\\n" in output.stdout


async def test_execute_script_with_a_main_guard() -> None:
    script = (
        "# /// script\n# dependencies = []\n# ///\n"
        "def main():\n    print('ran')\n\nif __name__ == '__main__':\n    main()\n"
    )
    result = await LocalExecutionEnvironment.execute_script(script, isolated=True)
    assert result.success, result.error
    assert (result.stdout or "").split() == ["ran"]
