"""The script `wrap_python_code()` builds, run by a real interpreter."""

import math
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest

from exxec import LocalExecutionEnvironment
from exxec.events import ProcessErrorEvent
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


@pytest.mark.parametrize(
    "name", ["asyncio", "json", "inspect", "traceback", "print", "type", "str", "callable", "ast"]
)
def test_code_can_use_any_name(name: str, tmp_path: Path) -> None:
    assert run(f"{name} = 5\n_result = {name}", tmp_path) == (5, None, "")
    code = f"{name} = 5\ndef main(): raise ValueError('the real error')"
    result, error, _ = run(code, tmp_path)
    assert result is None
    assert error is not None
    assert (error["type"], error["error"]) == ("ValueError", "the real error")


def test_wrapper_adds_only_modules_to_the_namespace(tmp_path: Path) -> None:
    code = "def main(): return sorted(name for name in globals() if not name.startswith('__'))"
    names = ["asyncio", "inspect", "json", "main", "traceback"]
    assert run(code, tmp_path) == (names, None, "")


def test_results_json_has_no_notation_for(tmp_path: Path) -> None:
    result, error, _ = run("_result = [float('nan'), float('inf'), 1]", tmp_path)
    assert error is None
    assert math.isnan(result[0])
    assert result[1:] == [math.inf, 1]
    assert run("_result = {(1, 2): 3}", tmp_path) == ("{(1, 2): 3}", None, "")
    assert run("_result = [1]\n_result.append(_result)", tmp_path) == ("[1, [...]]", None, "")


async def test_streamed_nan_result_is_no_error() -> None:
    async with LocalExecutionEnvironment(isolated=True) as env:
        events = [event async for event in env.stream_code("_result = float('nan')")]
    assert events[-1].event_type == "completed"


EXITS: list[tuple[str, Any]] = [
    ("sys.exit()", None),
    ("_result = 5\nsys.exit(0)", 5),
    ("def main(): raise RuntimeError\nsys.exit(0)", None),
    ("def main(): sys.exit(0)", None),
    ("async def main(): sys.exit()", None),
    ("def main(): return 0\nsys.exit(main())", 0),
]


@pytest.mark.parametrize(("code", "expected"), EXITS)
async def test_exit_with_status_0_is_a_success(code: str, expected: Any) -> None:
    code = f"import sys\nprint('ran')\n{code}"
    for isolated in (True, False):
        async with LocalExecutionEnvironment(isolated=isolated) as env:
            result = await env.execute(code)
            assert (result.success, result.result, result.error) == (True, expected, None)
            last = [event async for event in env.stream_code(code)][-1]
            assert last.event_type == "completed"


@pytest.mark.parametrize(
    "code", ["sys.exit(3)", "def main(): sys.exit(3)", "async def main(): sys.exit(3)"]
)
async def test_exit_with_another_status_is_a_failure(code: str) -> None:
    for isolated in (True, False):
        async with LocalExecutionEnvironment(isolated=isolated) as env:
            result = await env.execute(f"import sys\n{code}")
            assert (result.success, result.exit_code) == (False, 3)
            last = [event async for event in env.stream_code(f"import sys\n{code}")][-1]
            assert isinstance(last, ProcessErrorEvent)
            assert last.exit_code == 3  # noqa: PLR2004


@pytest.mark.parametrize("raised", ["SystemExit('message')", "KeyboardInterrupt('message')"])
async def test_in_process_code_cannot_end_the_host_program(raised: str) -> None:
    async with LocalExecutionEnvironment() as env:
        for code in (f"raise {raised}", f"async def main(): raise {raised}"):
            result = await env.execute(code)
            assert (result.success, result.error) == (False, "message")
            assert result.error_type == raised.partition("(")[0]
            last = [event async for event in env.stream_code(code)][-1]
            assert isinstance(last, ProcessErrorEvent)
            assert last.error == "message"


async def test_execute_script_with_a_main_guard() -> None:
    script = (
        "# /// script\n# dependencies = []\n# ///\n"
        "def main():\n    print('ran')\n\nif __name__ == '__main__':\n    main()\n"
    )
    result = await LocalExecutionEnvironment.execute_script(script, isolated=True)
    assert result.success, result.error
    assert (result.stdout or "").split() == ["ran"]


@pytest.mark.parametrize("isolated", [True, False])
@pytest.mark.parametrize(("prefix", "wait"), [("", ""), ("async ", "await ")])
async def test_main_that_calls_itself_takes_one_frame_per_level(
    prefix: str, wait: str, isolated: bool
) -> None:
    code = f"{prefix}def main(level=600):\n    return level and {wait}main(level - 1)\n"
    async with LocalExecutionEnvironment(isolated=isolated, executable=sys.executable) as env:
        for _ in range(2):
            result = await env.execute(code)
            assert result.success, result.error
            assert result.result == 0


def test_function_that_replaces_main(tmp_path: Path) -> None:
    code = (
        "def main():\n"
        "    global main\n"
        "    main = lambda: 'replaced'\n"
        "    return 'first'\n\n"
        "first = main()\n"
        "print(first, main())"
    )
    assert run(code, tmp_path) == ("first", None, "first replaced\n")
