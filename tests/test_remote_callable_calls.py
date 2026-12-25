"""Calls of `create_remote_callable()` functions, in a local environment."""

import asyncio
import importlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest

from exxec import LocalExecutionEnvironment
from exxec.remote_callable import MAX_COMMAND_LENGTH, create_remote_callable


if TYPE_CHECKING:
    from types import ModuleType


pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell command lines")

MODULE = """
import asyncio

async def add_one(x: int) -> int:
    await asyncio.sleep(0)
    return x + 1

def noisy(x, end="\\n"):
    print("working ...", end=end)
    return x

def length(*texts, sep=""):
    return len(sep.join(texts))

def leave():
    raise SystemExit(0)

def fail():
    raise ValueError("boom")

class Outer:
    class Inner:
        @staticmethod
        def same(x):
            return x
"""


@pytest.fixture
def remote_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    package = tmp_path / "exxec_remote_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("from exxec_remote_pkg.functions import length\n")
    (package / "functions.py").write_text(MODULE)
    # A function and a module of the same name: `from package import name` gives the function
    (package / "length.py").write_text("")
    (package / "broken.py").write_text("import exxec_missing_dependency")
    # `python` has to be this interpreter
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.syspath_prepend(str(tmp_path))
    return importlib.import_module("exxec_remote_pkg.functions")


async def call(function: Any, *args: Any, **kwargs: Any) -> Any:
    remote = create_remote_callable(function, LocalExecutionEnvironment, dependencies=[])
    return await remote(*args, **kwargs)


async def test_async_function_is_awaited(remote_module: Any) -> None:
    assert await call(remote_module.add_one, 1) == 2  # noqa: PLR2004


async def test_function_can_print(remote_module: Any) -> None:
    assert await call(remote_module.noisy, {"a": [1, None]}) == {"a": [1, None]}
    assert await call(remote_module.noisy, "it's", end="") == "it's"


async def test_nested_functions_and_import_paths(remote_module: Any) -> None:
    name = "exxec_remote_pkg.functions"
    assert await call(remote_module.Outer.Inner.same, 5) == 5  # noqa: PLR2004
    assert await call(f"{name}.Outer.Inner.same", 5) == 5  # noqa: PLR2004
    assert await call(f"{name}.length", "ab", "c", sep="-") == 4  # noqa: PLR2004
    assert await call("exxec_remote_pkg.length", "ab") == 2  # noqa: PLR2004
    with pytest.raises(RuntimeError, match="exxec_missing_dependency"):
        await call("exxec_remote_pkg.broken.function")


async def test_large_arguments(remote_module: Any) -> None:
    text = "it's " * 60_000
    files = []

    class Environment(LocalExecutionEnvironment):
        async def execute_command(self, command: str, *, timeout: float | None = None) -> Any:
            assert len(command) < 2.5 * MAX_COMMAND_LENGTH
            result = await super().execute_command(command, timeout=timeout)
            if command == "mktemp":
                files.append((result.stdout or "").strip())
            return result

    remote = create_remote_callable(remote_module.length, Environment, dependencies=[])
    assert await remote(text) == len(text)
    assert len(files) == 1
    assert not Path(files[0]).exists()


async def test_failures(remote_module: Any) -> None:
    with pytest.raises(RuntimeError, match="boom"):
        await call(remote_module.fail)
    with pytest.raises(RuntimeError, match="reported no result"):
        await call(remote_module.leave)


async def test_functions_of_the_main_module(remote_module: Any, tmp_path: Path) -> None:
    script = tmp_path / "main.py"
    script.write_text(
        "import asyncio, json, sys\n"
        "from exxec import LocalExecutionEnvironment\n"
        "from exxec.remote_callable import create_remote_callable\n"
        # `json` and `sys` are there without an import in the function
        "async def double(x, text=json.dumps('working')):\n"
        "    print(text, file=sys.stdout)\n    return {'doubled': x * 2}\n"
        "if __name__ == '__main__':\n"
        "    remote = create_remote_callable(double, LocalExecutionEnvironment)\n"
        "    print(asyncio.run(remote(4)))\n"
    )
    command = shlex.join([sys.executable, str(script)])
    out = await asyncio.to_thread(
        subprocess.run, command, shell=True, capture_output=True, text=True, check=False
    )
    assert out.stdout == "{'doubled': 8}\n", out.stderr
