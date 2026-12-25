"""PEP 723 scripts in the local environment."""

import asyncio
import importlib.util
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZipFile

import pytest

from exxec import LocalExecutionEnvironment
from exxec.pep723 import DependencyError, missing_dependencies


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
    """An interpreter whose pip only takes a target directory, and installs `packaged` there."""
    python = tmp_path / "python3"
    python.write_text(
        "#!/bin/sh\n"
        'if [ "$1 $2" != "-m pip" ]; then\n'
        f'  exec "{sys.executable}" "$@"\n'
        "fi\n"
        f'echo "$@" >> "{tmp_path}/installed"\n'
        '[ "$4 $5" = "--no-compile --target" ] || exit 1\n'
        'case "$*" in\n'
        '  *hangs*) echo > "$6/partial"; sleep 60;;\n'
        '  *fails*) echo > "$6/partial"; echo "no matching distribution" >&2; exit 1;;\n'
        "esac\n"
        'echo "where = __file__" > "$6/packaged.py"\n'
        'mkdir "$6/bin"\n'
        "printf '#!/bin/sh\\necho from its program\\n' > \"$6/bin/packaged\"\n"
        'chmod +x "$6/bin/packaged"\n'
    )
    python.chmod(0o755)
    (tmp_path / "temp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temp"))
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    return python


def installed(interpreter: Path) -> list[str]:
    """The dependencies of each `pip install`, and that no directory is left of them."""
    assert not list((interpreter.parent / "temp").iterdir())
    calls = (interpreter.parent / "installed").read_text().splitlines()
    return [call.split(maxsplit=5)[-1].split(" ", 1)[-1] for call in calls]


@posix_only
async def test_script_with_missing_dependencies_runs_isolated(interpreter: Path) -> None:
    python = str(interpreter)
    for code in (script("no-such-package-exxec"), script("no-such-package-exxec, x")):
        result = await LocalExecutionEnvironment.execute_script(code, executable=python)
        assert result.success, result.error
        assert result.result != os.getpid()
    stream = LocalExecutionEnvironment.execute_script_stream(
        script("no-such-package-exxec").replace("\n", "\r\n"), executable=python
    )
    assert "".join([chunk async for chunk in stream]).split() == ["ran"]
    assert installed(interpreter) == [
        "no-such-package-exxec",
        "no-such-package-exxec, x",
        "no-such-package-exxec",
    ]


@posix_only
async def test_dependencies_are_installed_for_the_script_only(
    interpreter: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = (
        script("packaged")
        + """
import subprocess
import packaged
def main():
    program = subprocess.run(["packaged"], capture_output=True, text=True)
    return [packaged.where, program.stdout.strip(), os.environ.get("OF_THE_HOST"), os.environ["A"]]
"""
    )
    monkeypatch.setenv("OF_THE_HOST", "1")
    run = LocalExecutionEnvironment.execute_script
    results = await asyncio.gather(
        *(run(code, executable=str(interpreter), env_vars={"A": str(n)}) for n in range(3))
    )
    where = set()
    for n, result in enumerate(results):
        assert result.success, result.error
        path, *others = result.result
        assert others == ["from its program", "1", str(n)]
        assert Path(path).parents[1].samefile(interpreter.parent / "temp")
        where.add(path)
    assert len(where) == len(results)
    assert installed(interpreter) == ["packaged"] * 3


@posix_only
async def test_script_is_told_that_a_dependency_cannot_be_installed(interpreter: Path) -> None:
    code, python = script("fails-exxec"), str(interpreter)
    message = "Installing fails-exxec failed: no matching distribution"
    with pytest.raises(DependencyError, match=message):
        await LocalExecutionEnvironment.execute_script(code, executable=python)
    with pytest.raises(DependencyError, match=message):
        [_ async for _ in LocalExecutionEnvironment.execute_script_stream(code, executable=python)]
    with pytest.raises(DependencyError, match=r"timed out after 0\.5 seconds"):
        await LocalExecutionEnvironment.execute_script(
            script("hangs-exxec"), executable=python, default_command_timeout=0.5
        )
    assert not list((interpreter.parent / "temp").iterdir())


@posix_only
async def test_nothing_is_left_of_a_cancelled_script(interpreter: Path) -> None:
    waiting = script("packaged") + "\nimport time\nprint(flush=True)\ntime.sleep(60)"
    for code, begun in ((script("hangs-exxec"), "*/partial"), (waiting, "*/packaged.py")):
        run = LocalExecutionEnvironment.execute_script(code, executable=str(interpreter))
        task = asyncio.create_task(run)
        async with asyncio.timeout(20):
            while not list((interpreter.parent / "temp").glob(begun)):
                await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert installed(interpreter)


@posix_only
async def test_script_runs_with_another_version_if_the_right_one_cannot_be_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))  # no uv
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    code = script("pytest<1") + "\nimport sys, pytest\n_result = sys.executable"
    with caplog.at_level(logging.WARNING):
        result = await LocalExecutionEnvironment.execute_script(code)
    assert result.success, result.error
    # The interpreter of this process, which has the packages the script used before
    assert result.result == sys.executable
    assert "pytest<1" in caplog.text


@posix_only
async def test_package_is_installed_by_pip_or_uv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uv = shutil.which("uv")
    if uv is None and importlib.util.find_spec("pip") is None:
        pytest.skip("needs pip or uv")
    programs, wheels = tmp_path / "bin", tmp_path / "wheels"
    programs.mkdir()
    wheels.mkdir()
    if uv is not None:
        (programs / "uv").symlink_to(uv)
    monkeypatch.setenv("PATH", str(programs))  # without another `python3`
    for name in ("PIP", "UV"):
        monkeypatch.setenv(f"{name}_NO_INDEX", "1")
        monkeypatch.setenv(f"{name}_FIND_LINKS", str(wheels))
    info = "exxec_demo-1.0.dist-info"
    with ZipFile(wheels / "exxec_demo-1.0-py3-none-any.whl", "w") as wheel:
        wheel.writestr("exxec_demo.py", "def show():\n    print('demo')\n")
        metadata = "Metadata-Version: 2.1\nName: exxec-demo\nVersion: 1.0\n"
        wheel.writestr(f"{info}/METADATA", metadata)
        wheel.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nTag: py3-none-any\n")
        wheel.writestr(f"{info}/entry_points.txt", "[console_scripts]\ndemo = exxec_demo:show\n")
        files = ["exxec_demo.py", *(f"{info}/{name}" for name in ("METADATA", "WHEEL", "RECORD"))]
        files.append(f"{info}/entry_points.txt")
        wheel.writestr(f"{info}/RECORD", "".join(f"{name},,\n" for name in files))
    code = """
import subprocess, exxec_demo
def main():
    return subprocess.run(["demo"], capture_output=True, text=True).stdout.strip()
"""
    result = await LocalExecutionEnvironment.execute_script(script("exxec-demo") + code)
    assert result.success, result.error
    assert result.result == "demo"
    assert importlib.util.find_spec("exxec_demo") is None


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


def test_extras_count_as_dependencies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    info = tmp_path / "exxec_demo-1.0.dist-info"
    info.mkdir()
    requirements = [
        "no-such-package-exxec; extra == 'missing'",
        "pytest; extra == 'there'",
        "pytest<1; extra == 'other-version'",
        "exxec-demo[there,all]; extra == 'all'",
        "exxec-demo[missing]; extra == 'nested'",
        "no-such-package-exxec; extra == 'there' and python_version < '3'",
    ]
    lines = [f"Requires-Dist: {requirement}\n" for requirement in requirements]
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: exxec-demo\nVersion: 1.0\n" + "".join(lines)
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    fitting = ["exxec-demo", "exxec_demo[there]", "exxec-demo[all]>=1", "exxec-demo[no-extra]"]
    missing = ["exxec-demo[missing]", "Exxec-Demo[there,Other_Version]", "exxec-demo[nested]"]
    assert missing_dependencies([*fitting, *missing]) == missing
    assert missing_dependencies([*fitting, *missing], any_version=True) == []
