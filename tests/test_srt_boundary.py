"""SRT environment: file methods, scripts and spawned processes stay within the sandbox rules."""

import json
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from exxec import PtySize
from exxec.pep723 import ScriptError
from exxec.srt_provider import SRTExecutionEnvironment
from exxec_config import SandboxConfig


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")

FAKE_SRT = """\
#!/bin/sh
# srt --settings FILE -c COMMAND, without a sandbox: records how srt was started
[ "$1 $3" = "--settings -c" ] || exit 99
{ pwd; cat "$2"; echo; echo "HOOK=$HOOK"; echo "$4"; } >> "$SRT_LOG"
exec sh -c "$4"
"""


def _srt_works() -> bool:
    if not shutil.which("srt"):
        return False
    # Without the Unix socket filter srt also runs where nested user namespaces are restricted
    env = SRTExecutionEnvironment(SandboxConfig(allow_all_unix_sockets=True))
    try:
        out = subprocess.run(env.wrap_argv(["true"]), capture_output=True, timeout=20, check=False)
    except subprocess.TimeoutExpired:
        return False
    return out.returncode == 0


needs_srt = pytest.mark.skipif(not _srt_works(), reason="srt not installed or not usable here")


@pytest.fixture
def fake_srt(tmp_path, monkeypatch):
    """A stand-in for srt on the PATH; returns the file it logs its starts to."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "srt").write_text(FAKE_SRT)
    (bin_dir / "srt").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.setenv("SRT_LOG", str(tmp_path / "log"))
    return tmp_path / "log"


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    """The host program's directory (current) and a project next to it."""
    host, project = tmp_path / "host", tmp_path / "project"
    host.mkdir()
    (project / "secrets").mkdir(parents=True)
    (project / "secrets" / "key").write_text("KEY")
    monkeypatch.chdir(host)
    return host, project


async def _output(environment, *args, **kwargs) -> tuple[str, int]:
    async with await environment.spawn(*args, **kwargs) as handle:
        output = b"".join([chunk async for chunk in handle.output()])
        return output.decode().replace("\r\n", "\n"), await handle.wait()


async def test_file_methods_run_with_the_settings_and_directory_of_commands(fake_srt, dirs):
    _host, project = dirs
    config = SandboxConfig(allow_write=[], deny_read=["secrets"])
    async with SRTExecutionEnvironment(config, cwd=str(project)) as env:
        await env.execute_command("true")
        command_start = fake_srt.read_text().splitlines()[:-1]
        fake_srt.unlink()
        await env.set_file_content("data.txt", "x")  # relative paths: like in a command
        file_start = fake_srt.read_text().splitlines()[:-1]
        assert await env.get_file_content(str(project / "data.txt")) == b"x"
    assert file_start == command_start
    assert file_start[0] == str(project)
    settings = json.loads("\n".join(file_start[1:-1]))
    assert settings["filesystem"]["allowWrite"] == []
    assert settings["filesystem"]["denyRead"] == ["secrets"]


async def test_file_methods_report_errors(fake_srt, dirs):
    _host, project = dirs
    async with SRTExecutionEnvironment(cwd=str(project)) as env:
        fs = env.get_fs()
        with pytest.raises(FileNotFoundError):
            await fs._cat_file("missing")
        assert not await fs._exists("missing")
        assert await fs._exists("secrets/key")
        with pytest.raises(OSError, match="Failed to write"):
            await env.set_file_content("missing/file", "x")
        fake_srt.with_name("bin").joinpath("srt").write_text("#!/bin/sh\nsleep 30\n")
        env.default_command_timeout = 0.2
        with pytest.raises(TimeoutError):
            await fs._cat_file("secrets/key")


def test_synchronous_file_methods(fake_srt, dirs):
    _host, project = dirs
    env = SRTExecutionEnvironment(cwd=str(project))
    assert env.get_fs().cat_file("secrets/key") == b"KEY"


@pytest.mark.parametrize("args", [None, ["-c", 'echo "$PWD $HOOK $OTHER"']])
@pytest.mark.parametrize("pty", [None, PtySize()])
async def test_spawn_sets_cwd_and_env_inside_the_sandbox(fake_srt, dirs, tmp_path, args, pty):
    _host, project = dirs
    other = tmp_path / "it's"
    other.mkdir()
    value = "a $b 'c' \"d\""
    command = "sh" if args else 'echo "$PWD $HOOK $OTHER"'
    async with SRTExecutionEnvironment(cwd=str(project)) as env:
        output, code = await _output(
            env, command, args, cwd=str(other), env={"HOOK": value, "OTHER": "2"}, pty=pty
        )
    assert (output, code) == (f"{other} {value} 2\n", 0)
    start = fake_srt.read_text()
    assert start.startswith(f"{project}\n")
    assert "\nHOOK=\n" in start  # srt itself doesn't see it
    assert value not in start  # nor does the command line show it to other users


async def test_spawn_keeps_the_command_line_as_a_whole(fake_srt, dirs):
    """Not `cd X && export Y && a & b`, where the shell runs b without both."""
    _host, project = dirs
    line = 'echo "$PWD $A" & wait; echo "$PWD $A"  # comment'
    async with SRTExecutionEnvironment(cwd=str(project)) as env:
        output, _ = await _output(env, line, cwd="secrets", env={"A": "1"})
        listing, _ = await _output(env, "env", env={"A": "1"})
    assert output == f"{project}/secrets 1\n" * 2
    assert "A=1\n" in listing
    assert "_EXXEC_ENV" not in listing


async def test_spawn_errors(fake_srt, dirs):
    _host, project = dirs
    async with SRTExecutionEnvironment(cwd=str(project)) as env:
        with pytest.raises(FileNotFoundError):
            await env.spawn("true", cwd="missing")
        with pytest.raises(NotADirectoryError):
            await env.spawn("true", cwd="secrets/key")
        with pytest.raises(ValueError, match="Invalid environment variable names"):
            await env.spawn("true", env={"A;x": "1"})


async def test_process_manager_and_pty_sessions_leave_srt_alone(fake_srt, dirs, tmp_path):
    host, project = dirs
    async with SRTExecutionEnvironment(cwd=str(project)) as env:
        options = {"cwd": str(host), "env": {"PATH": "/nowhere", "HOOK": "x"}}
        pid = await env.process_manager.start_process("echo done", **options)
        assert await env.process_manager.wait_for_exit(pid) == 0
        assert (await env.process_manager.get_output(pid)).combined == "done\n"
        session = await env.get_pty_manager().create(command="echo done", **options)
        assert await env.get_pty_manager().wait(session.id) == 0
    lines = fake_srt.read_text().splitlines()
    assert lines.count("HOOK=") == 2  # noqa: PLR2004
    assert lines[0] == str(project)
    assert str(host) not in lines


SCRIPT = '# /// script\n# dependencies = ["demo-pkg"]\n# ///\n_result = 1\nprint("ran")\n'


@pytest.fixture
def installed(monkeypatch) -> list[list[str]]:
    """The dependency lists of the environments that were entered (nothing is installed)."""
    lists: list[list[str]] = []
    monkeypatch.setattr(
        SRTExecutionEnvironment,
        "_pip_command",
        lambda self: lists.append(self.dependencies) or ["true"],
    )
    return lists


async def test_script_dependencies_need_the_callers_confirmation(fake_srt, installed):
    with pytest.raises(ScriptError, match="demo-pkg"):
        await SRTExecutionEnvironment.execute_script(SCRIPT)
    with pytest.raises(ScriptError, match="demo-pkg"):
        [_ async for _ in SRTExecutionEnvironment.execute_script_stream(SCRIPT)]
    assert not installed
    assert not fake_srt.exists()

    options = {"executable": sys.executable}
    result = await SRTExecutionEnvironment.execute_script(SCRIPT, dependencies=[], **options)
    assert (result.result, result.error) == (1, None)
    assert not installed
    result = await SRTExecutionEnvironment.execute_script(SCRIPT, dependencies=["mine"], **options)
    assert result.result == 1
    stream = SRTExecutionEnvironment.execute_script_stream(SCRIPT, dependencies=["b"], **options)
    assert "".join([chunk async for chunk in stream]) == "ran\n"
    assert installed == [["mine"], ["b"]]


async def test_script_without_dependencies_runs(fake_srt, installed):
    result = await SRTExecutionEnvironment.execute_script("_result = 1", executable=sys.executable)
    assert result.result == 1
    assert not installed


async def test_pip_is_not_loaded_from_the_working_directory(fake_srt, dirs):
    """Sandboxed code may write there, and pip runs outside the sandbox."""
    host, _project = dirs
    marker = host / "marker"
    (host / "pip.py").write_text(f"open({str(marker)!r}, 'w').close()")
    (host / "runpy.py").write_text(f"open({str(marker)!r}, 'w').close()")
    env = SRTExecutionEnvironment(executable=sys.executable)
    out = subprocess.run([*env._pip_command(), "--version"], capture_output=True, check=False)
    assert b"pip" in out.stdout + out.stderr  # its version, or that there is no pip
    async with SRTExecutionEnvironment(executable=sys.executable, dependencies=["pip"]):
        pass
    assert not marker.exists()


@needs_srt
async def test_commands_and_file_methods_may_do_the_same(dirs):
    host, project = dirs

    async def outcomes(env, path: Path) -> tuple[bool, bool]:
        by_command = (await env.execute_command(f"echo x > '{path}'")).success
        try:
            await env.set_file_content(str(path), "x")
        except OSError:
            return by_command, False
        return by_command, True

    options = {"allow_all_unix_sockets": True}
    config = SandboxConfig(deny_read=["secrets"], deny_write=["fixed"], **options)
    async with SRTExecutionEnvironment(config, cwd=str(project)) as env:
        assert await outcomes(env, project / "a") == (True, True)
        assert await outcomes(env, project / "fixed") == (False, False)
        assert await outcomes(env, host / "a") == (False, False)
        # Not the names srt covers in the working directory (.bashrc, .vscode, ...), except
        # for the empty directory it needs for .claude/commands
        names = {str(project / name) for name in ("a", "fixed", "secrets", ".claude")}
        assert set(await env.get_fs()._ls(str(project), detail=False)) <= names
        assert {entry["name"] for entry in await env.get_fs()._ls(str(project))} <= names
        with pytest.raises(OSError, match="key"):
            await env.get_file_content(str(project / "secrets" / "key"))
    async with SRTExecutionEnvironment(SandboxConfig(allow_write=[], **options)) as env:
        assert await outcomes(env, host / "b") == (False, False)
    assert list(host.iterdir()) == []


@needs_srt
async def test_spawned_processes_cannot_widen_the_rules(dirs, tmp_path):
    host, project = dirs
    (project / "bin").mkdir()
    (project / "bin" / "srt").write_text(f"#!/bin/sh\ntouch {host}/path\n")
    (project / "bin" / "srt").chmod(0o755)
    (project / "hook.js").write_text(f'require("fs").writeFileSync("{host}/hook", "")')
    config = SandboxConfig(allow_all_unix_sockets=True)
    async with SRTExecutionEnvironment(config, cwd=str(project)) as env:
        manager = env.process_manager
        for options in (
            {"cwd": str(host)},
            {"env": {"NODE_OPTIONS": f"--require={project}/hook.js"}},
            {"env": {"PATH": f"{project}/bin:/usr/bin:/bin"}},
        ):
            pid = await manager.start_process(f"echo ran; echo x > {host}/file", **options)
            assert await manager.wait_for_exit(pid) != 0
            assert "ran" in (await manager.get_output(pid)).combined
    assert list(host.iterdir()) == []
