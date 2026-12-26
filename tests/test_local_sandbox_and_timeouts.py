"""Local / SRT environments: sandbox wrapping of code, timeouts that kill, decoding."""

import asyncio
import contextlib
import os
import shlex
import shutil
import subprocess
import sys
import uuid

import pytest

from exxec import LocalExecutionEnvironment
from exxec.srt_provider import SRTExecutionEnvironment
from exxec_config import SandboxConfig


posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX process groups")


class MarkingEnvironment(LocalExecutionEnvironment):
    """Stands in for a sandbox: wrapped processes see SANDBOXED=1."""

    def wrap_argv(self, argv: list[str]) -> list[str]:
        return ["env", "SANDBOXED=1", *argv]

    def wrap_command(self, command: str) -> str:
        return f"SANDBOXED=1 {command}"


SANDBOX_CHECK = "import os\n_result = os.environ.get('SANDBOXED')"


@posix_only
async def test_execute_goes_through_wrap_argv():
    async with MarkingEnvironment(isolated=True) as env:
        result = await env.execute(SANDBOX_CHECK)
    assert result.success, result.error
    assert result.result == "1"


@posix_only
async def test_stream_code_goes_through_wrap_argv():
    code = "import os\nprint('marker', os.environ.get('SANDBOXED'))"
    async with MarkingEnvironment(isolated=True) as env:
        events = [e async for e in env.stream_code(code)]
    assert "marker 1\n" in "".join(getattr(e, "data", "") for e in events), events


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


@pytest.mark.skipif(not _srt_works(), reason="srt not installed or not usable here")
async def test_srt_execute_honours_deny_read(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret")
    config = SandboxConfig(deny_read=[str(tmp_path)], allow_all_unix_sockets=True)
    code = f"_result = open({str(secret)!r}).read()"
    async with SRTExecutionEnvironment(config) as env:
        control = await env.execute("_result = 1 + 1")
        result = await env.execute(code)
    assert control.result == 2, control.error  # noqa: PLR2004
    assert result.result != "top secret"
    assert not result.success


def test_srt_gets_the_command_as_a_shell_line():
    """Srt quotes positional arguments: a whole line there is one (missing) program."""
    env = SRTExecutionEnvironment(SandboxConfig())
    try:
        prefix = ["srt", "--settings", str(env._settings_file), "-c"]
        *start, line = shlex.split(env.wrap_command("echo a && echo b"))
        assert (start, line.splitlines()[1:]) == (prefix, ["echo a && echo b"])
        *start, line = env.wrap_argv(["echo", "a b"])
        assert (start, line.splitlines()[1:]) == (prefix, ["exec echo 'a b'"])
    finally:
        env._cleanup_settings_file()


def test_srt_settings_file_is_write_protected_in_the_sandbox():
    """Srt re-reads the settings for each command: sandboxed code must not rewrite them."""
    import json

    env = SRTExecutionEnvironment(SandboxConfig(allow_write=[".", "/tmp"], deny_write=[".env"]))
    try:
        settings = json.loads(env._settings_file.read_text())
        assert settings["filesystem"]["denyWrite"] == [".env", str(env._settings_file.parent)]
    finally:
        env._cleanup_settings_file()


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_srt_settings_path_has_no_symlinks(tmp_path, monkeypatch):
    """Sandboxed code could swap a symlink in the path and so replace the policy."""
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    monkeypatch.setattr("tempfile.tempdir", str(link))
    env = SRTExecutionEnvironment(SandboxConfig())
    try:
        assert env._settings_file.parent.parent == real.resolve()
    finally:
        env._cleanup_settings_file()


@pytest.mark.skipif(not _srt_works(), reason="srt not installed or not usable here")
async def test_srt_code_cannot_rewrite_its_settings(tmp_path):
    import tempfile

    config = SandboxConfig(allow_write=[".", tempfile.gettempdir()], allow_all_unix_sockets=True)
    control = tmp_path / "control"
    async with SRTExecutionEnvironment(config) as env:
        settings = env._settings_file
        before = settings.read_text()
        await env.execute_command(
            f"echo ok > {control}; echo '{{}}' > '{settings}'; rm -f '{settings}'"
        )
        assert control.read_text() == "ok\n"  # the command ran and may write next to the file
        assert settings.read_text() == before


@pytest.mark.skipif(not _srt_works(), reason="srt not installed or not usable here")
async def test_srt_code_cannot_rewrite_the_settings_of_other_sandboxes(tmp_path):
    import tempfile

    config = SandboxConfig(allow_write=[".", tempfile.gettempdir()], allow_all_unix_sockets=True)
    control = tmp_path / "control"
    async with SRTExecutionEnvironment(config) as env, SRTExecutionEnvironment(config) as other:
        fs = other.get_fs()
        targets = [other._settings_file, fs._get_settings_file()]
        before = [path.read_text() for path in targets]
        try:
            for path in targets:
                await env.execute_command(
                    f"echo ok >> {control}; echo '{{}}' > '{path}'; rm -f '{path}'"
                )
            assert control.read_text() == "ok\nok\n"
            assert [path.read_text() for path in targets] == before
        finally:
            targets[1].unlink(missing_ok=True)


def _alive(marker: str) -> bool:
    out = subprocess.run(["pgrep", "-f", marker], capture_output=True, check=False)
    return out.returncode == 0


@posix_only
async def test_execute_command_timeout_kills_the_process_group():
    marker = f"41.{uuid.uuid4().int % 10**6}"
    env = LocalExecutionEnvironment()
    result = await env.execute_command(f"sleep {marker}; echo hi", timeout=0.5)
    assert result.error_type == "TimeoutError"
    await asyncio.sleep(0.2)
    assert not _alive(f"sleep {marker}")


@posix_only
async def test_isolated_execute_timeout_kills_the_process_group():
    marker = f"42.{uuid.uuid4().int % 10**6}"
    code = f"import subprocess\nsubprocess.run(['sleep', '{marker}'])"
    env = LocalExecutionEnvironment(isolated=True, default_command_timeout=0.5)
    result = await env.execute(code)
    assert not result.success
    await asyncio.sleep(0.2)
    assert not _alive(f"sleep {marker}")


async def test_execute_command_with_non_utf8_output():
    env = LocalExecutionEnvironment()
    cmd = f"{sys.executable} -c \"import sys; sys.stdout.buffer.write(b'ok\\xff\\n')\""
    result = await env.execute_command(cmd)
    assert result.success, result.error
    assert result.exit_code == 0
    assert result.stdout == "ok\ufffd\n"


async def test_isolated_execute_with_non_utf8_output():
    code = "import sys\nsys.stderr.buffer.write(b'\\xff')\n_result = 1"
    async with LocalExecutionEnvironment(isolated=True) as env:
        result = await env.execute(code)
    assert result.success, result.error
    assert result.result == 1


@posix_only
async def test_concurrent_execution_timeout_kills_its_own_process():
    marker = f"43.{uuid.uuid4().int % 10**6}"
    env = LocalExecutionEnvironment(isolated=True, default_command_timeout=1.0)

    async def quick() -> object:
        await asyncio.sleep(0.1)  # starts after the slow one
        return await env.execute("_result = 'done'")

    slow_code = f"import subprocess\nsubprocess.run(['sleep', '{marker}'])"
    slow, fast = await asyncio.gather(env.execute(slow_code), quick())
    assert not slow.success
    assert fast.success  # type: ignore[union-attr]
    await asyncio.sleep(0.2)
    assert not _alive(f"sleep {marker}")


def test_os_environ_untouched():
    assert "SANDBOXED" not in os.environ


@posix_only
async def test_aexit_ends_background_children_of_finished_commands():
    marker = f"44.{uuid.uuid4().int % 10**6}"
    async with LocalExecutionEnvironment() as env:
        result = await env.execute_command(f"sleep {marker} >/dev/null 2>&1 & echo started")
        assert result.success, result.error
        await asyncio.sleep(0.2)
        assert _alive(f"sleep {marker}")  # the command's leader is gone, its child not
    await asyncio.sleep(0.2)
    assert not _alive(f"sleep {marker}")


@posix_only
async def test_aexit_ends_background_children_of_finished_spawned_processes():
    marker = f"45.{uuid.uuid4().int % 10**6}"
    async with LocalExecutionEnvironment() as env:
        handle = await env.spawn(f"sleep {marker} >/dev/null 2>&1 &")
        assert await handle.wait() == 0
        await asyncio.sleep(0.2)
        assert _alive(f"sleep {marker}")
    await asyncio.sleep(0.2)
    assert not _alive(f"sleep {marker}")


@posix_only
async def test_aexit_ends_background_children_of_isolated_code():
    marker = f"46.{uuid.uuid4().int % 10**6}"
    code = (
        "import subprocess\n"
        f"subprocess.Popen(['sleep', '{marker}'], stdout=subprocess.DEVNULL,"
        " stderr=subprocess.DEVNULL)\n_result = 1"
    )
    async with LocalExecutionEnvironment(isolated=True) as env:
        result = await env.execute(code)
        assert result.success, result.error
        await asyncio.sleep(0.2)
        assert _alive(f"sleep {marker}")
    await asyncio.sleep(0.2)
    assert not _alive(f"sleep {marker}")


@posix_only
async def test_finished_groups_are_forgotten():
    async with LocalExecutionEnvironment() as env:
        for _ in range(3):
            assert (await env.execute_command("true")).success
        assert len(env._process_groups) <= 1


@posix_only
async def test_timeout_ends_background_children_when_the_leader_exited():
    """`cmd &` keeps the pipe open after the shell exits: the timeout ends the group."""
    marker = f"47.{uuid.uuid4().int % 10**6}"
    async with LocalExecutionEnvironment() as env:
        result = await env.execute_command(f"sleep {marker} &", timeout=0.5)
        assert result.error_type == "TimeoutError"
        await asyncio.sleep(0.2)
        assert not _alive(f"sleep {marker}")


@posix_only
async def test_timeout_gives_group_members_the_grace_period(tmp_path):
    """The shell exiting on TERM doesn't cut its children's cleanup short."""
    marker = tmp_path / "cleaned"
    script = (
        "import signal, sys, time\n"
        "def on_term(*_):\n"
        "    time.sleep(0.3)\n"
        f"    open({str(marker)!r}, 'w').close()\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, on_term)\n"
        "time.sleep(30)\n"
    )
    env = LocalExecutionEnvironment()
    cmd = f"{shlex.join([sys.executable, '-c', script])} & wait"
    result = await env.execute_command(cmd, timeout=0.5)
    assert result.error_type == "TimeoutError"
    assert marker.exists()


@posix_only
async def test_cancelling_the_cleanup_still_kills_the_group():
    """A second cancellation during the TERM grace period doesn't skip the KILL."""
    marker = f"48.{uuid.uuid4().int % 10**6}"
    async with LocalExecutionEnvironment() as env:
        task = asyncio.create_task(
            env.execute_command(f"trap '' TERM; sleep {marker}", timeout=None)
        )
        await asyncio.sleep(0.3)
        task.cancel()
        await asyncio.sleep(0.1)  # now in the grace period after TERM
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await asyncio.sleep(1.5)  # grace (1 s), then KILL
        assert not _alive(f"sleep {marker}")


@posix_only
async def test_stream_code_timeout_is_a_total_deadline():
    """Steady output doesn't extend the timeout."""
    code = "import time\nfor _ in range(20):\n    print('.', flush=True)\n    time.sleep(0.1)\n"
    env = LocalExecutionEnvironment(isolated=True, default_command_timeout=0.5)
    events = [event async for event in env.stream_code(code)]
    assert getattr(events[-1], "error_type", None) == "TimeoutError"


async def test_isolated_code_runs_in_the_environments_cwd(tmp_path):
    async with LocalExecutionEnvironment(isolated=True, cwd=str(tmp_path)) as env:
        result = await env.execute("import os\n_result = os.getcwd()")
    assert result.success, result.error
    assert tmp_path.samefile(result.result)
