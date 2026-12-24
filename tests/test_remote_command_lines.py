"""Command lines built by remote providers, run by a local shell instead of the sandbox."""

import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from exxec.command_line import with_timeout
from exxec.events import OutputEvent, ProcessCompletedEvent


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


posix_only = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("timeout") is None,
    reason="POSIX shell with coreutils timeout (as in the remote sandboxes)",
)


def _run_argv(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(argv, capture_output=True, timeout=10, check=False, **kwargs)


@posix_only
@pytest.mark.parametrize(
    ("timeout", "command", "stdout"),
    [(5, "cd / && pwd", b"/\n"), (None, "cd / && pwd", b"/\n"), (5, "echo 'a  b'", b"a  b\n")],
)
def test_with_timeout(timeout: float | None, command: str, stdout: bytes):
    out = _run_argv(["sh", "-c", with_timeout(command, timeout)])
    assert out.stdout == stdout


@posix_only
def test_with_timeout_limits_the_whole_line():
    out = _run_argv(["sh", "-c", with_timeout("true && sleep 5", 0.2)])
    assert out.returncode == 124  # noqa: PLR2004


class FakeVercelSandbox:
    async def run_command(self, cmd: str, args: list[str] | None, **_: Any) -> Any:
        out = _run_argv([cmd, *(args or [])])
        return SimpleNamespace(stdout=out.stdout, stderr=out.stderr, returncode=out.returncode)


@posix_only
@pytest.mark.parametrize("timeout", [5, None])
async def test_vercel_execute_command_is_a_shell_command(timeout: float | None):
    from exxec.vercel_provider import VercelExecutionEnvironment

    env = VercelExecutionEnvironment(default_command_timeout=timeout)
    env.sandbox = FakeVercelSandbox()  # type: ignore[assignment]
    result = await env.execute_command("cd / && pwd")
    assert result.success, result.error
    assert result.stdout == "/\n"


class FakeMicrosandbox:
    async def shell(self, command: str) -> Any:
        out = _run_argv(["sh", "-c", command])
        return SimpleNamespace(
            stdout_text=out.stdout.decode(),
            stderr_text=out.stderr.decode(),
            exit_code=out.returncode,
            success=out.returncode == 0,
        )


@posix_only
async def test_microsandbox_execute_command_env_and_builtins():
    from exxec.microsandbox_provider import MicrosandboxExecutionEnvironment

    env = MicrosandboxExecutionEnvironment(
        default_command_timeout=5, env_vars={"VAL": "it's $(echo x)"}
    )
    env.sandbox = FakeMicrosandbox()  # type: ignore[assignment]
    result = await env.execute_command('cd / && printf "%s %s" "$PWD" "$VAL"')
    assert result.success, result.error
    assert result.stdout == "/ it's $(echo x)"


class FakeModalStream:
    def __init__(self, data: bytes) -> None:
        self.text = data.decode()
        self.read = SimpleNamespace(aio=self._read)

    async def _read(self) -> str:
        return self.text

    async def __aiter__(self) -> AsyncIterator[str]:
        yield self.text


class FakeModalSandbox:
    """Runs the argv as it is, like the SDK's `exec()`: no shell unless it names one."""

    def __init__(self) -> None:
        self.exec = SimpleNamespace(aio=self._exec)

    async def _exec(self, *argv: str, workdir: str, env: dict[str, str], **_: Any) -> Any:
        out = _run_argv(list(argv), cwd=workdir, env=env)

        async def wait() -> int:
            return out.returncode

        return SimpleNamespace(
            stdout=FakeModalStream(out.stdout),
            stderr=FakeModalStream(out.stderr),
            wait=SimpleNamespace(aio=wait),
            returncode=out.returncode,
        )


class FakeBeamProcesses:
    """Runs the argv as it is, like the SDK's `exec()`: no shell unless it names one."""

    def exec(self, *argv: str, cwd: str = "/workspace", env: dict[str, str]) -> Any:
        out = _run_argv(list(argv), cwd=cwd, env=env)
        logs = out.stdout.decode().splitlines(keepends=True)
        return SimpleNamespace(logs=logs, wait=lambda: out.returncode)


@pytest.fixture(params=["modal", "beam"])
def argv_env(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    """An environment whose SDK takes an argv instead of a command line."""
    from exxec.beam_provider import BeamExecutionEnvironment
    from exxec.modal_provider import ModalExecutionEnvironment

    env: Any
    if request.param == "modal":
        env = ModalExecutionEnvironment(cwd=str(tmp_path), env_vars={"VAL": "a value"})
        env.sandbox = FakeModalSandbox()
    else:
        env = BeamExecutionEnvironment(cwd=str(tmp_path), env_vars={"VAL": "a value"})
        env.instance = SimpleNamespace(ok=True, process=FakeBeamProcesses())
    return env


@posix_only
async def test_execute_command_is_a_shell_command(argv_env: Any, tmp_path: Path):
    result = await argv_env.execute_command('echo "$VAL" | tr a b > out.txt && echo done')
    assert result.success, result.error
    assert result.stdout.strip() == "done"
    assert (tmp_path / "out.txt").read_text() == "b vblue\n"


@posix_only
async def test_execute_command_with_an_unbalanced_quote_fails(argv_env: Any):
    result = await argv_env.execute_command('echo "it')
    assert result.success is False
    assert result.exit_code != 0


@posix_only
async def test_modal_stream_command_is_a_shell_command(tmp_path: Path):
    from exxec.modal_provider import ModalExecutionEnvironment

    env = ModalExecutionEnvironment(cwd=str(tmp_path), env_vars={"VAL": "a value"})
    env.sandbox = FakeModalSandbox()  # type: ignore[assignment]
    events = [event async for event in env.stream_command('cd / && echo "$PWD $VAL"')]
    assert "".join(e.data for e in events if isinstance(e, OutputEvent)) == "/ a value\n"
    assert isinstance(events[-1], ProcessCompletedEvent)
