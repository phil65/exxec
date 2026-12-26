"""Time limits of commands that coreutils `timeout` enforces (SSH, Vercel, Microsandbox)."""

import shutil
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from exxec.command_line import hit_timeout
from tests.test_remote_command_lines import (
    FakeMicrosandbox,
    FakeVercelSandbox,
    _run_argv,
    posix_only,
)
from tests.test_spawn_ssh import ssh_server  # noqa: F401
from tests.test_ssh_commands import env  # noqa: F401


if TYPE_CHECKING:
    from exxec.ssh_provider import SshExecutionEnvironment


@pytest.mark.parametrize(
    ("exit_code", "timeout", "duration", "expected"),
    [
        (124, 1, 1.1, True),
        (124, 60, 1.1, False),  # what the command ended with
        (137, 1, 3.1, True),  # killed after it ignored TERM
        (-9, 1, 3.1, True),  # the same, reported as a signal
        (137, 60, 3.1, False),  # killed by something else
        (124, None, 1.1, False),
        (137, None, 1.1, False),
        (1, 1, 3.1, False),
        (0, 1, 3.1, False),
        (None, 1, 3.1, False),
    ],
)
def test_hit_timeout(exit_code: int | None, timeout: float | None, duration: float, expected: bool):
    assert hit_timeout(exit_code, timeout, duration) is expected


IGNORES_TERM = "trap '' TERM; echo started; for i in 1 2 3 4 5 6 7 8; do sleep 1; done; echo done"


class StreamingVercelSandbox(FakeVercelSandbox):
    async def create_command(self, cmd: str, args: list[str] | None, **_: Any) -> Any:
        out = _run_argv([cmd, *(args or [])])

        async def wait() -> int:
            return out.returncode

        return SimpleNamespace(stdout=None, wait=wait)


def _environments() -> list[Any]:
    from exxec.microsandbox_provider import MicrosandboxExecutionEnvironment
    from exxec.vercel_provider import VercelExecutionEnvironment

    vercel = VercelExecutionEnvironment(default_command_timeout=None)
    vercel.sandbox = StreamingVercelSandbox()  # type: ignore[assignment]
    microsandbox = MicrosandboxExecutionEnvironment(default_command_timeout=None)
    microsandbox.sandbox = FakeMicrosandbox()  # type: ignore[assignment]
    return [vercel, microsandbox]


@posix_only
async def test_time_limit_ends_a_command_that_ignores_term():
    vercel, microsandbox = _environments()
    for environment in (vercel, microsandbox):
        result = await environment.execute_command(IGNORES_TERM, timeout=0.2)
        assert result.error_type == "TimeoutError"
        assert result.error == "Command timed out after 0.2 seconds"
        assert result.exit_code == 124  # noqa: PLR2004
        assert result.stdout == "started\n"
    last = [event async for event in vercel.stream_command(IGNORES_TERM, timeout=0.2)][-1]
    assert (last.error_type, last.exit_code) == ("TimeoutError", 124)


@posix_only
async def test_exit_code_124_before_the_limit_is_the_commands_own():
    vercel, microsandbox = _environments()
    for environment in (vercel, microsandbox):
        for timeout in (None, 60):
            result = await environment.execute_command("exit 124", timeout=timeout)
            assert (result.error_type, result.exit_code) == ("CommandError", 124)
    last = [event async for event in vercel.stream_command("exit 124")][-1]
    assert (last.error_type, last.exit_code) == ("CommandError", 124)


@posix_only
@pytest.mark.skipif(shutil.which("uv") is None, reason="ssh env verifies uv on the remote")
async def test_time_limit_over_ssh(env: SshExecutionEnvironment):  # noqa: F811
    loop = "for i in 1 2 3 4 5 6 7 8; do sleep 1; done"
    result = await env.execute_command(
        f"trap '' TERM; echo started; {loop}; echo done",
        timeout=2,  # the shell has to start in this time, which takes a while in the CI
    )
    assert result.error_type == "TimeoutError"
    assert result.exit_code == 124  # noqa: PLR2004
    assert result.stdout is not None
    assert result.stdout.startswith("started\n")  # maybe with the shell's "Killed"
    assert "done" not in result.stdout
