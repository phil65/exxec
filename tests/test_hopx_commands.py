"""HopX command paths against a fake sandbox (no credentials needed)."""

from types import SimpleNamespace
from typing import Any

import pytest

from exxec.hopx_provider import HopxExecutionEnvironment


class FakeSandbox:
    """Like hopx_ai, whose `commands.run` has a limit of 120 s unless it gets another one."""

    def __init__(self, exit_code: int = 0) -> None:
        self.exit_code = exit_code
        self.limits: list[int] = []
        self.commands = SimpleNamespace(run=self.run)
        self.files = SimpleNamespace(write=self.write)

    async def write(self, _path: str, _content: str) -> None:
        pass

    async def run(self, _command: str, *, timeout_seconds: int = 120, **_kwargs: Any) -> Any:
        self.limits.append(timeout_seconds)
        return SimpleNamespace(stdout="", stderr="", exit_code=self.exit_code)


@pytest.mark.parametrize(("limit", "expected"), [(None, 120), (1000, 1000), (0.5, 1), (7.2, 8)])
async def test_time_limit_of_code_and_commands(limit: float | None, expected: int):
    env = HopxExecutionEnvironment(default_command_timeout=limit)
    env.sandbox = sandbox = FakeSandbox()
    await env.execute("pass")
    await env.execute_command("true")
    assert [event async for event in env.stream_code("pass")]
    assert [event async for event in env.stream_command("true")]
    assert sandbox.limits == [expected] * 4
    await env.execute_command("true", timeout=7)
    assert sandbox.limits[-1] == 7  # noqa: PLR2004


@pytest.mark.parametrize("exit_code", [0, 3])
async def test_command_reports_its_exit_code(exit_code: int):
    env = HopxExecutionEnvironment()
    env.sandbox = FakeSandbox(exit_code)
    result = await env.execute_command("true")
    assert (result.exit_code, result.success) == (exit_code, exit_code == 0)
