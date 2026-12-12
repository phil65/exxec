"""Vercel command paths against a fake sandbox (no credentials needed)."""

from dataclasses import dataclass
from typing import Any

import pytest


pytest.importorskip("vercel")

from exxec.events import OutputEvent, ProcessCompletedEvent
from exxec.vercel_provider import VercelExecutionEnvironment


@dataclass
class FakeResult:
    stdout: bytes
    stderr: bytes
    returncode: int


class FakeReader:
    def __init__(self, data: bytes) -> None:
        self._lines = data.splitlines(keepends=True)

    async def receive(self, max_bytes: int = 65536) -> bytes:
        import anyio

        if not self._lines:
            raise anyio.EndOfStream
        return self._lines.pop(0)


class FakeCommand:
    def __init__(self, data: bytes, exit_code: int) -> None:
        self.stdout = FakeReader(data)
        self._exit_code = exit_code

    async def wait(self) -> int:
        return self._exit_code


class FakeSandbox:
    name = "fake"

    def __init__(self, output: bytes, returncode: int = 0) -> None:
        self.output = output
        self.returncode = returncode

    async def run_command(self, cmd: str, args: Any, **kwargs: Any) -> FakeResult:
        return FakeResult(self.output, b"", self.returncode)

    async def create_command(self, cmd: str, args: Any, **kwargs: Any) -> FakeCommand:
        return FakeCommand(self.output, self.returncode)


def make_env(sandbox: FakeSandbox) -> VercelExecutionEnvironment:
    env = VercelExecutionEnvironment(default_command_timeout=None)
    env.sandbox = sandbox  # type: ignore[assignment]
    return env


async def test_execute_command_non_utf8_output():
    env = make_env(FakeSandbox(b"ok\xff\nmore\n"))
    result = await env.execute_command("cat file")
    assert result.success, result.error
    assert result.stdout == "ok�\nmore\n"
    assert result.exit_code == 0


async def test_execute_command_failure_exit_code():
    env = make_env(FakeSandbox(b"", returncode=3))
    result = await env.execute_command("false")
    assert not result.success
    assert result.exit_code == 3  # noqa: PLR2004


async def test_stream_command_non_utf8_output():
    env = make_env(FakeSandbox(b"ok\xff\nmore\n"))
    events = [e async for e in env.stream_command("cat file")]
    assert [e.data for e in events if isinstance(e, OutputEvent)] == ["ok�\n", "more\n"]
    assert isinstance(events[-1], ProcessCompletedEvent)
