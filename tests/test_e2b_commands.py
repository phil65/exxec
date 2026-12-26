"""E2B command paths against a fake sandbox (no credentials needed).

The fake mirrors e2b's `commands.run`: a non-zero exit raises `CommandExitException`
(which carries stdout, stderr and the exit code), and `timeout` defaults to 60 s.
"""

from typing import Any

import pytest


pytest.importorskip("e2b")

from e2b import CommandExitException, CommandResult

from exxec.e2b_provider import E2bExecutionEnvironment
from exxec.events import OutputEvent, ProcessErrorEvent


class FakeFiles:
    async def write(self, path: str, content: str) -> None:
        pass


class FakeCommands:
    def __init__(self, stdout: str, stderr: str, exit_code: int) -> None:
        self.stdout, self.stderr, self.exit_code = stdout, stderr, exit_code
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def run(self, command: str, **kwargs: Any) -> CommandResult[str]:
        self.calls.append((command, kwargs))
        for callback, data in (("on_stdout", self.stdout), ("on_stderr", self.stderr)):
            if data and kwargs.get(callback):
                kwargs[callback](data)
        result = {"stdout": self.stdout, "stderr": self.stderr, "exit_code": self.exit_code}
        if self.exit_code:
            raise CommandExitException(**result, error=None)
        return CommandResult(**result, error=None)


class FakeSandbox:
    sandbox_id = "fake"

    def __init__(self, stdout: str = "", stderr: str = "", exit_code: int = 0) -> None:
        self.commands = FakeCommands(stdout, stderr, exit_code)
        self.files = FakeFiles()


def make_env(sandbox: FakeSandbox, **kwargs: Any) -> E2bExecutionEnvironment:
    env = E2bExecutionEnvironment(**kwargs)
    env.sandbox = sandbox  # type: ignore[assignment]
    return env


async def test_failed_command_keeps_output_and_exit_code():
    env = make_env(FakeSandbox(stdout="partial\n", stderr="boom\n", exit_code=3))
    result = await env.execute_command("false")
    assert not result.success
    assert result.exit_code == 3  # noqa: PLR2004
    assert result.stdout == "partial\n"
    assert result.error == "boom\n"
    assert result.error_type == "CommandError"


async def test_successful_command_reports_exit_code():
    env = make_env(FakeSandbox(stdout="hi\n"))
    result = await env.execute_command("echo hi")
    assert result.success
    assert result.exit_code == 0


async def test_failed_code_keeps_output():
    env = make_env(FakeSandbox(stdout="", stderr="Traceback ...\n", exit_code=1))
    result = await env.execute("raise SystemExit(1)")
    assert not result.success
    assert result.exit_code == 1
    assert result.stderr == "Traceback ...\n"


async def test_stream_command_failure_yields_output_and_exit_code():
    env = make_env(FakeSandbox(stdout="out\n", stderr="err\n", exit_code=2))
    events = [e async for e in env.stream_command("false")]
    assert [e.data for e in events if isinstance(e, OutputEvent)] == ["out\n", "err\n"]
    assert isinstance(events[-1], ProcessErrorEvent)
    assert events[-1].exit_code == 2  # noqa: PLR2004


async def test_stream_code_failure_yields_output_and_exit_code():
    env = make_env(FakeSandbox(stdout="out\n", exit_code=1))
    events = [e async for e in env.stream_code("raise SystemExit(1)")]
    # A trailing line break is held back (it could start the wrapper's result line)
    assert "".join(e.data for e in events if isinstance(e, OutputEvent)) == "out\n"
    assert isinstance(events[-1], ProcessErrorEvent)
    assert events[-1].exit_code == 1


async def test_no_timeout_means_no_limit():
    sandbox = FakeSandbox()
    env = make_env(sandbox, default_command_timeout=None)
    await env.execute_command("sleep 100")
    _ = [e async for e in env.stream_command("sleep 100")]
    await env.execute("print(1)")
    # e2b's own default is 60 s; 0 disables the limit
    assert [kwargs["timeout"] for _, kwargs in sandbox.commands.calls] == [0, 0, 0]


async def test_installing_dependencies_has_no_limit(monkeypatch: pytest.MonkeyPatch):
    import e2b

    class NewSandbox(FakeSandbox):
        @classmethod
        async def create(cls, **_kwargs: Any) -> NewSandbox:
            return cls()

        async def kill(self) -> None:
            pass

    monkeypatch.setattr(e2b, "AsyncSandbox", NewSandbox)
    for language in ("python", "javascript"):
        async with E2bExecutionEnvironment(dependencies=["big"], language=language) as env:
            assert isinstance(env.sandbox, FakeSandbox)
            [(command, kwargs)] = env.sandbox.commands.calls
        assert "install" in command
        assert kwargs["timeout"] == 0


async def test_fractional_timeout_is_not_rounded_to_unlimited():
    sandbox = FakeSandbox()
    env = make_env(sandbox)
    await env.execute_command("sleep 1", timeout=0.5)
    assert sandbox.commands.calls[0][1]["timeout"] == 0.5  # noqa: PLR2004


async def test_executes_and_streams_in_the_configured_directory():
    sandbox = FakeSandbox()
    env = make_env(sandbox, cwd="/work/my project", env_vars={"PROJECT": "demo"})
    await env.execute("print(1)")
    await env.execute_command("pwd")
    _ = [event async for event in env.stream_code("print(1)")]
    _ = [event async for event in env.stream_command("pwd")]
    assert [options["cwd"] for _, options in sandbox.commands.calls] == [env.cwd] * 4
    assert all(options["envs"] == {"PROJECT": "demo"} for _, options in sandbox.commands.calls)
