"""DaytonaExecutionEnvironment against fakes of the daytona 2.x SDK (no credentials needed).

The fakes follow the 2.x signatures (`process.run` / `process.start`, `stream_logs`,
`create_access_token`, `ssh_gateway_host`) and return the SDK's own result types.
"""

from datetime import UTC, datetime, timedelta
import math
from typing import TYPE_CHECKING, Any

import pytest


pytest.importorskip("daytona")

from daytona.v2 import (
    LogFrame,
    PreviewLink,
    ProcessResult,
    SandboxAccessToken,
    StreamLogEofEvent,
    StreamLogFrameEvent,
    StreamLogStateEvent,
    WaitResult,
)

from exxec import DaytonaExecutionEnvironment
from exxec.events import OutputEvent, ProcessCompletedEvent, ProcessErrorEvent, ProcessStartedEvent
from exxec_config import DaytonaExecutionEnvironmentConfig


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


SUCCESS_RESULT = '__RESULT__ {"result": "Hello from Daytona!", "success": true}'
ERROR_RESULT = '__RESULT__ {"success": false, "error": "Daytona test error", "type": "ValueError"}'
PI_RESULT = f'__RESULT__ {{"result": {math.pi * 2}, "success": true}}'


def _result(
    stdout: str = "", stderr: str = "", exit_code: int | None = 0, reason: str = "exited"
) -> ProcessResult:
    return ProcessResult(
        process_id="proc-1",
        reason=reason,  # type: ignore[arg-type]
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        output=stdout + stderr,
    )


def _frame(data: str, channel: str = "stdout", cursor: str = "c") -> StreamLogFrameEvent:
    frame = LogFrame(cursor=cursor, channel=channel, data=data, timestamp_ms=0)
    return StreamLogFrameEvent(frame=frame, cursor=cursor)


class FakeHandle:
    """Follows `AsyncProcessHandle`: `stream_logs(cursor=)`, `wait()`, `kill(signal=)`."""

    def __init__(self, segments: list[list[Any]], end: WaitResult) -> None:
        # One list of events per stream_logs() call; a ConnectionError item cuts it short.
        self.id = "proc-42"
        self._segments = segments
        self._end = end
        self.cursors: list[str | None] = []
        self.kills: list[str] = []

    async def stream_logs(self, *, cursor: str | None = None, **_: Any) -> AsyncIterator[Any]:
        self.cursors.append(cursor)
        for item in self._segments[len(self.cursors) - 1]:
            if isinstance(item, BaseException):
                raise item
            yield item

    async def wait(self, *, timeout: float | None = None) -> WaitResult:
        return self._end

    async def kill(self, *, signal: str = "TERM", **_: Any) -> None:
        self.kills.append(signal)


class FakeProcess:
    def __init__(self) -> None:
        self.run_result = _result()
        self.handle: FakeHandle | None = None
        self.run_calls: list[tuple[str | None, dict[str, Any]]] = []
        self.start_calls: list[tuple[str | None, dict[str, Any]]] = []

    async def run(self, command: str | None = None, **kwargs: Any) -> ProcessResult:
        self.run_calls.append((command, kwargs))
        return self.run_result

    async def start(self, command: str | None = None, **kwargs: Any) -> FakeHandle:
        self.start_calls.append((command, kwargs))
        assert self.handle is not None
        return self.handle


class FakeFs:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    async def write_bytes(self, path: str, content: bytes, /, *, atomic: bool = False) -> None:
        self.files[path] = bytes(content)

    async def read_bytes(self, path: str, /, **_: Any) -> bytes:
        return self.files[path]

    async def remove(self, path: str, /, **_: Any) -> None:
        del self.files[path]


class FakePorts:
    async def preview_link(self, port: int, /) -> PreviewLink:
        return PreviewLink(url=f"https://{port}-sbx.proxy.daytona.works", token="t")


class FakeSandbox:
    def __init__(self, gateway: tuple[str, int] | None = ("ssh.eu.daytona.io", 2222)) -> None:
        self.id = "sbx_123"
        self.state = "started"
        self.process = FakeProcess()
        self.fs = FakeFs()
        self.ports = FakePorts()
        self._gateway = gateway
        self.ssh_gateway_host: str | None = None
        self.ssh_gateway_port: int | None = None
        self.tokens: list[SandboxAccessToken] = []
        self.token_ttl = timedelta(hours=1)

    async def refresh_data(self) -> None:
        if self._gateway is not None:
            self.ssh_gateway_host, self.ssh_gateway_port = self._gateway

    async def create_access_token(self, *, operations: list[str] | None = None, **_: Any) -> Any:
        assert operations == ["ssh"]
        token = SandboxAccessToken(
            access_token=f"tok{len(self.tokens)}",
            token_type="bearer",
            expires_at=datetime.now(UTC) + self.token_ttl,
            operations=("ssh",),
        )
        self.tokens.append(token)
        return token


@pytest.fixture
def sandbox() -> FakeSandbox:
    return FakeSandbox()


@pytest.fixture
def env(sandbox: FakeSandbox) -> DaytonaExecutionEnvironment:
    env = DaytonaExecutionEnvironment(env_vars={"A": "1"}, cwd="/work")
    env._sandbox = sandbox  # type: ignore[assignment]
    return env


async def test_execute_success(env: DaytonaExecutionEnvironment, sandbox: FakeSandbox) -> None:
    sandbox.process.run_result = _result(stdout=SUCCESS_RESULT)
    result = await env.execute("async def main():\n    return 'Hello from Daytona!'\n")
    assert result.success is True
    assert result.result == "Hello from Daytona!"
    assert result.exit_code == 0
    command, kwargs = sandbox.process.run_calls[0]
    assert command is None
    assert kwargs["argv"][0] == "python3"
    assert kwargs["cwd"] == "/work"
    assert kwargs["env"] == {"A": "1"}
    assert kwargs["execution_timeout"] == 300.0  # noqa: PLR2004
    assert sandbox.fs.files == {}  # the script is removed again


async def test_execute_result_variable(env: DaytonaExecutionEnvironment, sandbox: FakeSandbox):
    sandbox.process.run_result = _result(stdout=PI_RESULT)
    result = await env.execute("import math\n_result = math.pi * 2\n")
    assert result.success is True
    assert abs(result.result - math.pi * 2) < 0.001  # noqa: PLR2004


async def test_execute_error(env: DaytonaExecutionEnvironment, sandbox: FakeSandbox) -> None:
    sandbox.process.run_result = _result(stdout=ERROR_RESULT)
    result = await env.execute("raise ValueError('Daytona test error')")
    assert result.success is False
    assert result.error == "Daytona test error"
    assert result.error_type == "ValueError"


async def test_execute_process_failure(env: DaytonaExecutionEnvironment, sandbox: FakeSandbox):
    sandbox.process.run_result = _result(stderr="SyntaxError: boom", exit_code=1)
    result = await env.execute("print(")
    assert result.success is False
    assert result.error == "SyntaxError: boom"
    assert result.error_type == "CommandError"
    assert result.exit_code == 1


async def test_execute_timeout(env: DaytonaExecutionEnvironment, sandbox: FakeSandbox) -> None:
    sandbox.process.run_result = _result(exit_code=None, reason="timed_out")
    result = await env.execute("while True: pass")
    assert result.success is False
    assert result.error_type == "TimeoutError"
    assert result.exit_code is None


async def test_execute_command(env: DaytonaExecutionEnvironment, sandbox: FakeSandbox) -> None:
    sandbox.process.run_result = _result(stdout="out\n", stderr="warn\n")
    result = await env.execute_command("ls", timeout=5)
    assert result.success is True
    assert (result.result, result.stdout, result.stderr) == ("out\n", "out\n", "warn\n")
    command, kwargs = sandbox.process.run_calls[0]
    assert command == "ls"
    assert kwargs == {"cwd": "/work", "env": {"A": "1"}, "execution_timeout": 5}


async def test_execute_command_failure(env: DaytonaExecutionEnvironment, sandbox: FakeSandbox):
    sandbox.process.run_result = _result(stderr="no such file\n", exit_code=2)
    result = await env.execute_command("cat x")
    assert result.success is False
    assert result.error == "no such file\n"
    assert result.exit_code == 2  # noqa: PLR2004
    assert sandbox.process.run_calls[0][1]["execution_timeout"] is None


async def test_stream_command_chunks_channels_and_resume(
    env: DaytonaExecutionEnvironment, sandbox: FakeSandbox
) -> None:
    end = WaitResult(reason="exited", exit_code=0)
    sandbox.process.handle = FakeHandle(
        [
            [_frame("one\ntw", cursor="c1"), ConnectionError("cut")],
            [
                _frame("o\n", cursor="c2"),
                _frame("oops\n", "stderr", "c3"),
                _frame("", cursor="c3b"),
                _frame("tail", "pty"),
                StreamLogStateEvent(result=end, cursor="c4"),
                StreamLogEofEvent(cursor="c5"),
            ],
        ],
        end,
    )
    events = [event async for event in env.stream_command("make", timeout=7)]
    assert isinstance(events[0], ProcessStartedEvent)
    assert events[0].process_id == "proc-42"
    outputs = [(e.stream, e.data) for e in events if isinstance(e, OutputEvent)]
    # Frames as they are (line breaks kept, a line split across frames stays split),
    # empty frames skipped
    assert outputs == [
        ("stdout", "one\ntw"),
        ("stdout", "o\n"),
        ("stderr", "oops\n"),
        ("stdout", "tail"),
    ]
    assert isinstance(events[-1], ProcessCompletedEvent)
    handle = sandbox.process.handle
    assert handle.cursors == [None, "c1"]
    assert handle.kills == []
    command, kwargs = sandbox.process.start_calls[0]
    assert command == "make"
    assert kwargs["execution_timeout"] == 7  # noqa: PLR2004


@pytest.mark.parametrize(
    ("end", "error_type", "exit_code"),
    [
        (WaitResult(reason="exited", exit_code=3), "CommandError", 3),
        (WaitResult(reason="timed_out"), "TimeoutError", 124),
    ],
)
async def test_stream_command_failure(
    env: DaytonaExecutionEnvironment,
    sandbox: FakeSandbox,
    end: WaitResult,
    error_type: str,
    exit_code: int,
) -> None:
    sandbox.process.handle = FakeHandle([[StreamLogEofEvent(cursor="c")]], end)
    events = [event async for event in env.stream_command("false")]
    assert isinstance(events[-1], ProcessErrorEvent)
    assert events[-1].error_type == error_type
    assert events[-1].exit_code == exit_code


async def test_stream_command_closed_early_kills_process(
    env: DaytonaExecutionEnvironment, sandbox: FakeSandbox
) -> None:
    handle = FakeHandle([[_frame("a\n"), _frame("b\n")]], WaitResult(reason="exited", exit_code=0))
    sandbox.process.handle = handle
    stream = env.stream_command("yes")
    async for event in stream:
        if isinstance(event, OutputEvent):
            break
    await stream.aclose()  # ty: ignore[unresolved-attribute]
    assert handle.kills == ["KILL"]


async def test_spawn_uses_reported_ssh_gateway(
    env: DaytonaExecutionEnvironment, sandbox: FakeSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncssh

    from exxec.ssh_provider.process_handle import SshProcessHandle

    connects: list[tuple[str, dict[str, Any]]] = []
    started: list[str] = []

    class FakeConnection:
        def __init__(self) -> None:
            self.closed = False

        def is_closed(self) -> bool:
            return self.closed

        def close(self) -> None:
            self.closed = True

        async def wait_closed(self) -> None:
            pass

    async def fake_connect(host: str, **kwargs: Any) -> FakeConnection:
        connects.append((host, kwargs))
        return FakeConnection()

    async def fake_start(_connection: Any, command_line: str, *, size: Any) -> str:
        started.append(command_line)
        return "handle"

    monkeypatch.setattr(asyncssh, "connect", fake_connect)
    monkeypatch.setattr(SshProcessHandle, "start", fake_start)

    assert await env.spawn("echo", ["hi"]) == "handle"
    assert await env.spawn("true") == "handle"  # reuses the connection and token
    assert connects == [
        (
            "ssh.eu.daytona.io",
            {"port": 2222, "username": "sbx_123#tok0", "known_hosts": None},
        )
    ]
    assert "cd /work" in started[0]
    assert "A=1" in started[0]
    # A dropped connection with an expiring token reconnects with a fresh token.
    env._ssh.closed = True  # type: ignore[union-attr]
    sandbox.tokens[0] = sandbox.tokens[0].__class__(
        access_token="tok0",
        token_type="bearer",
        expires_at=datetime.now(UTC) + timedelta(seconds=5),
        operations=("ssh",),
    )
    env._ssh_token = sandbox.tokens[0]
    await env.spawn("true")
    assert connects[-1][1]["username"] == "sbx_123#tok1"
    await env._close_ssh()
    assert env._ssh is None
    assert env._ssh_token is None


async def test_spawn_without_gateway_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    env = DaytonaExecutionEnvironment()
    env._sandbox = FakeSandbox(gateway=None)  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="no SSH gateway"):
        await env.spawn("true")


async def test_files_domain_and_fs(env: DaytonaExecutionEnvironment) -> None:
    await env.set_file_content("/tmp/a.txt", "hello")
    assert await env.get_file_content("/tmp/a.txt") == b"hello"
    assert await env.get_domain(8080) == "https://8080-sbx.proxy.daytona.works"
    fs = env.get_fs()
    assert fs._sandbox is env.sandbox  # the environment's sandbox, not a new one
    assert fs.asynchronous


def test_config_maps_to_provider() -> None:
    config = DaytonaExecutionEnvironmentConfig(
        api_key="dtn_x",  # type: ignore[arg-type]
        region="eu",
        registry_image="python:3.13-slim",
        sandbox_timeout=120,
        keep_alive=True,
        dependencies=["rich"],
    )
    env = config.get_provider()
    assert (env.api_key, env.region, env.image, env.registry_image) == (
        "dtn_x",
        "eu",
        None,
        "python:3.13-slim",
    )
    assert (env.timeout, env.keep_alive, env.dependencies) == (120, True, ["rich"])
    for removed in ("api_url", "target"):
        with pytest.raises(ValueError, match="Extra inputs"):
            DaytonaExecutionEnvironmentConfig(**{removed: "x"})
