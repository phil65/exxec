"""Modal command paths against a fake sandbox (no credentials needed)."""

import asyncio
import contextlib
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest


if sys.platform == "win32":
    pytest.skip("modal changes the event loop policy on Windows", allow_module_level=True)
pytest.importorskip("modal")

from exxec.events import OutputEvent, ProcessCompletedEvent, ProcessErrorEvent
from exxec.modal_provider import ModalExecutionEnvironment


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable


class Method:
    """An SDK method: only its `.aio` variant may be used in async code."""

    def __init__(self, function: Callable[..., Any]) -> None:
        self.function = function

    async def aio(self, *args: Any, **kwargs: Any) -> Any:
        return self.function(*args, **kwargs)


class FakeStream:
    """Chunks to yield; an `Event` in the list is waited for, an exception is raised."""

    def __init__(self, *items: str | asyncio.Event | BaseException) -> None:
        self.items = items
        self.closed = False
        self.read = Method(lambda: "".join(i for i in items if isinstance(i, str)))

    async def __aiter__(self) -> AsyncIterator[str]:
        try:
            for item in self.items:
                if isinstance(item, asyncio.Event):
                    await item.wait()
                elif isinstance(item, BaseException):
                    raise item
                else:
                    yield item
        finally:
            self.closed = True


class FakeSandbox:
    object_id = "sb-1"

    def __init__(self, stdout: FakeStream | None = None, stderr: FakeStream | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.filesystem = SimpleNamespace(write_text=Method(lambda content, path: None))
        self.process = SimpleNamespace(
            stdout=stdout or FakeStream(),
            stderr=stderr or FakeStream(),
            wait=Method(lambda: 0),
            returncode=0,
        )
        self.exec = Method(self._exec)

    def _exec(self, *args: str, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.process


def make_env(sandbox: FakeSandbox, **kwargs: Any) -> ModalExecutionEnvironment:
    env = ModalExecutionEnvironment(**kwargs)
    env.sandbox = sandbox  # type: ignore[assignment]
    return env


async def test_executes_and_streams_in_the_configured_directory():
    sandbox = FakeSandbox()
    env = make_env(sandbox, cwd="/work/my project", env_vars={"PROJECT": "demo"})
    await env.execute("print(1)")
    await env.execute_command("pwd")
    _ = [event async for event in env.stream_code("print(1)")]
    _ = [event async for event in env.stream_command("pwd")]
    assert [options["workdir"] for options in sandbox.calls] == [env.cwd] * 4
    assert all(options["env"] == {"PROJECT": "demo"} for options in sandbox.calls)


@pytest.mark.parametrize("method", ["stream_code", "stream_command"])
async def test_stderr_arrives_while_stdout_is_still_open(method: str):
    finish = asyncio.Event()
    env = make_env(FakeSandbox(FakeStream(finish, "done\n"), FakeStream("warning\n")))
    received = []
    async with asyncio.timeout(5):
        async for event in getattr(env, method)("job"):
            if isinstance(event, OutputEvent):
                received.append((event.stream, event.data.strip()))
                finish.set()  # stdout goes on only after the warning was seen
    assert received[0] == ("stderr", "warning")
    assert ("stdout", "done") in received
    assert isinstance(event, ProcessCompletedEvent)


async def test_failing_stream_ends_in_an_error_event():
    env = make_env(FakeSandbox(FakeStream("a\n", OSError("connection lost")), FakeStream()))
    events = [event async for event in env.stream_command("job")]
    assert [e.data for e in events if isinstance(e, OutputEvent)] == ["a\n"]
    assert isinstance(events[-1], ProcessErrorEvent)
    assert "connection lost" in events[-1].error


async def test_stream_cancelled_by_the_sdk_does_not_hang():
    env = make_env(FakeSandbox(FakeStream("a\n", asyncio.CancelledError()), FakeStream()))
    async with asyncio.timeout(5):
        events = [event async for event in env.stream_command("job")]
    assert [e.data for e in events if isinstance(e, OutputEvent)] == ["a\n"]


async def test_closing_the_stream_stops_reading():
    never = asyncio.Event()
    stdout, stderr = FakeStream("a\n", never), FakeStream(never)
    env = make_env(FakeSandbox(stdout, stderr))
    tasks = asyncio.all_tasks()
    async with contextlib.aclosing(env.stream_command("job")) as events:  # type: ignore[type-var]
        async for event in events:
            if isinstance(event, OutputEvent):
                break
    assert asyncio.all_tasks() == tasks
