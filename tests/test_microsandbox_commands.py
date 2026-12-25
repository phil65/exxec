"""Tests for the microsandbox provider with a stand-in for the VM's exec handle."""

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from exxec.microsandbox_provider import MicrosandboxExecutionEnvironment
from exxec.pty_manager import PtySize


if TYPE_CHECKING:
    from collections.abc import Awaitable

microsandbox = pytest.importorskip("microsandbox")


class FakeExec:
    """Exec handle that refuses requests once the guest reported the exit (SDK >= 0.8.7).

    The exit event is only delivered after the first refused request; without an exit
    code the process keeps running.
    """

    def __init__(self, exit_code: int | None) -> None:
        self.exit_code = exit_code
        self.requests: list[Any] = []
        self._refused = asyncio.Event()
        started = SimpleNamespace(event_type=microsandbox.ExecEventType.STARTED, pid=7)
        self._events: list[Any] = [started]

    def take_stdin(self) -> None:
        return None

    async def recv(self) -> Any:
        if self._events:
            return self._events.pop(0)
        await self._refused.wait()
        if self.exit_code is None:
            await asyncio.Event().wait()
        self._events.append(None)
        event_type = microsandbox.ExecEventType.EXITED
        return SimpleNamespace(event_type=event_type, code=self.exit_code)

    async def _refuse(self, request: Any) -> None:
        self.requests.append(request)
        self._refused.set()
        msg = "exec session already ended"
        raise microsandbox.MicrosandboxError(msg)

    async def signal(self, sig: int) -> None:
        await self._refuse(sig)

    async def kill(self) -> None:
        await self._refuse("kill")

    async def resize(self, rows: int, cols: int) -> None:
        await self._refuse((rows, cols))


class FakeSandbox:
    def __init__(self, exec_handle: FakeExec) -> None:
        self.exec_handle = exec_handle

    async def exec_stream(self, *_args: Any, **_kwargs: Any) -> FakeExec:
        return self.exec_handle


def _env(exec_handle: FakeExec) -> MicrosandboxExecutionEnvironment:
    env = MicrosandboxExecutionEnvironment()
    env.sandbox = FakeSandbox(exec_handle)  # type: ignore[assignment]
    return env


async def test_kill_of_a_process_that_just_ended():
    exec_handle = FakeExec(exit_code=3)
    async with await _env(exec_handle).spawn("true") as process:
        assert await process.kill() == 3  # noqa: PLR2004
    assert exec_handle.requests == [15]


async def test_short_command_on_a_terminal():
    exec_handle = FakeExec(exit_code=0)
    async with await _env(exec_handle).spawn("true", pty=PtySize(rows=30, cols=90)) as process:
        assert await process.wait() == 0
    assert exec_handle.requests == [(30, 90)]


async def test_refused_request_of_a_running_process_is_an_error(monkeypatch):
    monkeypatch.setattr("exxec.microsandbox_provider.process_handle.EXIT_EVENT_TIMEOUT", 0)
    process = await _env(FakeExec(exit_code=None)).spawn("sleep", ["60"])
    with pytest.raises(microsandbox.MicrosandboxError):
        await process.send_signal("TERM")
    await process._release()


async def test_sandbox_id_is_the_name_the_sandbox_was_created_with(monkeypatch):
    created: list[str] = []

    class Sandbox:
        @property
        def name(self) -> Awaitable[str]:  # a plain string since SDK 0.8
            raise NotImplementedError

        async def stop(self) -> None:
            pass

        @classmethod
        async def create(cls, name: str, **_kwargs: Any) -> Sandbox:
            created.append(name)
            return cls()

    monkeypatch.setattr(microsandbox, "Sandbox", Sandbox)
    env = MicrosandboxExecutionEnvironment(namespace="demo")
    assert env.sandbox_id is None
    async with env:
        assert env.sandbox_id == created[0]
        assert created[0].startswith("demo-")
    assert env.sandbox_id is None


async def test_timeout_is_passed_as_max_duration(monkeypatch):
    seen_kwargs: list[dict[str, Any]] = []

    class Sandbox:
        async def stop(self) -> None:
            pass

        @classmethod
        async def create(cls, _name: str, **kwargs: Any) -> Sandbox:
            seen_kwargs.append(kwargs)
            return cls()

    monkeypatch.setattr(microsandbox, "Sandbox", Sandbox)
    async with MicrosandboxExecutionEnvironment(timeout=420.0):
        pass
    assert seen_kwargs[0]["max_duration"] == 420.0  # noqa: PLR2004


async def test_local_sandboxes_work_with_an_sdk_without_contexts(monkeypatch):
    class Sandbox:
        async def stop(self) -> None:
            pass

        @classmethod
        async def create(cls, _name: str, **_kwargs: Any) -> Sandbox:
            return cls()

    monkeypatch.setattr(microsandbox, "Sandbox", Sandbox)
    monkeypatch.delattr(microsandbox, "RemoteContext")
    async with MicrosandboxExecutionEnvironment() as env:
        assert env.sandbox is not None


async def test_api_key_selects_remote_context(monkeypatch):
    recorded: list[tuple[Any, dict[str, Any]]] = []

    class FakeRemoteContext:
        def __init__(self, *, api_key: str | None = None) -> None:
            self.api_key = api_key

    class FakeSandbox:
        async def stop(self) -> None:
            pass

    class FakeCollection:
        def __init__(self, ctx: Any) -> None:
            self.ctx = ctx

        async def create(self, _name: str, **kwargs: Any) -> FakeSandbox:
            recorded.append((self.ctx, kwargs))
            return FakeSandbox()

    class Sandbox:
        @staticmethod
        def ctx(context: Any) -> FakeCollection:
            return FakeCollection(context)

        @classmethod
        async def create(cls, _name: str, **_kwargs: Any) -> FakeSandbox:
            msg = "expected Sandbox.ctx(RemoteContext(...)).create() when api_key is set"
            raise AssertionError(msg)

    monkeypatch.setattr(microsandbox, "Sandbox", Sandbox)
    monkeypatch.setattr(microsandbox, "RemoteContext", FakeRemoteContext)
    async with MicrosandboxExecutionEnvironment(api_key="msb_secret", timeout=600.0):
        pass
    assert len(recorded) == 1
    ctx, kwargs = recorded[0]
    assert isinstance(ctx, FakeRemoteContext)
    assert ctx.api_key == "msb_secret"
    assert kwargs["max_duration"] == 600.0  # noqa: PLR2004
