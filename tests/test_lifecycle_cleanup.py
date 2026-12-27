"""Setup/teardown failures still release what was acquired."""

import asyncio
import contextlib
import gc
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
import weakref

import pytest

from exxec import (
    BeamExecutionEnvironment,
    DockerExecutionEnvironment,
    E2bExecutionEnvironment,
    HopxExecutionEnvironment,
    LocalExecutionEnvironment,
    MicrosandboxExecutionEnvironment,
    ModalExecutionEnvironment,
    SpritesExecutionEnvironment,
    SshExecutionEnvironment,
    VercelExecutionEnvironment,
)
from exxec.pty_manager import PtyInfo
from exxec.sprites_provider.pty_manager import SpritesPtySession
from exxec.srt_provider import SRTExecutionEnvironment


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def _lifespan(events: list[str]) -> Any:
    @contextlib.asynccontextmanager
    async def lifespan() -> AsyncIterator[Any]:
        events.append("enter")
        try:
            yield None
        finally:
            events.append("exit")

    return lifespan()


class FailingDetection(LocalExecutionEnvironment):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._os_type = None

    async def _detect_os_type(self) -> Any:
        raise RuntimeError("detection failed")


async def test_failed_os_detection_exits_the_lifespan():
    events: list[str] = []
    with pytest.raises(RuntimeError, match="detection failed"):
        async with FailingDetection(lifespan_handler=_lifespan(events)):
            pass
    assert events == ["enter", "exit"]


async def test_failed_cleanup_still_exits_the_lifespan():
    class Broken:
        async def cleanup(self) -> None:
            raise RuntimeError("cleanup failed")

    events: list[str] = []
    env = LocalExecutionEnvironment(lifespan_handler=_lifespan(events))
    with pytest.raises(RuntimeError, match="cleanup failed"):
        async with env:
            env._spawn_pty_manager = Broken()  # type: ignore[assignment]
    assert events == ["enter", "exit"]


@pytest.mark.parametrize(
    "provider",
    ["beam", "docker", "e2b", "hopx", "microsandbox", "modal", "sprites", "ssh", "vercel"],
)
async def test_processes_end_before_their_sandbox(provider: str):
    """Ending a process takes calls to the sandbox; if they fail, it still has to go.

    The tool server is last: the sandbox may use it.
    """
    events: list[str] = []

    class Processes:
        async def cleanup(self) -> None:
            events.append("processes")
            raise RuntimeError("cleanup failed")

    def end(*args: Any) -> None:
        events.append("sandbox")

    async def end_async(*args: Any) -> None:
        end()

    env: Any
    match provider:
        case "beam":
            env = BeamExecutionEnvironment()
            env.instance = SimpleNamespace(terminate=end)
        case "docker":
            env = DockerExecutionEnvironment()
            env.container = SimpleNamespace(exec=lambda _command: None, stop=end)
        case "e2b":
            env = E2bExecutionEnvironment()
            env.sandbox = SimpleNamespace(kill=end_async)
        case "hopx":
            env = HopxExecutionEnvironment()
            env.sandbox = SimpleNamespace(kill=end_async)
        case "microsandbox":
            env = MicrosandboxExecutionEnvironment()
            env.sandbox = SimpleNamespace(stop=end_async)
        case "modal":
            env = ModalExecutionEnvironment()
            env.sandbox = SimpleNamespace(terminate=SimpleNamespace(aio=end_async))
        case "sprites":
            env = SpritesExecutionEnvironment()
            env._auto_created = True
            env.sprite = SimpleNamespace(delete=end)
            env.sprites_client = SimpleNamespace(close=lambda: None)
        case "ssh":
            env = SshExecutionEnvironment("localhost", "user", cwd="/work")
            env.connection = SimpleNamespace()
            env._connection_cm = SimpleNamespace(__aexit__=end_async)
        case "vercel":
            env = VercelExecutionEnvironment()
            env._create_operation = SimpleNamespace(__aexit__=end_async)
    env.lifespan_handler = _lifespan(events)
    await env.lifespan_handler.__aenter__()
    env._lifespan_entered = True
    env._spawn_pty_manager = Processes()
    with pytest.raises(RuntimeError, match="cleanup failed"):
        await env.__aexit__(None, None, None)
    assert events == ["enter", "processes", "sandbox", "exit"]


async def test_ssh_environment_closes_although_a_process_cannot_be_ended(monkeypatch):
    """Some servers don't pass signals on: the process then ends when it wants to."""
    from exxec.process_manager import SpawnProcessManager
    from exxec.ssh_provider import provider

    class Unkillable(SpawnProcessManager):
        async def list_processes(self) -> list[str]:
            return ["proc"]

        async def kill_process(self, process_id: str) -> None:
            await asyncio.Event().wait()

        async def cleanup(self) -> None:
            await self.kill_process("proc")

    closed: list[bool] = []

    async def close(*args: Any) -> None:
        closed.append(True)

    monkeypatch.setattr(provider, "PROCESS_CLEANUP_TIMEOUT", 0.01)
    env = SshExecutionEnvironment("localhost", "user", cwd="/work")
    env.connection = SimpleNamespace()  # type: ignore[assignment]
    env._connection_cm = SimpleNamespace(__aexit__=close)  # type: ignore[assignment]
    env._process_manager = Unkillable(env)
    async with asyncio.timeout(5):
        await env.__aexit__(None, None, None)
    assert closed == [True]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc/self/fd")
def test_srt_settings_file_does_not_leak_an_fd():
    before = len(list(Path("/proc/self/fd").iterdir()))
    envs = [SRTExecutionEnvironment() for _ in range(5)]
    after = len(list(Path("/proc/self/fd").iterdir()))
    for env in envs:
        env._cleanup_settings_file()
    assert after == before


async def test_srt_exiting_cleans_settings_file_and_releases_instance():
    async with SRTExecutionEnvironment() as env:
        settings_path = env._settings_file
        ref = weakref.ref(env)
        assert settings_path.exists()
    assert not settings_path.exists()
    del env
    gc.collect()
    assert ref() is None


def test_srt_unentered_instance_releases_settings_file_on_gc():
    env = SRTExecutionEnvironment()
    settings_path = env._settings_file
    ref = weakref.ref(env)
    assert settings_path.exists()
    del env
    gc.collect()
    assert ref() is None
    assert not settings_path.exists()


async def test_hopx_aexit_cleans_pty_sessions_before_sandbox():
    events: list[str] = []

    async def iter_output(_ws: Any) -> AsyncIterator[dict[str, Any]]:
        await asyncio.Event().wait()
        yield {}

    class FakeWs:
        async def close(self) -> None:
            events.append("pty_close")

    async def connect() -> FakeWs:
        return FakeWs()

    async def kill_sandbox() -> None:
        events.append("sandbox_close")

    hopx = HopxExecutionEnvironment(lifespan_handler=_lifespan(events))
    await hopx.lifespan_handler.__aenter__()  # type: ignore[union-attr]
    hopx._lifespan_entered = True
    hopx.sandbox = SimpleNamespace(  # type: ignore[assignment]
        sandbox_id="sb",
        kill=kill_sandbox,
        terminal=SimpleNamespace(connect=connect, iter_output=iter_output),
    )
    pty = hopx.get_pty_manager()
    info = await pty.create()
    session = pty._hopx_sessions[info.id]
    assert session._reader_task is not None
    await hopx.__aexit__(None, None, None)
    assert session._reader_task.done()
    assert await pty.list_sessions() == []
    assert events == ["enter", "pty_close", "sandbox_close", "exit"]


async def test_sprites_aexit_cleans_pty_sessions_before_sandbox():
    events: list[str] = []

    class FakeWsCmd:
        async def wait(self) -> None:
            await asyncio.Event().wait()

        async def close(self) -> None:
            events.append("pty_close")

    sprites = SpritesExecutionEnvironment(lifespan_handler=_lifespan(events))
    await sprites.lifespan_handler.__aenter__()  # type: ignore[union-attr]
    sprites._lifespan_entered = True
    sprites._auto_created = True
    sprites.sprite = SimpleNamespace(  # type: ignore[assignment]
        name="s", delete=lambda: events.append("sprite_delete")
    )
    sprites.sprites_client = SimpleNamespace(  # type: ignore[assignment]
        close=lambda: events.append("client_close")
    )
    pty = sprites.get_pty_manager()
    session = SpritesPtySession(
        info=PtyInfo(id="p1", pid=0, command="sh"),
        sprite=sprites.sprite,
        ws_cmd=FakeWsCmd(),
    )
    session._reader_task = asyncio.create_task(pty._read_loop(session))
    pty._sessions["p1"] = session.info
    pty._sprites_sessions["p1"] = session
    await sprites.__aexit__(None, None, None)
    assert session._reader_task.done()
    assert await pty.list_sessions() == []
    assert events == ["enter", "pty_close", "sprite_delete", "client_close", "exit"]
