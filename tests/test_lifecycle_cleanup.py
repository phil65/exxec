"""Setup/teardown failures still release what was acquired."""

import contextlib
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from exxec import (
    BeamExecutionEnvironment,
    DockerExecutionEnvironment,
    E2bExecutionEnvironment,
    LocalExecutionEnvironment,
    MicrosandboxExecutionEnvironment,
    ModalExecutionEnvironment,
    VercelExecutionEnvironment,
)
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


@pytest.mark.parametrize("provider", ["beam", "docker", "e2b", "microsandbox", "modal", "vercel"])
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
        case "microsandbox":
            env = MicrosandboxExecutionEnvironment()
            env.sandbox = SimpleNamespace(stop=end_async)
        case "modal":
            env = ModalExecutionEnvironment()
            env.sandbox = SimpleNamespace(terminate=SimpleNamespace(aio=end_async))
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


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc/self/fd")
def test_srt_settings_file_does_not_leak_an_fd():
    before = len(list(Path("/proc/self/fd").iterdir()))
    envs = [SRTExecutionEnvironment() for _ in range(5)]
    after = len(list(Path("/proc/self/fd").iterdir()))
    for env in envs:
        env._cleanup_settings_file()
    assert after == before
