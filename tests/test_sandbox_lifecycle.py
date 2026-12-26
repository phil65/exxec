"""Unit tests for leak-proof `__aenter__`, dependency install handling, and `sandbox_id`."""

import asyncio
import contextlib
import logging
import shlex
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from exxec import (
    BeamExecutionEnvironment,
    DaytonaExecutionEnvironment,
    E2bExecutionEnvironment,
    HopxExecutionEnvironment,
    LocalExecutionEnvironment,
    MicrosandboxExecutionEnvironment,
    MockExecutionEnvironment,
    ModalExecutionEnvironment,
    PyodideExecutionEnvironment,
    SpritesExecutionEnvironment,
    SRTExecutionEnvironment,
    SshExecutionEnvironment,
    VercelExecutionEnvironment,
)
from exxec.base import create_in_thread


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


# ---------------------------------------------------------------------------
# E2B lifecycle, quoting, logging, and sandbox_id
# ---------------------------------------------------------------------------


def _patch_e2b(
    monkeypatch: pytest.MonkeyPatch,
    *,
    sandbox_id: str = "e2b-sbx-123",
    run_side_effect: Any = None,
    kill_error: Exception | None = None,
) -> SimpleNamespace:
    e2b = pytest.importorskip("e2b")
    recorded: list[str] = []
    killed = False

    class FakeCommands:
        async def run(self, cmd: str, **_kwargs: Any) -> Any:
            recorded.append(cmd)
            if callable(run_side_effect):
                return await run_side_effect(cmd)
            if isinstance(run_side_effect, BaseException):
                raise run_side_effect
            return SimpleNamespace(exit_code=0, stdout="", stderr="")

    class FakeSandbox:
        def __init__(self) -> None:
            self.sandbox_id = sandbox_id
            self.commands = FakeCommands()

        async def kill(self) -> None:
            nonlocal killed
            killed = True
            if kill_error is not None:
                raise kill_error

        @classmethod
        async def create(cls, **_kwargs: Any) -> FakeSandbox:
            return cls()

    monkeypatch.setattr(e2b, "AsyncSandbox", FakeSandbox)
    return SimpleNamespace(recorded=recorded, was_killed=lambda: killed)


async def test_e2b_aenter_failure_kills_sandbox_and_propagates(monkeypatch):
    events: list[str] = []
    state = _patch_e2b(monkeypatch, run_side_effect=RuntimeError("pip boom"))
    env = E2bExecutionEnvironment(dependencies=["requests"], lifespan_handler=_lifespan(events))
    assert env.sandbox_id is None
    with pytest.raises(RuntimeError, match="pip boom"):
        await env.__aenter__()
    assert state.was_killed()
    assert env.sandbox_id is None
    assert events == ["enter", "exit"]


async def test_e2b_aenter_cancellation_kills_sandbox_and_propagates(monkeypatch):
    started = asyncio.Event()
    events: list[str] = []

    async def slow_run(_cmd: str) -> Any:
        started.set()
        await asyncio.sleep(60)
        return SimpleNamespace(exit_code=0, stdout="", stderr="")

    state = _patch_e2b(monkeypatch, run_side_effect=slow_run)
    env = E2bExecutionEnvironment(dependencies=["requests"], lifespan_handler=_lifespan(events))
    task = asyncio.create_task(env.__aenter__())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert state.was_killed()
    assert env.sandbox_id is None
    assert events == ["enter", "exit"]


async def test_e2b_aenter_cleanup_error_logged_and_original_propagates(monkeypatch, caplog):
    state = _patch_e2b(
        monkeypatch,
        run_side_effect=RuntimeError("original error"),
        kill_error=OSError("kill failed"),
    )
    env = E2bExecutionEnvironment(dependencies=["requests"])
    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError, match="original error"):
        await env.__aenter__()
    assert state.was_killed()
    assert "Failed to kill E2B sandbox" in caplog.text


async def test_e2b_dependency_install_quotes_packages_and_logs_warning(monkeypatch, caplog):
    async def failing_install(_cmd: str) -> Any:
        return SimpleNamespace(exit_code=1, stdout="collecting...", stderr="No matching dist")

    state = _patch_e2b(monkeypatch, sandbox_id="e2b-live-1", run_side_effect=failing_install)
    deps = ["requests>=2.0", "bad; echo injected"]
    env = E2bExecutionEnvironment(dependencies=deps)
    assert env.sandbox_id is None
    with caplog.at_level(logging.WARNING):
        async with env:
            assert env.sandbox_id == "e2b-live-1"
    assert env.sandbox_id is None
    assert state.recorded == [shlex.join(["pip", "install", *deps])]
    assert "No matching dist" in caplog.text
    assert state.was_killed()


# ---------------------------------------------------------------------------
# Daytona lifecycle, partial-init tolerance, quoting, and sandbox_id
# ---------------------------------------------------------------------------


def _patch_daytona(
    monkeypatch: pytest.MonkeyPatch,
    *,
    sandbox_id: str = "daytona-sbx-456",
    state: str = "started",
    create_error: BaseException | None = None,
    wait_error: BaseException | None = None,
    run_side_effect: Any = None,
    delete_error: Exception | None = None,
) -> SimpleNamespace:
    """Replace `daytona.AsyncDaytona` with a fake following the 2.x SDK's signatures."""
    daytona = pytest.importorskip("daytona")
    calls: list[str] = []
    recorded_cmds: list[str] = []
    create_kwargs: dict[str, Any] = {}

    class FakeProcess:
        async def run(self, command: str | None = None, **_kwargs: Any) -> Any:
            assert command is not None
            recorded_cmds.append(command)
            if callable(run_side_effect):
                return await run_side_effect(command)
            if isinstance(run_side_effect, BaseException):
                raise run_side_effect
            return SimpleNamespace(exit_code=0, reason="exited", stdout="", stderr="", output="")

    class FakeSandbox:
        def __init__(self) -> None:
            self.id = sandbox_id
            self.state = state
            self.process = FakeProcess()

        async def wait(self, *, until: Any = "started", timeout: float = 60) -> Any:
            calls.append("wait")
            if wait_error is not None:
                raise wait_error
            return self

        async def delete(self, *, timeout: float = 60) -> None:
            calls.append("delete")
            if delete_error is not None:
                raise delete_error

    class FakeV2Client:
        async def create(self, image: str | None = None, /, **kwargs: Any) -> FakeSandbox:
            calls.append("create")
            create_kwargs.update(kwargs, image=image)
            if create_error is not None:
                raise create_error
            return FakeSandbox()

        async def create_from_build(self, builder: Any, /, **kwargs: Any) -> FakeSandbox:
            calls.append("create_from_build")
            create_kwargs.update(kwargs, builder=builder)
            if create_error is not None:
                raise create_error
            return FakeSandbox()

        async def delete(self, sandbox: str, /, *, timeout: float = 60) -> None:
            calls.append(f"delete {sandbox}")
            if delete_error is not None:
                raise delete_error

    class FakeAsyncDaytona:
        def __init__(self, config: Any = None) -> None:
            self.config = config
            self.v2 = FakeV2Client()

        async def close(self) -> None:
            calls.append("close")

    monkeypatch.setattr(daytona, "AsyncDaytona", FakeAsyncDaytona)
    return SimpleNamespace(calls=calls, recorded_cmds=recorded_cmds, create_kwargs=create_kwargs)


async def test_daytona_aenter_pip_failure_deletes_sandbox_and_quotes_deps(monkeypatch):
    async def fail_pip(_cmd: str) -> Any:
        return SimpleNamespace(exit_code=1, reason="exited", output="install error")

    events: list[str] = []
    state = _patch_daytona(monkeypatch, run_side_effect=fail_pip)
    deps = ["requests>=2.0", "evil; rm -rf /"]
    env = DaytonaExecutionEnvironment(dependencies=deps, lifespan_handler=_lifespan(events))
    assert env.sandbox_id is None
    with pytest.raises(RuntimeError, match="Failed to install dependencies"):
        await env.__aenter__()
    assert state.recorded_cmds == [shlex.join(["python3", "-m", "pip", "install", *deps])]
    assert state.calls == ["create", "delete", "close"]
    assert env.sandbox_id is None
    assert events == ["enter", "exit"]


async def test_daytona_aenter_wait_failure_still_deletes_sandbox(monkeypatch, caplog):
    state = _patch_daytona(
        monkeypatch,
        state="starting",
        wait_error=RuntimeError("start timed out"),
        delete_error=RuntimeError("sandbox busy"),
    )
    env = DaytonaExecutionEnvironment()
    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError, match="start timed out"):
        await env.__aenter__()
    assert state.calls == ["create", "wait", "delete", "close"]
    assert "Failed to delete Daytona sandbox" in caplog.text
    assert env.sandbox_id is None


@pytest.mark.parametrize("registry_image", [None, "python:3.13-slim"])
@pytest.mark.parametrize("keep_alive", [False, True])
async def test_daytona_failed_create_deletes_sandbox_by_id(monkeypatch, registry_image, keep_alive):
    """SDK >= 2.15 raises for a sandbox that failed to start instead of returning its handle."""
    pytest.importorskip("daytona")
    from daytona.v2 import SandboxTerminalStateError

    error = SandboxTerminalStateError("sbx-failed", "error", reason="boom", operation="create")
    state = _patch_daytona(monkeypatch, create_error=error)
    env = DaytonaExecutionEnvironment(registry_image=registry_image, keep_alive=keep_alive)
    with pytest.raises(SandboxTerminalStateError, match="boom"):
        await env.__aenter__()
    create = "create" if registry_image is None else "create_from_build"
    deleted = [] if keep_alive else ["delete sbx-failed"]
    assert state.calls == [create, *deleted, "close"]


async def test_daytona_create_of_destroyed_sandbox_needs_no_delete(monkeypatch):
    pytest.importorskip("daytona")
    from daytona.v2 import SandboxTerminalStateError

    error = SandboxTerminalStateError("sbx-gone", "destroyed", operation="create")
    state = _patch_daytona(monkeypatch, create_error=error)
    with pytest.raises(SandboxTerminalStateError):
        await DaytonaExecutionEnvironment().__aenter__()
    assert state.calls == ["create", "close"]


async def test_daytona_failed_create_cleanup_error_is_logged(monkeypatch, caplog):
    pytest.importorskip("daytona")
    from daytona.v2 import SandboxTerminalStateError

    error = SandboxTerminalStateError("sbx-failed", "error", operation="create")
    state = _patch_daytona(
        monkeypatch, create_error=error, delete_error=RuntimeError("sandbox busy")
    )
    with caplog.at_level(logging.WARNING), pytest.raises(SandboxTerminalStateError):
        await DaytonaExecutionEnvironment().__aenter__()
    assert state.calls == ["create", "delete sbx-failed", "close"]
    assert "Failed to delete Daytona sandbox" in caplog.text


async def test_daytona_aenter_cancellation_deletes_sandbox_and_propagates(monkeypatch):
    started = asyncio.Event()

    async def slow_run(_cmd: str) -> Any:
        started.set()
        await asyncio.sleep(60)
        return SimpleNamespace(exit_code=0, reason="exited", output="")

    state = _patch_daytona(monkeypatch, run_side_effect=slow_run)
    env = DaytonaExecutionEnvironment(dependencies=["requests"])
    task = asyncio.create_task(env.__aenter__())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert "delete" in state.calls
    assert "close" in state.calls
    assert env.sandbox_id is None


async def test_daytona_create_options_and_keep_alive(monkeypatch):
    state = _patch_daytona(monkeypatch)
    env = DaytonaExecutionEnvironment(
        api_key="dtn_test", region="eu", image="py312", timeout=90.5, keep_alive=True
    )
    async with env:
        pass
    assert state.calls == ["create", "close"]  # started at once: no wait, kept: no delete
    assert state.create_kwargs == {
        "image": "py312",
        "region": "eu",
        "lifecycle_policy": {"timeout_seconds": 91},
    }


async def test_daytona_registry_image_is_imported_through_a_build(monkeypatch):
    pytest.importorskip("daytona")
    from daytona.v2 import ImageBuilder

    state = _patch_daytona(monkeypatch)
    async with DaytonaExecutionEnvironment(registry_image="python:3.13-slim"):
        pass
    assert state.calls == ["create_from_build", "delete", "close"]
    assert isinstance(state.create_kwargs["builder"], ImageBuilder)
    assert state.create_kwargs["lifecycle_policy"] == {"timeout_seconds": 300}


def test_daytona_image_and_registry_image_are_exclusive():
    with pytest.raises(ValueError, match="either image or registry_image"):
        DaytonaExecutionEnvironment(image="py312", registry_image="python:3.13-slim")


async def test_daytona_sandbox_id_tracks_lifecycle(monkeypatch):
    _patch_daytona(monkeypatch, sandbox_id="daytona-live-789")
    env = DaytonaExecutionEnvironment()
    assert env.sandbox_id is None
    async with env:
        assert env.sandbox_id == "daytona-live-789"
    assert env.sandbox_id is None


# ---------------------------------------------------------------------------
# Other cloud providers leak-proof __aenter__
# ---------------------------------------------------------------------------


async def test_hopx_aenter_failure_kills_sandbox(monkeypatch):
    hopx = pytest.importorskip("hopx_ai")
    killed = False

    class FakeCommands:
        async def run(self, _cmd: str) -> Any:
            raise RuntimeError("hopx pip failed")

    class FakeHopxSandbox:
        def __init__(self) -> None:
            self.sandbox_id = "hopx-1"
            self.commands = FakeCommands()

        async def kill(self) -> None:
            nonlocal killed
            killed = True

        @classmethod
        async def create(cls, **_kwargs: Any) -> FakeHopxSandbox:
            return cls()

    monkeypatch.setattr(hopx, "AsyncSandbox", FakeHopxSandbox)
    env = HopxExecutionEnvironment(dependencies=["requests"])
    with pytest.raises(RuntimeError, match="hopx pip failed"):
        await env.__aenter__()
    assert killed
    assert env.sandbox_id is None


async def test_vercel_aenter_cancellation_tears_down_sandbox_and_client(monkeypatch):
    vercel_sandbox = pytest.importorskip("vercel.sandbox")
    started = asyncio.Event()
    calls: list[str] = []

    class FakeVercelSandbox:
        name = "vercel-sbx-1"

        async def run_command(self, _cmd: str, _args: list[str]) -> Any:
            started.set()
            await asyncio.sleep(60)
            return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    class FakeOp:
        async def __aenter__(self) -> FakeVercelSandbox:
            calls.append("op_enter")
            return FakeVercelSandbox()

        async def __aexit__(self, *_exc: object) -> None:
            calls.append("op_exit")

    class FakeClient:
        @classmethod
        def create(cls, **_kwargs: Any) -> FakeClient:
            return cls()

        def create_sandbox(self, **_kwargs: Any) -> FakeOp:
            return FakeOp()

        async def aclose(self) -> None:
            calls.append("client_close")

    monkeypatch.setattr(vercel_sandbox, "SandboxClient", FakeClient)
    env = VercelExecutionEnvironment(dependencies=["requests"])
    task = asyncio.create_task(env.__aenter__())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == ["op_enter", "op_exit", "client_close"]
    assert env.sandbox_id is None


async def test_microsandbox_aenter_failure_stops_sandbox(monkeypatch):
    microsandbox = pytest.importorskip("microsandbox")
    stopped = False

    class FakeMsbSandbox:
        name = "exxec-msb-1"

        async def shell(self, _cmd: str) -> Any:
            raise RuntimeError("msb pip failed")

        async def stop(self) -> None:
            nonlocal stopped
            stopped = True

        @classmethod
        async def create(cls, *_args: Any, **_kwargs: Any) -> FakeMsbSandbox:
            return cls()

    monkeypatch.setattr(microsandbox, "Sandbox", FakeMsbSandbox)
    env = MicrosandboxExecutionEnvironment(dependencies=["requests"])
    with pytest.raises(RuntimeError, match="msb pip failed"):
        await env.__aenter__()
    assert stopped
    assert env.sandbox_id is None


async def test_beam_aenter_invalid_instance_terminates(monkeypatch):
    beam = pytest.importorskip("beam")
    terminated = False

    class FakeInstance:
        container_id = "beam-ctr-1"
        ok = False
        terminated = False

        def terminate(self) -> None:
            nonlocal terminated
            terminated = True
            self.terminated = True

    class FakeSandbox:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def create(self) -> FakeInstance:
            return FakeInstance()

    monkeypatch.setattr(beam, "Sandbox", FakeSandbox)
    env = BeamExecutionEnvironment()
    with pytest.raises(RuntimeError, match="Beam environment not properly initialized"):
        await env.__aenter__()
    assert terminated
    assert env.sandbox_id is None


async def test_beam_does_not_block_the_event_loop(monkeypatch):
    """Creating a sandbox builds the image first, which can take minutes."""
    beam = pytest.importorskip("beam")
    calls: list[str] = []
    loop_thread = threading.get_ident()

    def call(name: str) -> None:
        assert threading.get_ident() != loop_thread
        calls.append(name)

    class FakeSandbox:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def create(self) -> Any:
            call("create")
            return SimpleNamespace(
                container_id="1", ok=True, terminated=False, terminate=lambda: call("terminate")
            )

    monkeypatch.setattr(beam, "Sandbox", FakeSandbox)
    async with BeamExecutionEnvironment():
        assert calls == ["create"]
    assert calls == ["create", "terminate"]


async def test_sprites_aenter_failure_deletes_sprite_and_closes_client(monkeypatch):
    sprites = pytest.importorskip("sprites")
    calls: list[str] = []

    class FakeSprite:
        def __init__(self, name: str) -> None:
            self.name = name

        def delete(self) -> None:
            calls.append("delete")

    class FakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def create_sprite(self, name: str, _config: Any) -> FakeSprite:
            calls.append("create")
            return FakeSprite(name)

        def close(self) -> None:
            calls.append("close")

    monkeypatch.setattr(sprites, "SpritesClient", FakeClient)
    env = SpritesExecutionEnvironment(dependencies=["requests"])

    async def fail_run(*_args: str, **_kwargs: Any) -> Any:
        raise RuntimeError("sprites pip failed")

    monkeypatch.setattr(env, "_run_command_async", fail_run)
    with pytest.raises(RuntimeError, match="sprites pip failed"):
        await env.__aenter__()
    assert calls == ["create", "delete", "close"]
    assert env.sandbox_id is None


@pytest.mark.parametrize("name", [None, "mine"])
async def test_sprite_of_a_cancelled_start_is_deleted(monkeypatch, name: str | None):
    """Creating it can't be interrupted. It would exist until somebody deletes it."""
    sprites = pytest.importorskip("sprites")
    calls: list[str] = []
    creating, created, closed = threading.Event(), threading.Event(), threading.Event()

    class FakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def get_sprite(self, _name: str) -> Any:
            raise RuntimeError("not found")

        def create_sprite(self, name: str, _config: Any) -> Any:
            creating.set()
            assert created.wait(20)
            calls.append("create")
            return SimpleNamespace(name=name, delete=lambda: calls.append("delete"))

        def close(self) -> None:
            calls.append("close")
            closed.set()

    monkeypatch.setattr(sprites, "SpritesClient", FakeClient)
    env = SpritesExecutionEnvironment(name=name)
    entering = asyncio.create_task(env.__aenter__())
    assert await asyncio.to_thread(creating.wait, 20)
    entering.cancel()
    with pytest.raises(asyncio.CancelledError):
        await entering
    created.set()
    assert await asyncio.to_thread(closed.wait, 20)
    assert calls == ["create", "delete", "close"]


async def test_created_at_the_moment_of_the_cancellation():
    """The thread is done already, but the result hasn't arrived yet."""
    removed: list[str] = []
    go, done = threading.Event(), threading.Event()

    def create() -> str:
        assert go.wait(20)
        done.set()
        return "it"

    creating = asyncio.create_task(create_in_thread(create, removed.append))
    await asyncio.sleep(0)
    go.set()
    assert done.wait(20)  # blocks the event loop
    creating.cancel()
    with pytest.raises(asyncio.CancelledError):
        await creating
    async with asyncio.timeout(20):
        while not removed:
            await asyncio.sleep(0.01)
    assert removed == ["it"]


async def test_pyodide_aenter_cancellation_kills_process_and_exits_lifespan(monkeypatch):
    import exxec.pyodide_provider.provider as pyodide_mod

    started = asyncio.Event()
    terminated = False
    events: list[str] = []

    class FakeStdout:
        async def readline(self) -> bytes:
            started.set()
            await asyncio.sleep(60)
            return b""

    class FakeProcess:
        def __init__(self) -> None:
            self.returncode: int | None = None
            self.stdout = FakeStdout()
            self.stderr = None
            self.stdin = None

        def terminate(self) -> None:
            nonlocal terminated
            terminated = True
            self.returncode = -15

        def kill(self) -> None:
            self.returncode = -9

        async def wait(self) -> int:
            return self.returncode or 0

    async def fake_create_process(*_args: Any, **_kwargs: Any) -> FakeProcess:
        return FakeProcess()

    monkeypatch.setattr(pyodide_mod, "create_process", fake_create_process)
    env = PyodideExecutionEnvironment(
        deno_executable="/usr/bin/deno", lifespan_handler=_lifespan(events)
    )
    task = asyncio.create_task(env.__aenter__())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert terminated
    assert events == ["enter", "exit"]


# ---------------------------------------------------------------------------
# sandbox_id defaults and overrides
# ---------------------------------------------------------------------------


async def test_sandbox_id_defaults_to_none():
    local = LocalExecutionEnvironment()
    assert local.sandbox_id is None
    async with local:
        assert local.sandbox_id is None

    mock = MockExecutionEnvironment()
    assert mock.sandbox_id is None
    async with mock:
        assert mock.sandbox_id is None

    srt = SRTExecutionEnvironment()
    try:
        assert srt.sandbox_id is None
    finally:
        srt._cleanup_settings_file()

    assert PyodideExecutionEnvironment(deno_executable=None).sandbox_id is None
    assert SshExecutionEnvironment(host="localhost", username="user").sandbox_id is None


def test_sandbox_id_overrides_across_cloud_providers():
    modal_env = ModalExecutionEnvironment()
    assert modal_env.sandbox_id is None
    modal_env.sandbox = SimpleNamespace(object_id="sb-modal-1")  # type: ignore[assignment]
    assert modal_env.sandbox_id == "sb-modal-1"

    beam_env = BeamExecutionEnvironment()
    assert beam_env.sandbox_id is None
    beam_env.instance = SimpleNamespace(container_id="beam-ctr-1")  # type: ignore[assignment]
    assert beam_env.sandbox_id == "beam-ctr-1"

    hopx_env = HopxExecutionEnvironment()
    assert hopx_env.sandbox_id is None
    hopx_env.sandbox = SimpleNamespace(sandbox_id="hopx-sbx-1")  # type: ignore[assignment]
    assert hopx_env.sandbox_id == "hopx-sbx-1"

    vercel_env = VercelExecutionEnvironment()
    assert vercel_env.sandbox_id is None
    vercel_env.sandbox = SimpleNamespace(name="vercel-sbx-1")  # type: ignore[assignment]
    assert vercel_env.sandbox_id == "vercel-sbx-1"

    sprites_env = SpritesExecutionEnvironment(name="my-sprite")
    assert sprites_env.sandbox_id is None
    sprites_env.sprite = SimpleNamespace(name="my-sprite")  # type: ignore[assignment]
    assert sprites_env.sandbox_id == "my-sprite"


async def test_sprites_filesystem_uses_the_token_from_the_environment(monkeypatch):
    sprites = pytest.importorskip("sprites")
    tokens = []

    def client(*, token: str, **_: Any) -> Any:
        tokens.append(token)
        sprite = SimpleNamespace(delete=lambda: None)
        return SimpleNamespace(create_sprite=lambda _name, _config: sprite, close=lambda: None)

    monkeypatch.setattr(sprites, "SpritesClient", client)
    monkeypatch.setenv("SPRITES_TOKEN", "from-env")
    async with SpritesExecutionEnvironment() as env:
        assert env.get_fs()._token == "from-env"
    async with SpritesExecutionEnvironment(token="given") as env:
        assert env.get_fs()._token == "given"
    assert tokens == ["from-env", "given"]
