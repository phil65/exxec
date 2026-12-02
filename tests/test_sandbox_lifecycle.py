"""Unit tests for leak-proof `__aenter__`, dependency install handling, and `sandbox_id`."""

import asyncio
import contextlib
import logging
import shlex
import sys
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from exxec import (
    BeamExecutionEnvironment,
    CloudflareExecutionEnvironment,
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
from exxec.acp_provider import ACPExecutionEnvironment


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
    start_error: BaseException | None = None,
    exec_side_effect: Any = None,
    stop_error: Exception | None = None,
    delete_error: Exception | None = None,
) -> SimpleNamespace:
    calls: list[str] = []
    recorded_cmds: list[str] = []

    class FakeCodeLanguage:
        PYTHON = "python"
        JAVASCRIPT = "javascript"
        TYPESCRIPT = "typescript"

    class FakeCreateParams:
        def __init__(self, image: str, language: Any) -> None:
            self.image = image
            self.language = language

    class FakeProcess:
        async def exec(self, cmd: str, **_kwargs: Any) -> Any:
            recorded_cmds.append(cmd)
            if callable(exec_side_effect):
                return await exec_side_effect(cmd)
            if isinstance(exec_side_effect, BaseException):
                raise exec_side_effect
            return SimpleNamespace(exit_code=0, result="")

    class FakeSandbox:
        def __init__(self) -> None:
            self.id = sandbox_id
            self.process = FakeProcess()

        async def start(self, timeout: float | None = None) -> None:
            calls.append("start")
            if start_error is not None:
                raise start_error

        async def stop(self) -> None:
            calls.append("stop")
            if stop_error is not None:
                raise stop_error

        async def delete(self) -> None:
            calls.append("delete")
            if delete_error is not None:
                raise delete_error

    class FakeDaytonaConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeAsyncDaytona:
        def __init__(self, _config: Any = None) -> None:
            pass

        async def create(self, _params: Any) -> FakeSandbox:
            calls.append("create")
            return FakeSandbox()

        async def close(self) -> None:
            calls.append("close")

    daytona_mod = ModuleType("daytona")
    daytona_mod.AsyncDaytona = FakeAsyncDaytona  # type: ignore[attr-defined]
    daytona_mod.DaytonaConfig = FakeDaytonaConfig  # type: ignore[attr-defined]
    common_mod = ModuleType("daytona.common")
    common_daytona_mod = ModuleType("daytona.common.daytona")
    common_daytona_mod.CreateSandboxFromImageParams = FakeCreateParams  # type: ignore[attr-defined]
    common_daytona_mod.CodeLanguage = FakeCodeLanguage  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "daytona", daytona_mod)
    monkeypatch.setitem(sys.modules, "daytona.common", common_mod)
    monkeypatch.setitem(sys.modules, "daytona.common.daytona", common_daytona_mod)
    return SimpleNamespace(calls=calls, recorded_cmds=recorded_cmds)


async def test_daytona_aenter_pip_failure_deletes_sandbox_and_quotes_deps(monkeypatch):
    async def fail_pip(_cmd: str) -> Any:
        return SimpleNamespace(exit_code=1, result="install error")

    events: list[str] = []
    state = _patch_daytona(monkeypatch, exec_side_effect=fail_pip)
    deps = ["requests>=2.0", "evil; rm -rf /"]
    env = DaytonaExecutionEnvironment(dependencies=deps, lifespan_handler=_lifespan(events))
    assert env.sandbox_id is None
    with pytest.raises(RuntimeError, match="Failed to install dependencies"):
        await env.__aenter__()
    assert state.recorded_cmds == [shlex.join(["pip", "install", *deps])]
    assert "stop" in state.calls
    assert "delete" in state.calls
    assert "close" in state.calls
    assert env.sandbox_id is None
    assert events == ["enter", "exit"]


async def test_daytona_aenter_start_failure_still_deletes_sandbox(monkeypatch, caplog):
    state = _patch_daytona(
        monkeypatch,
        start_error=RuntimeError("start timed out"),
        stop_error=RuntimeError("sandbox not running"),
    )
    env = DaytonaExecutionEnvironment()
    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError, match="start timed out"):
        await env.__aenter__()
    assert state.calls == ["create", "start", "stop", "delete", "close"]
    assert "Failed to stop Daytona sandbox" in caplog.text
    assert env.sandbox_id is None


async def test_daytona_aenter_cancellation_deletes_sandbox_and_propagates(monkeypatch):
    started = asyncio.Event()

    async def slow_exec(_cmd: str) -> Any:
        started.set()
        await asyncio.sleep(60)
        return SimpleNamespace(exit_code=0, result="")

    state = _patch_daytona(monkeypatch, exec_side_effect=slow_exec)
    env = DaytonaExecutionEnvironment(dependencies=["requests"])
    task = asyncio.create_task(env.__aenter__())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert "stop" in state.calls
    assert "delete" in state.calls
    assert "close" in state.calls
    assert env.sandbox_id is None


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


async def test_cloudflare_aenter_failure_cleans_up_session_and_client(monkeypatch):
    httpx2 = pytest.importorskip("httpx2")
    calls: list[tuple[str, str]] = []

    class FakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def post(self, url: str, **_kwargs: Any) -> Any:
            calls.append(("POST", url))
            if url.endswith("/api/execute"):
                raise RuntimeError("install failed")
            return SimpleNamespace(status_code=200, headers={}, text="")

        async def delete(self, url: str, **_kwargs: Any) -> Any:
            calls.append(("DELETE", url))
            return SimpleNamespace(status_code=200)

        async def aclose(self) -> None:
            calls.append(("CLOSE", ""))

    monkeypatch.setattr(httpx2, "AsyncClient", FakeClient)
    env = CloudflareExecutionEnvironment(
        base_url="https://worker.example",
        session_id="cf-sess-1",
        dependencies=["requests"],
    )
    assert env.sandbox_id is None
    with pytest.raises(RuntimeError, match="install failed"):
        await env.__aenter__()
    assert ("DELETE", "https://worker.example/api/process/kill-all") in calls
    assert ("CLOSE", "") in calls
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
    assert ACPExecutionEnvironment(fs=None, requests=None).sandbox_id is None  # type: ignore[arg-type]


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

    msb_env = MicrosandboxExecutionEnvironment()
    assert msb_env.sandbox_id is None
    msb_env.sandbox = SimpleNamespace(name="exxec-msb-1")  # type: ignore[assignment]
    assert msb_env.sandbox_id == "exxec-msb-1"

    cf_env = CloudflareExecutionEnvironment(session_id="cf-sess-1")
    assert cf_env.sandbox_id is None
    cf_env._session_created = True
    assert cf_env.sandbox_id == "cf-sess-1"
