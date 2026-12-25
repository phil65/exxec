"""Tests for the spawn-based process and PTY managers and the output broadcaster."""

import asyncio
import os
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING

import pytest

from exxec import LocalExecutionEnvironment
from exxec.output_broadcast import OutputBroadcaster
from exxec.process_manager import SpawnProcessManager
from exxec.pty_manager import PtySize
from exxec.spawn_pty_manager import SpawnPtyManager


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from exxec.pty_manager import PtyManagerProtocol


posix_only = pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX PTYs")
PY = sys.executable


async def collect_until(stream: AsyncIterator[bytes], marker: bytes, timeout: float = 5) -> bytes:
    buffer = b""

    async def consume() -> None:
        nonlocal buffer
        async for chunk in stream:
            buffer += chunk
            if marker in buffer:
                return

    await asyncio.wait_for(consume(), timeout=timeout)
    return buffer


async def test_process_manager_has_no_implicit_timeout() -> None:
    async with LocalExecutionEnvironment(default_command_timeout=0.3) as env:
        pm = env.process_manager
        assert isinstance(pm, SpawnProcessManager)
        script = "import time; time.sleep(1); print('survived')"
        process_id = await pm.start_process(PY, args=["-c", script])
        assert await pm.wait_for_exit(process_id) == 0
        assert "survived" in (await pm.get_output(process_id)).combined


async def test_process_manager_rejects_unknown_ids() -> None:
    async with LocalExecutionEnvironment() as env:
        with pytest.raises(ValueError, match="not found"):
            await env.process_manager.get_output("proc_missing")


@posix_only
async def test_broadcaster_fans_out_and_replays() -> None:
    async with LocalExecutionEnvironment() as env:
        script = "import sys, time; print('one', flush=True); time.sleep(0.3); print('two')"
        handle = await env.spawn(PY, ["-c", script])
        async with handle:
            broadcaster = OutputBroadcaster(handle)
            first = broadcaster.subscribe()
            assert b"one" in await collect_until(first, b"one")
            # Joins late: replays the backlog, then continues live.
            late = broadcaster.subscribe(replay=True)
            rest_first = b"".join([chunk async for chunk in first])
            rest_late = b"".join([chunk async for chunk in late])
            await broadcaster.wait_finished()
            assert broadcaster.finished
    assert b"two" in rest_first
    assert rest_late.replace(b"\r", b"") == b"one\ntwo\n"


async def test_broadcaster_backlog_limit() -> None:
    async with LocalExecutionEnvironment() as env:
        script = "import sys; [print('x' * 99, flush=True) for _ in range(50)]"
        async with await env.spawn(PY, ["-c", script]) as handle:
            broadcaster = OutputBroadcaster(handle, backlog_limit=1000)
            await broadcaster.wait_finished()
            backlog = broadcaster.backlog
    # Whole chunks are evicted, so the backlog may exceed the limit by < 1 chunk.
    assert 0 < len(backlog) < 1000 + 5000


@posix_only
async def test_pty_kill_hangs_up_interactive_shell_quickly() -> None:
    async with LocalExecutionEnvironment() as env:
        manager = env.get_pty_manager()
        info = await manager.create(command="bash", args=["--norc", "-i"])
        await asyncio.sleep(0.2)
        loop = asyncio.get_running_loop()
        started = loop.time()
        assert await manager.kill(info.id) is True
        # Interactive bash ignores SIGTERM; SIGHUP ends it without the kill grace period.
        assert loop.time() - started < 2  # noqa: PLR2004


@posix_only
async def test_pty_manager_default_shell_roundtrip() -> None:
    async with LocalExecutionEnvironment() as env:
        manager = env.get_pty_manager()
        assert isinstance(manager, SpawnPtyManager)
        info = await manager.create(size=PtySize(rows=20, cols=60))
        assert info.status == "running"
        assert info.pid > 0
        await manager.write(info.id, b"echo hello-$((40 + 2))\r")
        output = await collect_until(manager.stream(info.id), b"hello-42")
        assert b"hello-42" in output
        assert await manager.kill(info.id) is True
        assert await manager.get_info(info.id) is None
        assert await manager.kill(info.id) is False


@posix_only
async def test_pty_manager_replays_early_output_and_records_exit() -> None:
    async with LocalExecutionEnvironment() as env:
        manager = env.get_pty_manager()
        info = await manager.create(command=PY, args=["-c", "print('early'); raise SystemExit(3)"])
        assert isinstance(manager, SpawnPtyManager)
        assert await manager.wait(info.id) == 3  # noqa: PLR2004
        # Subscribing after the process already finished still yields its output.
        output = b"".join([chunk async for chunk in manager.stream(info.id)])
        assert b"early" in output
        session = await manager.get_info(info.id)
        assert session is not None
        assert session.status == "exited"
        assert session.exit_code == 3  # noqa: PLR2004


@posix_only
async def test_pty_manager_concurrent_streams_and_read() -> None:
    async with LocalExecutionEnvironment() as env:
        manager = env.get_pty_manager()
        script = (
            "import time; [print(f'line{i}', flush=True) or time.sleep(0.02) for i in range(20)]"
        )
        info = await manager.create(command=PY, args=["-c", script])

        async def drain() -> bytes:
            return b"".join([chunk async for chunk in manager.stream(info.id)])

        first, second = await asyncio.gather(drain(), drain())
        read_data = b""
        while chunk := await manager.read(info.id, 7):
            assert len(chunk) <= 7  # noqa: PLR2004
            read_data += chunk
    assert first == second
    assert b"line19" in first
    assert read_data == first


@posix_only
async def test_pty_manager_resize_and_list() -> None:
    async with LocalExecutionEnvironment() as env:
        manager = env.get_pty_manager()
        script = (
            # os.write + os._exit: the signal can arrive while print('ready') is still
            # writing, and a print() in the handler then fails with "reentrant call".
            "import os, signal, time\n"
            "def on_winch(*_):\n"
            "    size = os.get_terminal_size()\n"
            "    os.write(1, f'size {size.lines} {size.columns}\\n'.encode())\n"
            "    os._exit(0)\n"
            "signal.signal(signal.SIGWINCH, on_winch)\n"
            "print('ready', flush=True)\n"
            # Not signal.pause(): it waits forever if the signal arrives just before the call.
            "while True:\n"
            "    time.sleep(0.05)\n"
        )
        info = await manager.create(command=PY, args=["-c", script])
        assert [session.id for session in await manager.list_sessions()] == [info.id]
        stream = manager.stream(info.id)
        await collect_until(stream, b"ready")
        await manager.resize(info.id, PtySize(rows=12, cols=34))
        rest = b"".join([chunk async for chunk in stream])
        assert b"size 12 34" in rest
        session = await manager.get_info(info.id)
        assert session is not None
        assert session.size == PtySize(rows=12, cols=34)


@posix_only
async def test_env_exit_kills_pty_sessions() -> None:
    async with LocalExecutionEnvironment() as env:
        manager = env.get_pty_manager()
        info = await manager.create(command=PY, args=["-c", "import time; time.sleep(30)"])
    assert await manager.get_info(info.id) is None


@posix_only
async def test_unknown_pty_session_raises() -> None:
    async with LocalExecutionEnvironment() as env:
        with pytest.raises(KeyError):
            await env.get_pty_manager().write("pty_missing", b"x")


async def test_pty_manager_unavailable_without_pty_support() -> None:
    from exxec.base import ExecutionEnvironment

    class NoPty(LocalExecutionEnvironment):
        supports_pty = False

    assert ExecutionEnvironment.supports_pty is False
    async with NoPty() as env:
        with pytest.raises(NotImplementedError):
            env.get_pty_manager()


@posix_only
async def test_pty_manager_read_goes_on_after_a_timeout() -> None:
    async with LocalExecutionEnvironment() as env:
        manager = env.get_pty_manager()
        info = await manager.create(command="cat")
        for _ in range(3):
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(manager.read(info.id), 0.02)
        await manager.write(info.id, b"hello\n")
        output = b""
        while output.count(b"hello") < 2:  # the terminal's echo and cat's output  # noqa: PLR2004
            output += await asyncio.wait_for(manager.read(info.id, 4), 5)
        # A waiting read ends with the session
        reader = asyncio.create_task(_read_rest(manager, info.id))
        await asyncio.sleep(0)
        await manager.kill(info.id)
        await asyncio.wait_for(reader, 5)


@posix_only
async def test_leaving_the_environment_hangs_up_terminals() -> None:
    """The shell passes the hangup on to its jobs, which are in groups of their own."""
    loop = asyncio.get_running_loop()
    async with LocalExecutionEnvironment() as env:
        manager = env.get_pty_manager()
        assert isinstance(manager, SpawnPtyManager)
        # Without history expansion: bash 3.2 (macOS) finds `!-` in `$!-`
        info = await manager.create(command="bash", args=["--norc", "+H", "-i"])
        assert await _wait_for_output(manager, info.id, rb"[$#] ")
        await manager.write(info.id, b"sleep 300 & echo job-$!-\n")
        job = await _wait_for_output(manager, info.id, rb"job-(\d+)-")
        assert job is not None, manager._sessions[info.id].broadcaster.backlog
        started = loop.time()
    assert loop.time() - started < 4  # noqa: PLR2004  # no grace period (5 s)
    for _ in range(100):
        if not _alive(int(job[1])):
            break
        await asyncio.sleep(0.05)
    assert not _alive(int(job[1]))


async def _wait_for_output(
    manager: SpawnPtyManager, pty_id: str, pattern: bytes
) -> re.Match[bytes] | None:
    for _ in range(200):
        if match := re.search(pattern, manager._sessions[pty_id].broadcaster.backlog):
            return match
        await asyncio.sleep(0.05)
    return None


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        if sys.platform != "linux":
            return True
        return " Z " not in Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except ProcessLookupError, FileNotFoundError:  # it can end while the file is read
        return False


@posix_only
async def test_cleanup_ends_processes_at_the_same_time(monkeypatch) -> None:
    """The grace periods of processes that ignore TERM don't add up."""
    waiting = 0
    most = 0

    async def release(process_id: str) -> None:
        nonlocal waiting, most
        waiting += 1
        most = max(most, waiting)
        await asyncio.sleep(0)
        waiting -= 1
        if process_id == ids[0]:
            raise RuntimeError("first")
        done.append(process_id)

    async with LocalExecutionEnvironment() as env:
        manager = env.process_manager
        assert isinstance(manager, SpawnProcessManager)
        ids = [await manager.start_process("sleep 30") for _ in range(3)]
        done: list[str] = []
        with monkeypatch.context() as patch:
            patch.setattr(manager, "release_process", release)
            with pytest.raises(RuntimeError, match="first"):
                await manager.cleanup()
    assert most == 3  # noqa: PLR2004
    assert done == ids[1:]


async def _read_rest(manager: PtyManagerProtocol, pty_id: str) -> None:
    while await manager.read(pty_id):
        pass
