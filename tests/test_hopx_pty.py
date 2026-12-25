"""HopX PTY manager with a stand-in for the SDK's terminal."""

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from exxec.hopx_provider.pty_manager import HopxPtyManager


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def _manager(messages: asyncio.Queue[dict[str, Any]]) -> HopxPtyManager:
    async def connect() -> Any:
        return SimpleNamespace(close=lambda: asyncio.sleep(0))

    async def iter_output(_ws: Any) -> AsyncIterator[dict[str, Any]]:
        while True:
            yield await messages.get()

    terminal = SimpleNamespace(connect=connect, iter_output=iter_output)
    return HopxPtyManager(SimpleNamespace(terminal=terminal))  # type: ignore[arg-type]


async def test_stream_delivers_everything_until_the_exit() -> None:
    messages: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    manager = _manager(messages)
    session = await manager.create()

    async def collect() -> bytes:
        return b"".join([chunk async for chunk in manager.stream(session.id)])

    task = asyncio.create_task(collect())
    messages.put_nowait({"type": "output", "data": "first "})
    messages.put_nowait({"type": "output", "data": "last"})
    messages.put_nowait({"type": "exit"})
    assert await asyncio.wait_for(task, 5) == b"first last"


async def test_stream_of_a_finished_program_delivers_its_output() -> None:
    messages: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    manager = _manager(messages)
    messages.put_nowait({"type": "output", "data": "short"})
    messages.put_nowait({"type": "exit"})
    session = await manager.create()
    while session.status == "running":
        await asyncio.sleep(0)
    assert [chunk async for chunk in manager.stream(session.id)] == [b"short"]


async def test_read_keeps_what_exceeds_the_size() -> None:
    messages: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    manager = _manager(messages)
    session = await manager.create()
    messages.put_nowait({"type": "output", "data": "0123456789"})
    assert [await manager.read(session.id, 4) for _ in range(4)] == [b"0123", b"4567", b"89", b""]
    await manager.kill(session.id)
