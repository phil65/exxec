"""Tests for Sprites terminals with a stand-in for the SDK's WebSocket."""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from exxec.sprites_provider import SpritesPtyManager


pytest.importorskip("sprites")


class FakeWebSocket:
    """Records the messages sent; delivers queued incoming frames until closed."""

    def __init__(self, incoming: list[str | bytes] | None = None) -> None:
        self.sent: list[bytes] = []
        self._incoming: list[str | bytes] = list(incoming or [])
        self._closed = asyncio.Event()

    async def send(self, message: bytes) -> None:
        await asyncio.sleep(0)
        self.sent.append(message)

    async def close(self) -> None:
        self._closed.set()

    def __aiter__(self) -> FakeWebSocket:
        return self

    async def __anext__(self) -> str | bytes:
        if self._incoming:
            await asyncio.sleep(0)
            return self._incoming.pop(0)
        await self._closed.wait()
        raise StopAsyncIteration


async def test_concurrent_large_writes_are_not_mixed(monkeypatch):
    socket = FakeWebSocket()

    async def connect(*_args: Any, **_kwargs: Any) -> FakeWebSocket:
        return socket

    monkeypatch.setattr("sprites.websocket.connect", connect)
    client = SimpleNamespace(base_url="https://sprites.test", token="t")
    manager = SpritesPtyManager(SimpleNamespace(name="demo", client=client))  # type: ignore[arg-type]
    info = await manager.create()
    size = 1024 * 1024  # more than the SDK (since 0.9) sends in one message
    await asyncio.gather(manager.write(info.id, b"a" * size), manager.write(info.id, b"b" * size))
    received = b"".join(socket.sent)
    assert received == b"a" * size + b"b" * size
    assert await manager.kill(info.id)


async def test_stream_yields_terminal_output_without_control_json(monkeypatch):
    socket = FakeWebSocket([
        '{"type": "session_info", "tty": true}',
        b"hello ",
        b"world\r\n",
        '{"type": "exit", "exit_code": 0}',
    ])

    async def connect(*_args: Any, **_kwargs: Any) -> FakeWebSocket:
        return socket

    monkeypatch.setattr("sprites.websocket.connect", connect)
    client = SimpleNamespace(base_url="https://sprites.test", token="t")
    manager = SpritesPtyManager(SimpleNamespace(name="demo", client=client))  # type: ignore[arg-type]
    info = await manager.create()
    async with asyncio.timeout(3.0):
        chunks = [chunk async for chunk in manager.stream(info.id)]
    assert b"".join(chunks) == b"hello world\r\n"
    assert await manager.kill(info.id)


async def test_read_preserves_bytes_beyond_size_and_excludes_control_json(monkeypatch):
    socket = FakeWebSocket([
        '{"type": "session_info", "tty": true}',
        b"abcdefghij",
    ])

    async def connect(*_args: Any, **_kwargs: Any) -> FakeWebSocket:
        return socket

    monkeypatch.setattr("sprites.websocket.connect", connect)
    client = SimpleNamespace(base_url="https://sprites.test", token="t")
    manager = SpritesPtyManager(SimpleNamespace(name="demo", client=client))  # type: ignore[arg-type]
    info = await manager.create()
    first = await manager.read(info.id, size=4)
    second = await manager.read(info.id, size=4)
    third = await manager.read(info.id, size=4)
    assert (first, second, third) == (b"abcd", b"efgh", b"ij")
    assert await manager.kill(info.id)


async def test_stream_delivers_output_while_session_is_running(monkeypatch):
    socket = FakeWebSocket([b"live prompt$ "])

    async def connect(*_args: Any, **_kwargs: Any) -> FakeWebSocket:
        return socket

    monkeypatch.setattr("sprites.websocket.connect", connect)
    client = SimpleNamespace(base_url="https://sprites.test", token="t")
    manager = SpritesPtyManager(SimpleNamespace(name="demo", client=client))  # type: ignore[arg-type]
    info = await manager.create()
    stream = manager.stream(info.id)
    async with asyncio.timeout(2.0):
        chunk = await anext(stream)
    assert chunk == b"live prompt$ "
    assert info.status == "running"
    assert await manager.kill(info.id)
