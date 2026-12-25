"""Tests for Sprites terminals with a stand-in for the SDK's WebSocket."""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from exxec.sprites_provider import SpritesPtyManager


pytest.importorskip("sprites")


class FakeWebSocket:
    """Records the messages sent; receives nothing until it is closed."""

    def __init__(self) -> None:
        self.sent: list[bytes] = []
        self._closed = asyncio.Event()

    async def send(self, message: bytes) -> None:
        await asyncio.sleep(0)
        self.sent.append(message)

    async def close(self) -> None:
        self._closed.set()

    def __aiter__(self) -> FakeWebSocket:
        return self

    async def __anext__(self) -> bytes:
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
