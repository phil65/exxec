"""How the Pyodide environment talks to its server, against a fake one (no Deno needed)."""

import asyncio
import contextlib
import sys
from typing import TYPE_CHECKING

import pytest

from exxec import PyodideExecutionEnvironment
from exxec.events import OutputEvent
import exxec.pyodide_provider.provider as pyodide_module


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


FAKE_SERVER = """
import json, sys, time

def send(message):
    print(json.dumps(message), flush=True)

packages, calls = [], 0
send({"ready": True})
for line in sys.stdin:
    request = json.loads(line)
    number, method, params = request["id"], request["method"], request["params"]
    code = params.get("code")
    calls += 1
    if method == "install":
        packages += params["packages"]
        send({"id": number, "result": {"success": True}})
    elif method == "stream":
        send({"id": number, "event": {"type": "started"}})
        send({"id": number, "event": {"type": "output", "data": code}})
        if code == "hang":
            time.sleep(60)
        send({"id": number, "event": {"type": "completed", "exit_code": 0}})
    elif method == "execute":
        if code == "hang":
            time.sleep(60)
        result = {"code": code, "calls": calls, "packages": packages}
        send({"id": number, "result": {"success": True, "result": result}})
    elif method == "shutdown":
        send({"id": number, "result": {"success": True}})
        break
    else:
        time.sleep(0.3)
        send({"id": number, "result": params})
"""


@pytest.fixture
async def env(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[PyodideExecutionEnvironment]:
    monkeypatch.setattr(
        pyodide_module, "build_command", lambda *_, **__: [sys.executable, "-c", FAKE_SERVER]
    )
    async with PyodideExecutionEnvironment(
        dependencies=["numpy"], deno_executable="deno"
    ) as environment:
        yield environment


async def check_new_session(env: PyodideExecutionEnvironment) -> None:
    """The next calls get their own results, from a new server with the dependencies."""
    async with asyncio.timeout(30):
        first, second = await env.execute("first"), await env.execute("second")
    assert first.result == {"code": "first", "calls": 2, "packages": ["numpy"]}
    assert second.result == {"code": "second", "calls": 3, "packages": ["numpy"]}


async def test_calls_after_a_timeout(env: PyodideExecutionEnvironment) -> None:
    env.timeout = 0.05
    result = await env.execute("hang")
    assert result.error_type == "TimeoutError"
    assert result.error is not None
    assert "session was reset" in result.error
    env.timeout = 30
    await check_new_session(env)


async def test_calls_after_a_cancelled_one(env: PyodideExecutionEnvironment) -> None:
    task = asyncio.create_task(env.execute("hang"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await check_new_session(env)


async def test_calls_after_closing_a_stream(env: PyodideExecutionEnvironment) -> None:
    async with contextlib.aclosing(env.stream_code("hang")) as events:  # type: ignore[type-var]
        async for event in events:
            if isinstance(event, OutputEvent):
                break
    await check_new_session(env)


async def test_finished_stream_keeps_the_session(env: PyodideExecutionEnvironment) -> None:
    events = [event async for event in env.stream_code("text")]
    assert [event.event_type for event in events] == ["started", "output", "completed"]
    result = await env.execute("next")
    assert result.result == {"code": "next", "calls": 3, "packages": ["numpy"]}


async def test_cancelled_filesystem_call_keeps_the_session(
    env: PyodideExecutionEnvironment,
) -> None:
    task = asyncio.create_task(env.get_fs()._exists("/tmp"))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    result = await env.execute("next")
    assert result.result == {"code": "next", "calls": 3, "packages": ["numpy"]}


async def test_leaving_after_a_timeout(env: PyodideExecutionEnvironment) -> None:
    env.timeout = 0.05
    process = env._process
    assert process is not None
    await env.execute("hang")
    async with asyncio.timeout(30):
        await env.__aexit__(None, None, None)
    assert process.returncode is not None
    assert (await env.execute("x")).error == "Process not running"
