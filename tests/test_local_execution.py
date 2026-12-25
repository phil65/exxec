"""Tests for LocalExecutionEnvironment."""

import asyncio
import os
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from exxec import LocalExecutionEnvironment
from exxec.events import OutputEvent, ProcessErrorEvent


if TYPE_CHECKING:
    from pathlib import Path


EXPECTED_RESULT = 84


async def test_local_execution_with_main_function():
    """Test execution with main function returning a value."""
    code = """
async def main():
    return "Hello from local execution!"
"""

    async with LocalExecutionEnvironment(isolated=False) as env:
        result = await env.execute(code)

    assert result.success is True
    assert result.result == "Hello from local execution!"
    assert result.duration >= 0
    assert result.error is None
    assert result.error_type is None


async def test_local_execution_with_result_variable():
    """Test execution using _result variable."""
    code = """
_result = 42 * 2
"""

    async with LocalExecutionEnvironment(isolated=False) as env:
        result = await env.execute(code)

    assert result.success is True
    assert result.result == EXPECTED_RESULT
    assert result.duration >= 0
    assert result.error is None


async def test_local_execution_error_handling():
    """Test error handling in local execution."""
    code = """
async def main():
    raise ValueError("Test error message")
"""

    async with LocalExecutionEnvironment(isolated=False) as env:
        result = await env.execute(code)

    assert result.success is False
    assert result.result is None
    assert result.duration >= 0
    assert "Test error message" in str(result.error)
    assert result.error_type == "ValueError"


async def test_local_execution_no_result():
    """Test execution when no result or main function is present."""
    code = """
x = 1 + 1
print("This should not be the result")
"""

    async with LocalExecutionEnvironment(isolated=False) as env:
        result = await env.execute(code)

    assert result.success is True
    assert result.result is None
    assert result.duration >= 0
    assert result.error is None


async def test_local_execution_streaming():
    """Test streaming execution with print statements."""
    code = """
import time
import asyncio

async def main():
    print("Starting execution")
    await asyncio.sleep(0.1)
    print("Middle of execution")
    await asyncio.sleep(0.1)
    print("Ending execution")
    return "Stream test complete"
"""

    async with LocalExecutionEnvironment(isolated=False) as env:
        output_lines = [line async for line in env.execute_stream(code)]

    # Check that we got the expected output lines
    min_expected_lines = 3
    assert len(output_lines) >= min_expected_lines
    assert any("Starting execution" in line for line in output_lines)
    assert any("Middle of execution" in line for line in output_lines)
    assert any("Ending execution" in line for line in output_lines)
    assert any("Result: Stream test complete" in line for line in output_lines)


if __name__ == "__main__":
    pytest.main(["-v", __file__])


@pytest.mark.skipif(sys.platform == "win32", reason="uses POSIX shell syntax")
async def test_execute_command_honours_env_cwd(tmp_path: Path) -> None:
    """Like `stream_command`, `execute_command` runs in the environment's cwd."""
    async with LocalExecutionEnvironment(cwd=str(tmp_path)) as env:
        result = await env.execute_command("pwd")
    assert result.exit_code == 0
    assert os.path.realpath((result.stdout or "").strip()) == os.path.realpath(tmp_path)


@pytest.mark.parametrize(
    "code",
    ["raise ValueError('boom')", "def main(): raise ValueError('boom')"],
)
async def test_streamed_exception_ends_in_an_error_event(code: str) -> None:
    async with LocalExecutionEnvironment() as env:
        events = [event async for event in env.stream_code(f"print('before')\n{code}")]
    assert next(e.data for e in events if isinstance(e, OutputEvent)) == "before"
    assert isinstance(events[-1], ProcessErrorEvent)
    assert (events[-1].error_type, events[-1].error) == ("ValueError", "boom")


async def test_streamed_timeout_ends_in_an_error_event() -> None:
    code = "import asyncio\nasync def main():\n    await asyncio.sleep(60)"
    async with LocalExecutionEnvironment(default_command_timeout=0.05) as env:
        events = [event async for event in env.stream_code(code)]
    assert isinstance(events[-1], ProcessErrorEvent)
    assert events[-1].error_type == "TimeoutError"
    assert events[-1].error == "Execution timed out after 0.05 seconds"


async def test_closing_the_code_stream_ends_the_code() -> None:
    code = (
        "import asyncio, os\n"
        "async def main():\n"
        "    print('running')\n"
        "    try:\n"
        "        await asyncio.sleep(60)\n"
        "    finally:\n"
        "        os.environ['EXXEC_TEST_ENDED'] = '1'\n"
    )
    stdout = sys.stdout
    try:
        async with LocalExecutionEnvironment() as env:
            stream = env.stream_code(code)
            async for event in stream:
                if isinstance(event, OutputEvent):
                    break
            await stream.aclose()  # type: ignore[attr-defined]
            assert os.environ.get("EXXEC_TEST_ENDED") == "1"
            assert sys.stdout is stdout
    finally:
        os.environ.pop("EXXEC_TEST_ENDED", None)


@pytest.mark.skipif(sys.platform == "win32", reason="uses POSIX commands")
def test_execute_command_does_not_read_the_hosts_stdin() -> None:
    script = (
        "import asyncio, sys\n"
        "from exxec import LocalExecutionEnvironment\n"
        "async def main():\n"
        "    async with LocalExecutionEnvironment() as env:\n"
        "        return (await env.execute_command('cat')).stdout\n"
        "print([asyncio.run(main()), sys.stdin.read()])\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        input="host data",
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert result.stdout == "['', 'host data']\n"


async def test_overlapping_streams_get_their_own_output() -> None:
    code = (
        "import asyncio, threading\n"
        "async def main():\n"
        "    for i in range({count}):\n"
        "        print('{name}')\n"
        "        await asyncio.sleep(0.02)\n"
    )
    stdout, stderr = sys.stdout, sys.stderr

    async def collect(name: str, count: int) -> list[str]:
        async with LocalExecutionEnvironment() as env:
            stream = env.stream_code(code.format(name=name, count=count))
            return "".join([e.data async for e in stream if isinstance(e, OutputEvent)]).split()

    async def host() -> None:
        for _ in range(5):
            print("host")
            await asyncio.sleep(0.02)

    outputs = await asyncio.gather(collect("A", 3), collect("B", 9), collect("C", 6), host())
    assert outputs[:3] == [["A"] * 3, ["B"] * 9, ["C"] * 6]
    assert sys.stdout is stdout
    assert sys.stderr is stderr


async def test_output_of_the_codes_own_threads_is_streamed() -> None:
    code = (
        "import threading\n"
        "thread = threading.Thread(target=print, args=('from a thread',))\n"
        "thread.start()\nthread.join()\n"
    )
    async with LocalExecutionEnvironment() as env:
        events = [event async for event in env.stream_code(code)]
    assert "".join(e.data for e in events if isinstance(e, OutputEvent)) == "from a thread\n"


async def _run(env: LocalExecutionEnvironment, code: str, how: str) -> str | None:
    """Run code with `execute()` or `stream_code()`; return its error."""
    if how == "execute":
        return (await env.execute(code)).error
    last = [event async for event in env.stream_code(code)][-1]
    return last.error if isinstance(last, ProcessErrorEvent) else None


@pytest.mark.parametrize("how", ["execute", "stream"])
async def test_top_level_code_leaves_the_event_loop_free(how: str) -> None:
    code = "import threading\nthreading.Event().wait(20)\ndef main(): print('not reached')"
    async with LocalExecutionEnvironment(default_command_timeout=0.1) as env, asyncio.timeout(10):
        assert await _run(env, code, how) == "Execution timed out after 0.1 seconds"


@pytest.mark.parametrize("how", ["execute", "stream"])
async def test_top_level_code_can_run_an_event_loop(how: str) -> None:
    code = (
        "import asyncio\n"
        "runs = []\n"
        "async def main():\n"
        "    assert not runs\n"
        "    runs.append(1)\n"
        "    return 'result'\n"
        "asyncio.run(main())\n"
    )
    async with LocalExecutionEnvironment() as env:
        assert await _run(env, code, how) is None
        assert (await env.execute(code)).result == "result"


@pytest.mark.parametrize("how", ["execute", "stream", "cancel"])
async def test_async_main_ends_with_its_time_limit(
    how: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EXXEC_TEST_ENDED", "")
    code = (
        "import asyncio, os\n"
        "async def main():\n"
        "    try:\n"
        "        await asyncio.sleep(60)\n"
        "    finally:\n"
        "        os.environ['EXXEC_TEST_ENDED'] += 'x'\n"
    )
    async with LocalExecutionEnvironment(default_command_timeout=0.3) as env, asyncio.timeout(10):
        if how == "cancel":
            env.default_command_timeout = None
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(env.execute(code), 0.3)
        else:
            assert await _run(env, code, how) == "Execution timed out after 0.3 seconds"
    assert os.environ["EXXEC_TEST_ENDED"] == "x"


async def test_result_does_not_wait_for_threads_the_code_left_behind() -> None:
    code = (
        "import asyncio, threading\n"
        "release = threading.Event()\n"
        "async def main():\n"
        "    slow = asyncio.create_task(asyncio.to_thread(release.wait, 20))\n"
        "    await asyncio.sleep(0)\n"
        "    return release\n"
    )
    async with LocalExecutionEnvironment(default_command_timeout=10) as env:
        result = await env.execute(code)
    assert result.success, result.error
    assert not result.result.is_set()
    result.result.set()


async def test_output_of_code_that_uses_exxec_itself_is_streamed() -> None:
    code = (
        "from exxec import LocalExecutionEnvironment\n"
        "async def main():\n"
        "    async with LocalExecutionEnvironment() as env:\n"
        "        events = [event async for event in env.stream_code(\"print('streamed')\")]\n"
        "        await env.execute(\"print('executed')\")\n"
        "    print(''.join([getattr(event, 'data', '') for event in events]), end='')\n"
    )
    async with LocalExecutionEnvironment() as env:
        events = [event async for event in env.stream_code(code)]
    output = "".join(e.data for e in events if isinstance(e, OutputEvent))
    assert output == "streamed\nexecuted\nstreamed\n"
