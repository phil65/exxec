"""`stream_command()` implemented on top of `spawn()`.

Environments with `supports_spawn` can delegate `stream_command()` here to get real
streaming with uniform semantics: one output event per read (raw chunks, line breaks
kept, see `OutputEvent`), a total time limit that kills the process (group), and
termination when the stream is closed.
"""

import asyncio
import codecs
import contextlib
from typing import TYPE_CHECKING

from exxec.events import OutputEvent, ProcessCompletedEvent, ProcessErrorEvent, ProcessStartedEvent


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Awaitable

    from exxec.base import ExecutionEnvironment
    from exxec.events import ExecutionEvent


async def stream_command_via_spawn(
    env: ExecutionEnvironment,
    command: str,
    *,
    timeout: float | None,
    process_id: str,
    display_command: str | None = None,
) -> AsyncIterator[ExecutionEvent]:
    """Run a shell command via `env.spawn()` and stream its output as it is produced.

    The command's stdin is empty: there is no way to send input.

    Args:
        env: Environment with `supports_spawn`
        command: Shell command line
        timeout: Total time limit in seconds (defaults to the environment's
            `default_command_timeout`; no limit if both are None)
        process_id: ID used in the emitted events
        display_command: Command shown in the started event (defaults to `command`)

    Yields:
        Started, output (raw chunks, see `OutputEvent`) and completed/error events
    """
    effective_timeout = timeout if timeout is not None else env.default_command_timeout
    yield ProcessStartedEvent(process_id=process_id, command=display_command or command)
    try:
        handle = await env.spawn(command)
    except Exception as e:  # noqa: BLE001
        yield ProcessErrorEvent.failed(e, process_id=process_id)
        return
    loop = asyncio.get_running_loop()
    deadline = None if effective_timeout is None else loop.time() + effective_timeout

    async def before_deadline[T](awaitable: Awaitable[T]) -> T:
        # Bounded per await (never across a yield), so a timeout cannot cancel the
        # consumer's code while this generator is suspended.
        if deadline is None:
            return await awaitable
        return await asyncio.wait_for(awaitable, timeout=max(deadline - loop.time(), 0))

    async with handle:
        # A command that reads stdin gets EOF instead of waiting for input that can't
        # come. (Closing fails if the process has already exited.)
        with contextlib.suppress(Exception):
            await before_deadline(handle.close_stdin())
        chunks = decode_chunks(handle.output())
        try:
            while (chunk := await before_deadline(anext(chunks, None))) is not None:
                yield OutputEvent(process_id=process_id, data=chunk, stream="combined")
            exit_code = await before_deadline(handle.wait())
        except TimeoutError:
            await handle.kill(grace=1.0)
            yield ProcessErrorEvent(
                process_id=process_id,
                error=f"Command timed out after {effective_timeout} seconds",
                error_type="TimeoutError",
                exit_code=1,
            )
            return
        except Exception as e:  # noqa: BLE001
            yield ProcessErrorEvent.failed(e, process_id=process_id)
            return
        finally:
            await chunks.aclose()
    if exit_code == 0:
        yield ProcessCompletedEvent(process_id=process_id, exit_code=exit_code)
    else:
        yield ProcessErrorEvent(
            process_id=process_id,
            error=f"Command exited with code {exit_code}",
            error_type="CommandError",
            exit_code=exit_code,
        )


async def decode_chunks(chunks: AsyncIterator[bytes]) -> AsyncGenerator[str]:
    """Decode a byte stream into text chunks, one per input chunk, keeping line breaks.

    UTF-8 is decoded incrementally: the bytes of a character split across two input
    chunks are held back until it is complete; invalid bytes become U+FFFD. Empty
    results are skipped, so no chunk is empty.
    """
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    async for chunk in chunks:
        if text := decoder.decode(chunk):
            yield text
    if tail := decoder.decode(b"", final=True):
        yield tail
