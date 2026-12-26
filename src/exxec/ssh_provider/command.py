"""Commands over SSH that end with their time limit or when the call is cancelled."""

import asyncio
import contextlib
import re
import shlex
from typing import TYPE_CHECKING
import uuid

from exxec.command_line import KILL_AFTER, TIMEOUT_EXIT_CODE
from exxec.ssh_provider.process_handle import READ_CHUNK_SIZE, SshProcessHandle


if TYPE_CHECKING:
    from asyncssh import SSHClientConnection, SSHCompletedProcess, SSHReader

    from exxec.ssh_provider.sessions import SshSessions


_REMOTE_MARGIN = 10
"""Seconds after the limit until the server ends the command itself, without us."""
_PID_WAIT = 1.0
_CLOSE_WAIT = 0.5
_CANCEL_WAIT = 10.0

_START_SCRIPT = """\
echo "$0$$" >&2
command -v timeout >/dev/null 2>&1 && exec timeout -k "$1" "$2" sh -c "$3"
exec sh -c "$3"
"""
"""Reports the process id, then runs the command.

`timeout` (which macOS doesn't have) is for the case that the connection is lost. It also
puts the command in a process group of its own, with the reported id.
"""

_MAX_BEFORE_REPORT = 1_000_000
"""Bytes in which the report is looked for (a login shell may print something before)."""

_running: set[asyncio.Task[SSHCompletedProcess]] = set()


class CommandLine:
    """A command line that reports its process id on stderr, so that it can be ended."""

    def __init__(self, command: str, timeout: float | None) -> None:
        """Prepare a command.

        Args:
            command: Shell command line
            timeout: Limit in seconds, None for no limit
        """
        self.timeout = timeout
        self._marker = f"__exxec_{uuid.uuid4().hex}_"
        self._report = re.compile(rf"{self._marker}(\d+)\n".encode())
        if timeout is None:  # in the login shell itself
            report = shlex.join(["sh", "-c", 'echo "$0$PPID" >&2', self._marker])
            self.text = f"{report}; {command}"
        else:
            limits = [str(KILL_AFTER), f"{timeout + _REMOTE_MARGIN:g}"]
            argv = ["sh", "-c", _START_SCRIPT, self._marker, *limits, command]
            self.text = f"exec {shlex.join(argv)}"

    def find_pid(self, output: bytes | bytearray) -> int | None:
        """The process id, once it's in the output."""
        return int(match[1]) if (match := self._report.search(output)) else None

    def decode(self, output: bytes | bytearray) -> str:
        """Output as text, without the report."""
        return self._report.sub(b"", output).decode(errors="replace")


async def run_command(
    connection: SSHClientConnection | SshSessions, line: str, command: CommandLine
) -> SSHCompletedProcess:
    """Run a command, and end it with all it has started at its limit or on cancellation.

    Args:
        connection: SSH connection
        line: What to run on the server, contains `command.text`
        command: The command

    Returns:
        The result with text as output. At the limit, the output is what came until then,
        `returncode` is 124 and `exit_status` None.
    """
    stop = asyncio.Event()
    task = asyncio.ensure_future(_run(connection, line, command, stop))
    _running.add(task)
    task.add_done_callback(_running.discard)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        stop.set()
        await asyncio.wait({task}, timeout=_CANCEL_WAIT)
        if task.done() and not task.cancelled():
            task.exception()  # nobody else looks at it
        raise


async def _run(
    connection: SSHClientConnection | SshSessions,
    line: str,
    command: CommandLine,
    stop: asyncio.Event,
) -> SSHCompletedProcess:
    import asyncssh

    process = await connection.create_process(line, stdin=asyncssh.DEVNULL, encoding=None)
    handle = SshProcessHandle(process, None, connection=connection)
    started = asyncio.Event()
    stdout, stderr = bytearray(), bytearray()

    async def read(stream: SSHReader[bytes], output: bytearray) -> None:
        with contextlib.suppress(asyncssh.Error, OSError):  # the exit status tells
            while chunk := await stream.read(READ_CHUNK_SIZE):
                output += chunk
                # Some servers send stderr as stdout, so either can have the report
                if not started.is_set() and len(output) < _MAX_BEFORE_REPORT:
                    handle.pid = command.find_pid(output)
                    if handle.pid is not None:
                        started.set()

    async def read_all() -> None:
        reads = (read(process.stdout, stdout), read(process.stderr, stderr))
        await asyncio.gather(*reads, process.wait_closed())

    finished = asyncio.ensure_future(read_all())
    stopped = asyncio.ensure_future(stop.wait())
    await asyncio.wait(
        {finished, stopped}, timeout=command.timeout, return_when=asyncio.FIRST_COMPLETED
    )
    stopped.cancel()
    ended_here = not finished.done()
    if ended_here:
        await _end(handle, started, finished)
    return asyncssh.SSHCompletedProcess(
        env=None,
        command=line,
        subsystem=None,
        exit_status=None if ended_here else process.exit_status,
        exit_signal=None if ended_here else process.exit_signal,
        returncode=TIMEOUT_EXIT_CODE if ended_here else process.returncode,
        stdout=command.decode(stdout),
        stderr=command.decode(stderr),
    )


async def _end(
    handle: SshProcessHandle, started: asyncio.Event, finished: asyncio.Future[None]
) -> None:
    """End the command and what it has started, also if only that is left."""
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(started.wait(), timeout=_PID_WAIT)
    await handle.signal_group("TERM")
    done, _ = await asyncio.wait({finished}, timeout=KILL_AFTER)
    if not done:
        await handle.signal_group("KILL")
        await asyncio.wait({finished}, timeout=_CLOSE_WAIT)
    handle.force_close()
    finished.cancel()
    await asyncio.wait({finished})
