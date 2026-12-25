"""Process handle for SSH execution via asyncssh.

Each spawned process is its own SSH session channel:

- PTY processes request a terminal (`term_type` / `term_size`); resizes are sent as
  SSH window-change requests.
- Pipe processes redirect stderr into stdout on the channel.
- Signals are sent as SSH signal requests (supported by OpenSSH >= 7.9). Because
  servers may refuse them (e.g. OpenSSH root logins or forced commands), the remote
  shell records its PID in a pidfile so `send_signal()` can fall back to `kill` over
  a second session. For KILL, the channel is also closed and `wait_closed()` is
  bounded so callers never hang if the server keeps the channel open.
"""

import asyncio
import contextlib
import shlex
import time
from typing import TYPE_CHECKING, Any
import uuid

from exxec.process_handle import ProcessHandle, ProcessHandleError, signal_exit_code


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from asyncssh import SSHClientConnection, SSHClientProcess

    from exxec.process_handle import SignalName
    from exxec.pty_manager import PtySize


READ_CHUNK_SIZE = 65536
EOT = b"\x04"
_PIDFILE_WAIT_SECONDS = 1.0
_SIGNAL_CHECK_SECONDS = 0.05
_FORCE_CLOSE_WAIT_SECONDS = 0.5
_HELPER_TIMEOUT = 5.0

CONNECTION_LOST_EXIT_CODE = 255
"""Exit code when the channel closed without an exit status (ssh(1) convention)."""


class SshProcessHandle(ProcessHandle):
    """A process running in an SSH session channel."""

    def __init__(
        self,
        process: SSHClientProcess[Any],
        size: PtySize | None,
        *,
        connection: SSHClientConnection | None = None,
        pidfile: str | None = None,
    ) -> None:
        """Wrap a started asyncssh client process.

        Args:
            process: Process created with `encoding=None` (bytes I/O)
            size: Terminal size when a PTY was requested
            connection: SSH connection used for pidfile-based signal fallback and cleanup
            pidfile: Path on the remote host holding the process PID
        """
        super().__init__(pid=None, pty=size)
        self._process = process
        self._connection = connection
        self._pidfile = pidfile
        self._started_at = time.monotonic()
        self._force_closed = False
        self._force_closed_event = asyncio.Event()
        self._stdin_closed = False

    @classmethod
    async def start(
        cls,
        connection: SSHClientConnection,
        command_line: str,
        *,
        size: PtySize | None,
    ) -> SshProcessHandle:
        """Open a session channel running `command_line`.

        Args:
            connection: Established SSH connection
            command_line: Full POSIX shell command line (cwd/env already applied)
            size: Request a PTY of this size, None for pipes

        Returns:
            Handle for the started process
        """
        import asyncssh

        pidfile = f"/tmp/.exxec-{uuid.uuid4().hex}.pid"
        wrapped = f"echo $$ > {shlex.quote(pidfile)}; {command_line}"
        if size is not None:
            process = await connection.create_process(
                wrapped,
                term_type="xterm-256color",
                term_size=(size.cols, size.rows),
                encoding=None,
            )
        else:
            process = await connection.create_process(
                wrapped,
                stderr=asyncssh.STDOUT,
                encoding=None,
            )
        return cls(process, size, connection=connection, pidfile=pidfile)

    async def _iter_output(self) -> AsyncIterator[bytes]:
        while chunk := await self._process.stdout.read(READ_CHUNK_SIZE):
            yield chunk

    async def write(self, data: bytes) -> None:
        if self._stdin_closed or self._force_closed:
            msg = "stdin is closed"
            raise ProcessHandleError(msg)
        self._process.stdin.write(data)
        await self._process.stdin.drain()

    async def close_stdin(self) -> None:
        if self.is_pty:
            await self.write(EOT)
            return
        if not self._force_closed and not self._stdin_closed:
            self._stdin_closed = True
            with contextlib.suppress(BrokenPipeError, OSError):
                self._process.stdin.write_eof()

    async def _has_exited(self) -> bool:
        return (
            self._returncode is not None
            or self._process.exit_status is not None
            or self._process.exit_signal is not None
        )

    async def _exited_within(self, seconds: float) -> bool:
        if await self._has_exited():
            return True
        try:
            await asyncio.wait_for(self._process.wait_closed(), timeout=seconds)
        except TimeoutError:
            return await self._has_exited()
        else:
            return True

    async def _run_helper(self, command: str) -> str:
        """Run a short helper command on the SSH connection and return its stdout."""
        if self._connection is None:
            return ""
        import asyncssh

        result = await asyncio.wait_for(
            self._connection.run(command, stdin=asyncssh.DEVNULL, errors="replace"),
            timeout=_HELPER_TIMEOUT,
        )
        stdout = result.stdout
        return stdout.decode(errors="replace") if isinstance(stdout, bytes) else (stdout or "")

    async def _read_pid(self) -> int | None:
        if self.pid is not None:
            return self.pid
        if self._connection is None or self._pidfile is None:
            return None
        deadline = self._started_at + _PIDFILE_WAIT_SECONDS
        cmd = f"cat {shlex.quote(self._pidfile)} 2>/dev/null"
        while True:
            with contextlib.suppress(Exception):
                content = (await self._run_helper(cmd)).strip()
                if content.isdigit():
                    self.pid = int(content)
                    return self.pid
            if time.monotonic() >= deadline or await self._has_exited():
                return None
            await asyncio.sleep(0.05)

    async def _signal_via_pidfile(self, sig: SignalName) -> None:
        """Send a signal via a helper SSH session using the recorded PID."""
        pid = await self._read_pid()
        if pid is None:
            return
        # Signal the process group first; if the remote shell is not a process group
        # leader (e.g. non-PTY OpenSSH sessions), signal the PID and its descendants.
        awk_descendants = (
            '\'{c[$2]=c[$2]" "$1} END{q[1]=r;h=1;t=1;'
            'while(h<=t){p=q[h++];print p;n=split(c[p],a," ");'
            'for(i=1;i<=n;i++)if(a[i]!="")q[++t]=a[i]}}\''
        )
        script = (
            f"kill -s {sig} -- -{pid} 2>/dev/null || {{"
            f" pids=$(ps -eo pid=,ppid= 2>/dev/null | awk -v r={pid} {awk_descendants});"
            f" kill -s {sig} ${{pids:-{pid}}} 2>/dev/null; }}; true"
        )
        with contextlib.suppress(Exception):
            await self._run_helper(script)

    async def send_signal(self, sig: SignalName) -> None:
        if self._returncode is not None or self._force_closed:
            return
        with contextlib.suppress(OSError):
            self._process.send_signal(sig)
        if not await self._exited_within(_SIGNAL_CHECK_SECONDS):
            await self._signal_via_pidfile(sig)
        if sig == "KILL":
            # Not every server honours signal requests or permits a helper kill;
            # closing the channel hangs up PTY sessions and unblocks wait().
            self._force_closed = True
            self._process.close()
            self._force_closed_event.set()

    async def _wait(self) -> int:
        wait_task = asyncio.create_task(self._process.wait_closed())
        force_task = asyncio.create_task(self._force_closed_event.wait())
        try:
            done, _ = await asyncio.wait(
                {wait_task, force_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if force_task in done and wait_task not in done:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(
                        asyncio.shield(wait_task), timeout=_FORCE_CLOSE_WAIT_SECONDS
                    )
        finally:
            for task in (wait_task, force_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(wait_task, force_task, return_exceptions=True)

        # asyncssh reports exit_status -1 for signal deaths, so check the signal first.
        if self._process.exit_signal is not None:
            name, _core_dumped, _msg, _lang = self._process.exit_signal
            return signal_exit_code(name)
        status = self._process.exit_status
        if status is not None and status >= 0:
            return int(status)
        if self._force_closed:
            return signal_exit_code("KILL")
        return CONNECTION_LOST_EXIT_CODE

    async def _resize(self, size: PtySize) -> None:
        self._process.change_terminal_size(size.cols, size.rows)

    async def _release(self) -> None:
        self._process.close()
        with contextlib.suppress(TimeoutError, Exception):
            await asyncio.wait_for(self._process.wait_closed(), timeout=_FORCE_CLOSE_WAIT_SECONDS)
        if self._pidfile is not None:
            with contextlib.suppress(Exception):
                await self._run_helper(f"rm -f {shlex.quote(self._pidfile)}")
