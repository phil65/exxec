"""Process handle for SSH execution via asyncssh.

Each spawned process is its own SSH session channel:

- PTY processes request a terminal (`term_type` / `term_size`); resizes are sent as
  SSH window-change requests.
- Pipe processes redirect stderr into stdout on the channel.
- The remote shell records its PID in a pidfile, and `send_signal()` runs `kill` over a
  second session. Servers may refuse SSH signal requests without an answer (e.g. OpenSSH
  for root logins or forced commands), so these are only used if that `kill` fails. Never
  both: many programs break off their cleanup at a second signal.
- For KILL, the channel is also closed and `wait_closed()` is bounded so callers never
  hang if the server keeps the channel open.
"""

import asyncio
import contextlib
import shlex
import time
from typing import TYPE_CHECKING, Any
import uuid

from exxec.process_handle import (
    DEFAULT_KILL_GRACE,
    ProcessHandle,
    ProcessHandleError,
    signal_exit_code,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from asyncssh import SSHClientConnection, SSHClientProcess

    from exxec.process_handle import SignalName
    from exxec.pty_manager import PtySize
    from exxec.ssh_provider.sessions import SshSessions


READ_CHUNK_SIZE = 65536
EOT = b"\x04"
_PIDFILE_WAIT_SECONDS = 1.0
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
        connection: SSHClientConnection | SshSessions | None = None,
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
        connection: SSHClientConnection | SshSessions,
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
        # `$PPID` of a `sh`: the login shell may not know `$$` (fish)
        record_pid = shlex.join(["sh", "-c", 'echo $PPID > "$0"', pidfile])
        wrapped = f"{record_pid} 2>/dev/null; {command_line}"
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

    def _exit_reported(self) -> bool:
        """Whether the server has reported the exit.

        That isn't the end of the channel: what the command left running may keep it open.
        """
        return self._process.exit_status is not None or self._process.exit_signal is not None

    async def kill(self, *, grace: float = DEFAULT_KILL_GRACE, signal: SignalName = "TERM") -> int:
        """Terminate the process, see `ProcessHandle.kill()`."""
        if self._returncode is None and self._exit_reported():
            # Nothing left to signal, but `wait()` would wait for the channel's end
            self.force_close()
        return await super().kill(grace=grace, signal=signal)

    def force_close(self) -> None:
        """Close the channel, whatever the server says."""
        self._force_closed = True
        self._process.close()
        self._force_closed_event.set()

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
            if time.monotonic() >= deadline or self._exit_reported():
                return None
            await asyncio.sleep(0.05)

    async def _signal_via_pidfile(self, sig: SignalName) -> bool:
        """Send a signal via a helper SSH session using the recorded PID.

        Returns:
            Whether a process got the signal
        """
        pid = await self._read_pid()
        if pid is None:
            return False
        # Signal the process group first; if the remote shell is not a process group
        # leader (e.g. non-PTY OpenSSH sessions), signal the PID and its descendants.
        awk_descendants = (
            '\'{c[$2]=c[$2]" "$1} END{q[1]=r;h=1;t=1;'
            'while(h<=t){p=q[h++];print p;n=split(c[p],a," ");'
            'for(i=1;i<=n;i++)if(a[i]!="")q[++t]=a[i]}}\''
        )
        script = (
            f"kill -s {sig} -- -{pid} 2>/dev/null && echo sent || {{"
            f" pids=$(ps -eo pid=,ppid= 2>/dev/null | awk -v r={pid} {awk_descendants});"
            f" for p in ${{pids:-{pid}}}; do kill -s {sig} $p 2>/dev/null && echo sent; done; }}"
        )
        try:
            return "sent" in await self._run_helper(shlex.join(["sh", "-c", script]))
        except Exception:  # noqa: BLE001
            return False

    async def signal_group(self, sig: SignalName) -> None:
        """Send a signal to the process and what it has started, also if it has exited."""
        if not await self._signal_via_pidfile(sig) and not self._exit_reported():
            with contextlib.suppress(OSError):
                self._process.send_signal(sig)

    async def send_signal(self, sig: SignalName) -> None:
        if self._returncode is not None or self._force_closed:
            return
        if not self._exit_reported():
            await self.signal_group(sig)
        if sig == "KILL":
            # Not every server honours signal requests or permits a helper kill;
            # closing the channel hangs up PTY sessions and unblocks wait().
            self.force_close()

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
