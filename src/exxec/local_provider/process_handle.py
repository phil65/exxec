"""Process handles for local execution.

- `LocalPipeProcessHandle`: asyncio subprocess with piped stdin/stdout
  (stderr merged into stdout), started in its own process group on POSIX.
- `LocalPtyProcessHandle`: process attached to a pseudo-terminal (POSIX only).
  No Python-level fork is involved (forking a multi-threaded process is unsafe):
  asyncio's subprocess machinery starts a minimal isolated Python helper in a new
  session with the terminal's slave side as stdio; the helper makes it the
  controlling terminal (`TIOCSCTTY`) and execs the target program. I/O uses the non-blocking master
  file descriptor with event-loop readiness callbacks, and exit is observed via
  asyncio's child watcher, so no threads are involved at all.
"""

import asyncio
import contextlib
import errno
import os
from pathlib import Path
import struct
import sys
from typing import TYPE_CHECKING

from exxec.process_handle import (
    SIGNAL_NUMBERS,
    ProcessHandle,
    ProcessHandleError,
    normalize_returncode,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from exxec.process_handle import SignalName
    from exxec.pty_manager import PtySize


READ_CHUNK_SIZE = 65536
LEFTOVER_POLL_INTERVAL = 0.02
EXIT_POLL_INTERVAL = 0.05
EOT = b"\x04"

_CTTY_HELPER = """\
import fcntl, os, signal, sys, termios
fcntl.ioctl(0, termios.TIOCSCTTY, 0)
signal.signal(signal.SIGHUP, signal.SIG_DFL)
signal.signal(signal.SIGPIPE, signal.SIG_DFL)
signal.signal(signal.SIGXFSZ, signal.SIG_DFL)
try:
    os.execvp(sys.argv[1], sys.argv[1:])
except OSError as error:
    print(f"{sys.argv[1]}: {error.strerror}", file=sys.stderr)
    sys.exit(127 if isinstance(error, FileNotFoundError) else 126)
"""
"""Run in the child (already a session leader): make stdin's tty the controlling terminal.

Python ignores SIGPIPE and SIGXFSZ at startup, and the host may have ignored SIGHUP
(e.g. under nohup or a background service); ignored signals stay ignored after `exec`,
so all three get their default action back for the target program.
"""


async def wait_for_exit(process: asyncio.subprocess.Process) -> int:
    """Wait for a process to end and return its exit code (negative: a signal).

    On Python 3.14, `process.wait()` also waits for the end of the pipes. That is never
    seen while output is waiting to be read, or a background child has them open.
    """
    if process.returncode is not None:
        return process.returncode
    waiting = asyncio.ensure_future(process.wait())
    try:
        while process.returncode is None:
            done, _ = await asyncio.wait({waiting}, timeout=EXIT_POLL_INTERVAL)
            if done:
                return waiting.result()
        # Normally the end of the output follows at once: let its reader have it first
        await asyncio.wait({waiting}, timeout=EXIT_POLL_INTERVAL)
        return process.returncode
    finally:
        waiting.cancel()


class LocalPipeProcessHandle(ProcessHandle):
    """A local subprocess with piped I/O."""

    def __init__(self, process: asyncio.subprocess.Process) -> None:
        """Wrap a started asyncio subprocess.

        Args:
            process: Process started with stdin=PIPE, stdout=PIPE, stderr=STDOUT
        """
        super().__init__(pid=process.pid, pty=None)
        self._process = process

    @classmethod
    async def start(
        cls,
        argv: list[str] | None,
        command_line: str | None,
        *,
        cwd: str | None,
        env: dict[str, str] | None,
    ) -> LocalPipeProcessHandle:
        """Start a process either from argv (direct exec) or a shell command line.

        Args:
            argv: Program and arguments for direct execution
            command_line: Shell command line, used when argv is None
            cwd: Working directory
            env: Full environment for the child (None inherits)

        Returns:
            Handle for the started process
        """
        new_session = sys.platform != "win32"
        pipe = asyncio.subprocess.PIPE
        if argv is not None:
            process = await asyncio.create_subprocess_exec(
                *argv,
                stdin=pipe,
                stdout=pipe,
                stderr=asyncio.subprocess.STDOUT,
                cwd=cwd,
                env=env,
                start_new_session=new_session,
            )
        else:
            assert command_line is not None
            process = await asyncio.create_subprocess_shell(
                command_line,
                stdin=pipe,
                stdout=pipe,
                stderr=asyncio.subprocess.STDOUT,
                cwd=cwd,
                env=env,
                start_new_session=new_session,
            )
        return cls(process)

    async def _iter_output(self) -> AsyncIterator[bytes]:
        stdout = self._process.stdout
        if stdout is None:
            return
        while chunk := await stdout.read(READ_CHUNK_SIZE):
            yield chunk

    async def write(self, data: bytes) -> None:
        stdin = self._process.stdin
        if stdin is None or stdin.is_closing():
            msg = "stdin is closed"
            raise ProcessHandleError(msg)
        stdin.write(data)
        await stdin.drain()

    async def close_stdin(self) -> None:
        stdin = self._process.stdin
        if stdin is not None and not stdin.is_closing():
            stdin.close()
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                await stdin.wait_closed()

    async def send_signal(self, sig: SignalName) -> None:
        if self._process.returncode is not None:
            return
        if sys.platform == "win32":
            # No process groups or POSIX signals: end the whole tree (the shell and what
            # it started), forcibly, since console programs ignore polite requests.
            await _kill_tree_windows(self._process)
            return
        _signal_group(self._process.pid, SIGNAL_NUMBERS[sig])

    async def _kill_leftovers(self, *, grace: float, signal: SignalName) -> None:
        if sys.platform != "win32":  # taskkill /T already ended the whole tree
            await _kill_group_leftovers(self._process.pid, grace=grace, signal=signal)

    async def _wait(self) -> int:
        return normalize_returncode(await wait_for_exit(self._process))

    async def _has_exited(self) -> bool:
        return self._process.returncode is not None

    async def _resize(self, size: PtySize) -> None:
        msg = "Pipe processes have no terminal"
        raise ProcessHandleError(msg)

    async def _release(self) -> None:
        await self.close_stdin()
        # Unread output would keep the pipe open. But a background child may still use it.
        transport = getattr(self._process, "_transport", None)
        if transport is not None and not _group_alive(self._process.pid):
            transport.close()


class LocalPtyProcessHandle(ProcessHandle):
    """A local process attached to a pseudo-terminal (POSIX only)."""

    def __init__(self, process: asyncio.subprocess.Process, master_fd: int, size: PtySize) -> None:
        """Wrap a started process and the master side of its terminal.

        Args:
            process: Process whose stdio is the terminal's slave side
            master_fd: Master file descriptor (owned by the handle from now on)
            size: Initial terminal size
        """
        super().__init__(pid=process.pid, pty=size)
        self._process = process
        self._fd = master_fd
        os.set_blocking(self._fd, False)
        self._fd_closed = False
        self._pending: set[asyncio.Future[None]] = set()
        # The event loop keeps one writer callback per fd: a second waiting write would
        # replace the first one's. Also keeps the data of two writes from mixing.
        self._write_lock = asyncio.Lock()

    @classmethod
    async def start(
        cls,
        argv: list[str],
        *,
        cwd: str | None,
        env: dict[str, str],
        size: PtySize,
    ) -> LocalPtyProcessHandle:
        """Spawn argv attached to a new pseudo-terminal.

        Args:
            argv: Program and arguments
            cwd: Working directory
            env: Full environment for the child
            size: Initial terminal size

        Returns:
            Handle for the spawned process

        Raises:
            ProcessHandleError: On platforms without PTY support
            FileNotFoundError: If the program doesn't exist
            PermissionError: If the program can't be executed
        """
        if sys.platform == "win32":
            msg = "PTY processes are not supported on Windows"
            raise ProcessHandleError(msg)
        _check_program(argv[0], cwd, env)
        master_fd, slave_fd = os.openpty()
        try:
            _set_window_size(master_fd, size)
            process = await asyncio.create_subprocess_exec(
                # Not the one of a virtual environment, which a sandbox may write to
                getattr(sys, "_base_executable", None) or sys.executable,
                "-I",
                "-S",
                "-c",
                _CTTY_HELPER,
                *argv,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                cwd=cwd,
                env=env,
                # setsid() happens in C before the helper runs, so the process group
                # exists from the start and early signals are not lost.
                start_new_session=True,
            )
        except BaseException:
            os.close(master_fd)
            raise
        finally:
            # The child holds its own copies; the parent only needs the master.
            os.close(slave_fd)
        return cls(process, master_fd, size)

    async def _wait_fd(self, *, writable: bool) -> None:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[None] = loop.create_future()

        def ready() -> None:
            if not future.done():
                future.set_result(None)

        if writable:
            loop.add_writer(self._fd, ready)
        else:
            loop.add_reader(self._fd, ready)
        self._pending.add(future)
        try:
            await future
        finally:
            self._pending.discard(future)
            if not self._fd_closed:
                if writable:
                    loop.remove_writer(self._fd)
                else:
                    loop.remove_reader(self._fd)

    async def _iter_output(self) -> AsyncIterator[bytes]:
        while not self._fd_closed:
            try:
                chunk = os.read(self._fd, READ_CHUNK_SIZE)
            except BlockingIOError:
                await self._wait_fd(writable=False)
                continue
            except OSError as e:
                # Linux reports EIO on the master once all slave fds are closed.
                if e.errno == errno.EIO:
                    return
                raise
            if not chunk:
                return
            yield chunk
            # With steady output there is always something to read: let others run, too
            await asyncio.sleep(0)

    async def write(self, data: bytes) -> None:
        async with self._write_lock:
            if self._fd_closed:
                msg = "Terminal is closed"
                raise ProcessHandleError(msg)
            view = memoryview(data)
            while view:
                try:
                    written = os.write(self._fd, view)
                except BlockingIOError:
                    await self._wait_fd(writable=True)
                    if self._fd_closed:
                        msg = "Terminal is closed"
                        raise ProcessHandleError(msg) from None
                    continue
                view = view[written:]

    async def close_stdin(self) -> None:
        # A terminal has no separate input stream; EOT makes the line
        # discipline deliver EOF to the reading program.
        await self.write(EOT)

    async def send_signal(self, sig: SignalName) -> None:
        if self._process.returncode is not None:
            return
        if sys.platform == "win32":
            msg = "PTY processes are not supported on Windows"
            raise ProcessHandleError(msg)
        # The child is started as a session (and process group) leader.
        _signal_group(self._process.pid, SIGNAL_NUMBERS[sig])

    async def _kill_leftovers(self, *, grace: float, signal: SignalName) -> None:
        await _kill_group_leftovers(self._process.pid, grace=grace, signal=signal)

    async def _wait(self) -> int:
        return normalize_returncode(await self._process.wait())

    async def _has_exited(self) -> bool:
        return self._process.returncode is not None

    async def _resize(self, size: PtySize) -> None:
        # The kernel delivers SIGWINCH to the terminal's foreground process group.
        _set_window_size(self._fd, size)

    async def _release(self) -> None:
        if self._fd_closed:
            return
        loop = asyncio.get_running_loop()
        loop.remove_reader(self._fd)
        loop.remove_writer(self._fd)
        self._fd_closed = True
        # Wake readers/writers waiting on the fd so they observe the closed state.
        for future in self._pending:
            if not future.done():
                future.set_result(None)
        os.close(self._fd)


def _check_program(program: str, cwd: str | None, env: dict[str, str]) -> None:
    """Raise what starting the program without a terminal would raise.

    With a terminal a helper starts it, too late to raise. The search is that of `execvp`
    in the child: its `PATH`, relative to its working directory.
    """
    if os.path.dirname(program):  # noqa: PTH120
        directories = [""]
    else:
        directories = env.get("PATH", os.defpath).split(os.pathsep)
    code = errno.ENOENT
    for directory in directories:
        path = Path(cwd or "", directory, program)
        if path.is_file():
            if os.access(path, os.X_OK):
                return
            code = errno.EACCES
    raise OSError(code, os.strerror(code), program)


async def _kill_tree_windows(process: asyncio.subprocess.Process) -> None:
    """Kill a Windows process and its descendants (``taskkill /T /F``)."""
    try:
        killer = await asyncio.create_subprocess_exec(
            "taskkill",
            "/T",
            "/F",
            "/PID",
            str(process.pid),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await killer.wait()
    except OSError:  # No taskkill: at least the process itself
        pass
    if process.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            process.kill()


def _signal_group(pid: int, signum: int) -> None:
    """Signal the process group led by `pid`, tolerating already-exited processes.

    macOS reports EPERM (not ESRCH) when the group only contains unreaped zombies;
    signalling the leader directly then either succeeds or confirms it is gone.
    """
    if sys.platform == "win32":
        msg = "Process groups are not supported on Windows"
        raise ProcessHandleError(msg)
    try:
        os.killpg(pid, signum)
    except ProcessLookupError:
        return
    except PermissionError:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signum)


_running_members: dict[int, int] = {}
"""A running process of each group last looked at: saves looking at all processes again."""


def _group_alive(pgid: int) -> bool:
    """Whether a process group has members that are running."""
    if sys.platform == "win32":
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        _running_members.pop(pgid, None)
        return False
    except PermissionError:  # macOS: only unreaped zombies left
        return False
    return sys.platform != "linux" or not _all_exited(pgid)


def _all_exited(pgid: int) -> bool:
    """Whether all members of a group have exited and only wait to be reaped (Linux).

    That is up to PID 1 once their parent is gone. In a container it is often a program
    that doesn't do it. False without any members, too: then `/proc` doesn't show them.
    """
    if (pid := _running_members.pop(pgid, None)) is not None and _has_exited(pid, pgid) is False:
        _running_members[pgid] = pid
        return False
    found = False
    for folder in Path("/proc").iterdir():
        if not folder.name.isdecimal():
            continue
        match _has_exited(int(folder.name), pgid):
            case True:
                found = True
            case False:
                _running_members[pgid] = int(folder.name)
                return False
    return found


def _has_exited(pid: int, pgid: int) -> bool | None:
    """Whether a member of a group has exited, None if the process is no member (Linux)."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_bytes()
    except OSError:
        return None
    # pid (name) state ppid pgrp ...: the name can contain anything, also spaces and brackets
    fields = stat.rpartition(b")")[2].split()
    if int(fields[2]) != pgid:
        return None
    # A process whose first thread has ended is shown as a zombie while others are running
    return fields[0] in (b"Z", b"X") and int(fields[17]) <= 1


async def _kill_group_leftovers(pgid: int, *, grace: float, signal: SignalName) -> None:
    """Terminate the members of the (exited) leader's group: `signal`, then SIGKILL.

    The group id stays reserved while the group has members, so it cannot name an
    unrelated process. The members are not our children, so their exit is polled.
    """
    if not _group_alive(pgid):
        return
    _signal_group(pgid, SIGNAL_NUMBERS[signal])
    loop = asyncio.get_running_loop()
    deadline = loop.time() + grace
    while _group_alive(pgid):
        if loop.time() >= deadline:
            _signal_group(pgid, SIGNAL_NUMBERS["KILL"])
            return
        await asyncio.sleep(LEFTOVER_POLL_INTERVAL)


def _set_window_size(fd: int, size: PtySize) -> None:
    if sys.platform == "win32":
        msg = "PTY processes are not supported on Windows"
        raise ProcessHandleError(msg)
    import fcntl
    import termios

    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", size.rows, size.cols, 0, 0))
