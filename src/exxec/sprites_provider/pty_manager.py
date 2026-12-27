"""Sprites PTY manager using WebSocket-based TTY execution.

This module provides PTY support for Sprites cloud VM environments
using the Sprites SDK's WebSocket command execution with TTY mode.
"""

import asyncio
import contextlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from exxec.pty_manager import BasePtyManager, PtyInfo, PtySize


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from typing import BinaryIO

    from sprites import Sprite


class _PtyOutputSink:
    """File-like writer passed as `Cmd.stdout` to receive live TTY output bytes."""

    def __init__(self, buffer: list[bytes], event: asyncio.Event) -> None:
        self._buffer = buffer
        self._event = event
        self.ws_cmd: Any = None

    def write(self, data: bytes) -> int:
        if data:
            self._buffer.append(bytes(data))
            self._event.set()
            if self.ws_cmd is not None:
                self.ws_cmd._stdout_buffer.clear()
        return len(data)


@dataclass
class SpritesPtySession:
    """Tracks a Sprites PTY session."""

    info: PtyInfo
    sprite: Sprite
    ws_cmd: Any = None  # WSCommand instance
    _output_buffer: list[bytes] = field(default_factory=list)
    _output_event: asyncio.Event = field(default_factory=asyncio.Event)
    _write_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _reader_task: asyncio.Task[None] | None = None


class SpritesPtyManager(BasePtyManager):
    """PTY manager for Sprites cloud VM execution.

    Uses Sprites' WebSocket command execution with TTY mode for
    interactive terminal sessions in cloud VMs.
    """

    def __init__(self, sprite: Sprite) -> None:
        """Initialize the Sprites PTY manager.

        Args:
            sprite: An active Sprite instance
        """
        super().__init__()
        self._sprite = sprite
        self._sprites_sessions: dict[str, SpritesPtySession] = {}

    async def _read_loop(self, session: SpritesPtySession) -> None:
        """Background task to wait for command completion and wake readers."""
        try:
            ws_cmd = session.ws_cmd
            if ws_cmd is None:
                return
            await ws_cmd.wait()
        except Exception:  # noqa: BLE001
            pass
        finally:
            session.info.status = "exited"
            session._output_event.set()

    async def create(
        self,
        size: PtySize | None = None,
        command: str | None = None,
        args: list[str] | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> PtyInfo:
        """Create a new PTY session in the Sprites VM.

        Args:
            size: Initial terminal size (defaults to 24x80)
            command: Shell command (defaults to /bin/bash)
            args: Arguments for the command
            cwd: Working directory
            env: Environment variables

        Returns:
            PtyInfo with session details
        """
        from sprites.exec import Cmd
        from sprites.websocket import WSCommand

        size = size or PtySize()
        command = command or "/bin/bash"
        args = args or []
        pty_id = self._generate_id()

        # Build the full command args list
        full_args = [command, *args]

        # Capture raw terminal bytes via Cmd.stdout (text frames are control JSON)
        output_buffer: list[bytes] = []
        output_event = asyncio.Event()
        sink = _PtyOutputSink(output_buffer, output_event)

        # Create a Cmd with TTY mode
        cmd = Cmd(
            sprite=self._sprite,
            args=full_args,
            cwd=cwd,
            env=env,
            stdout=cast("BinaryIO", sink),
            tty=True,
            tty_rows=size.rows,
            tty_cols=size.cols,
        )

        # Create WSCommand and start it
        ws_cmd = WSCommand(cmd)
        sink.ws_cmd = ws_cmd
        await ws_cmd.start()

        info = PtyInfo(
            id=pty_id,
            pid=0,  # Sprites doesn't expose the actual PID
            command=command,
            args=args,
            cwd=cwd or "/",
            size=size,
            status="running",
        )

        session = SpritesPtySession(
            info=info,
            sprite=self._sprite,
            ws_cmd=ws_cmd,
            _output_buffer=output_buffer,
            _output_event=output_event,
        )
        self._sessions[pty_id] = info
        self._sprites_sessions[pty_id] = session

        # Start background reader to detect completion
        session._reader_task = asyncio.create_task(self._read_loop(session))

        return info

    async def resize(self, pty_id: str, size: PtySize) -> None:
        """Resize a PTY session.

        Args:
            pty_id: The PTY session ID
            size: New terminal size

        Raises:
            KeyError: If PTY session not found
        """
        session = self._sprites_sessions.get(pty_id)
        if not session:
            msg = f"PTY session {pty_id} not found"
            raise KeyError(msg)

        if session.ws_cmd:
            await session.ws_cmd.resize(cols=size.cols, rows=size.rows)
        session.info.size = size

    async def write(self, pty_id: str, data: bytes) -> None:
        """Write data to a PTY's stdin.

        Args:
            pty_id: The PTY session ID
            data: Data to write

        Raises:
            KeyError: If PTY session not found
        """
        session = self._sprites_sessions.get(pty_id)
        if not session:
            msg = f"PTY session {pty_id} not found"
            raise KeyError(msg)

        if session.ws_cmd:
            # The SDK (since 0.9) splits large writes into several messages.
            async with session._write_lock:
                await session.ws_cmd._write_stdin(data)

    async def read(self, pty_id: str, size: int = 4096) -> bytes:
        """Read data from a PTY's output buffer.

        Args:
            pty_id: The PTY session ID
            size: Maximum bytes to read

        Returns:
            Output data from the PTY

        Raises:
            KeyError: If PTY session not found
        """
        session = self._sprites_sessions.get(pty_id)
        if not session:
            msg = f"PTY session {pty_id} not found"
            raise KeyError(msg)

        if not session._output_buffer:
            try:
                await asyncio.wait_for(session._output_event.wait(), timeout=0.1)
            except TimeoutError:
                return b""

        if session._output_buffer:
            data = b"".join(session._output_buffer)
            session._output_buffer.clear()
            session._output_event.clear()
            if rest := data[size:]:
                session._output_buffer.append(rest)
            return data[:size]

        return b""

    async def stream(self, pty_id: str) -> AsyncIterator[bytes]:
        """Stream output from a PTY session.

        Args:
            pty_id: The PTY session ID

        Yields:
            Chunks of output data as they become available

        Raises:
            KeyError: If PTY session not found
        """
        session = self._sprites_sessions.get(pty_id)
        if not session:
            msg = f"PTY session {pty_id} not found"
            raise KeyError(msg)

        while True:
            # Checked first: what arrived before the program ended is still delivered
            running = session.info.status == "running"
            session._output_event.clear()
            if session._output_buffer:
                data = b"".join(session._output_buffer)
                session._output_buffer.clear()
                yield data
            elif not running:
                return
            else:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(session._output_event.wait(), timeout=0.5)

    async def kill(self, pty_id: str) -> bool:
        """Kill a PTY session.

        Args:
            pty_id: The PTY session ID

        Returns:
            True if killed successfully, False if not found
        """
        session = self._sprites_sessions.pop(pty_id, None)
        if not session:
            return False
        self._sessions.pop(pty_id, None)

        try:
            if session._reader_task and not session._reader_task.done():
                session._reader_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await session._reader_task
        except Exception:  # noqa: BLE001
            pass

        try:
            if session.ws_cmd:
                await session.ws_cmd.close()
        except Exception:  # noqa: BLE001
            pass

        session.info.status = "exited"
        return True

    async def get_info(self, pty_id: str) -> PtyInfo | None:
        """Get information about a PTY session."""
        return self._sessions.get(pty_id)
