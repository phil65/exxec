"""Session channels on more than one SSH connection."""

import asyncio
import contextlib
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from asyncssh import SSHClientConnection, SSHClientProcess, SSHCompletedProcess


class SshSessions:
    """Starts processes on an SSH connection, and on further ones when it is full.

    Servers limit the sessions of a connection (OpenSSH: `MaxSessions`, 10 by default),
    and each running process has one. Offers `create_process()` and `run()` like the
    connection itself.
    """

    def __init__(
        self,
        connection: SSHClientConnection,
        connect: Callable[[], Awaitable[SSHClientConnection]],
    ) -> None:
        """Initialize with a first connection, which stays the caller's.

        Args:
            connection: Connection that is used as long as the server allows it
            connect: Opens another one to the same server
        """
        self.connection = connection
        self._connect = connect
        self._further: list[SSHClientConnection] = []
        self._lock = asyncio.Lock()

    async def create_process(self, *args: Any, **kwargs: Any) -> SSHClientProcess[Any]:
        """Start a process, see `SSHClientConnection.create_process()`."""
        import asyncssh

        index = 0
        while True:
            is_new = False
            if index > len(self._further):
                async with self._lock:
                    if index > len(self._further):  # otherwise another call was faster
                        self._further.append(await self._connect())
                        is_new = True
            connection = [self.connection, *self._further][index]
            try:
                return await connection.create_process(*args, **kwargs)
            except asyncssh.ChannelOpenError:
                if is_new or self.connection.is_closed():
                    raise
            index += 1

    async def run(self, *args: Any, **kwargs: Any) -> SSHCompletedProcess:
        """Run a command to its end, see `SSHClientConnection.run()`."""
        return await (await self.create_process(*args, **kwargs)).wait()

    async def close(self) -> None:
        """Close the further connections."""
        further, self._further = self._further, []
        for connection in further:
            connection.close()
        for connection in further:
            with contextlib.suppress(Exception):
                await connection.wait_closed()
