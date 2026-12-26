"""SSH execution environment that runs code on remote machines."""

import asyncio
import contextlib
from contextlib import AsyncExitStack
import posixpath
import re
import shlex
import time
from typing import TYPE_CHECKING, Any, Protocol, Self
import uuid

from exxec.base import ExecutionEnvironment
from exxec.command_line import (
    TIMEOUT_EXIT_CODE,
    build_remote_command_line,
)
from exxec.events import OutputEvent, ProcessCompletedEvent, ProcessErrorEvent, ProcessStartedEvent
from exxec.exceptions import NotInitializedError
from exxec.log import get_logger
from exxec.models import ExecutionResult
from exxec.parse_output import (
    TYPESCRIPT_COMMAND,
    hides_result_line,
    parse_output,
    strip_result_line,
    wrap_code,
    wrap_command,
)
from exxec.process_handle import DEFAULT_KILL_GRACE
from exxec.ssh_provider.process_handle import CONNECTION_LOST_EXIT_CODE


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from contextlib import AbstractAsyncContextManager
    from types import TracebackType

    from asyncssh import SSHClientConnection, SSHCompletedProcess
    from asyncssh.misc import _ACMWrapper
    from upathtools.filesystems.base.wrapper import WrapperFileSystem

    from exxec.events import ExecutionEvent
    from exxec.models import Language, ServerInfo
    from exxec.process_handle import ProcessHandle
    from exxec.pty_manager import PtySize
    from exxec.ssh_provider.sessions import SshSessions


logger = get_logger(__name__)

PROCESS_CLEANUP_TIMEOUT = DEFAULT_KILL_GRACE + 2.0
"""Seconds the background processes get to end when the environment closes."""


def _interruption(
    result: SSHCompletedProcess, what: str, limit: float | None
) -> tuple[str, str, int] | None:
    """Error, error type and exit code if a command didn't end by itself."""
    if result.returncode is None:
        return "SSH connection lost", "ConnectionError", CONNECTION_LOST_EXIT_CODE
    if result.returncode == TIMEOUT_EXIT_CODE and result.exit_status is None:
        return f"{what} timed out after {limit} seconds", "TimeoutError", TIMEOUT_EXIT_CODE
    return None


class _AsyncClosable(Protocol):
    async def close(self) -> None: ...


class SshExecutionEnvironment(ExecutionEnvironment):
    """Executes code on remote machines via SSH using asyncssh."""

    supports_spawn = True
    supports_pty = True

    def __init__(
        self,
        host: str,
        username: str,
        lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
        dependencies: list[str] | None = None,
        password: str | None = None,
        private_key_path: str | None = None,
        port: int = 22,
        default_command_timeout: float | None = 60.0,
        language: Language = "python",
        cwd: str | None = None,
        env_vars: dict[str, str] | None = None,
        inherit_env: bool = False,
        **ssh_kwargs: Any,
    ) -> None:
        """Initialize SSH environment.

        Args:
            host: Remote host to connect to
            username: SSH username
            password: SSH password (if not using key auth)
            dependencies: List of dependencies to install
            lifespan_handler: lifespan handler during execution
            private_key_path: Path to SSH private key file
            port: SSH port
            default_command_timeout: Default timeout for command execution in seconds.
                If None, commands run without timeout unless explicitly specified.
            language: Programming language to use
            cwd: Remote working directory, relative to the home directory or absolute. It is
                created if needed (temporary directory if None).
            env_vars: Environment variables to set for all executions
            inherit_env: If True, inherit environment variables from os.environ
            **ssh_kwargs: Additional arguments passed to asyncssh.connect()
        """
        super().__init__(
            lifespan_handler=lifespan_handler,
            dependencies=dependencies,
            cwd=cwd,
            env_vars=env_vars,
            inherit_env=inherit_env,
            default_command_timeout=default_command_timeout,
        )
        self.host = host
        self.username = username
        self.password = password
        self.private_key_path = private_key_path
        self.port = port
        self.language = language
        self.ssh_kwargs = ssh_kwargs

        self._connection_cm: _ACMWrapper[SSHClientConnection] | None = None
        self.connection: SSHClientConnection | None = None
        self._sessions: SshSessions | None = None
        self._remote_work_dir: str | None = None
        self._fs: WrapperFileSystem | None = None
        # The SFTP filesystem uses its own connection; tracked to close it on exit.
        self._sftp_pool: _AsyncClosable | None = None
        self._sftp_stack: AsyncExitStack | None = None

    def _ensure_connected(self) -> SSHClientConnection:
        """Validate that SSH connection is established.

        Returns:
            The SSH connection.

        Raises:
            NotInitializedError: If not connected via async context manager.
        """
        if self.connection is None:
            raise NotInitializedError("SSH")
        return self.connection

    def _open_sessions(self) -> SshSessions:
        """Where processes are started: on `connection`, and others if it is full."""
        import asyncssh

        from exxec.ssh_provider.sessions import SshSessions

        connection = self._ensure_connected()
        if self._sessions is None:
            self._sessions = SshSessions(
                connection, lambda: asyncssh.connect(**self.connect_kwargs)
            )
        return self._sessions

    def _prepend_env_vars(self, command: str) -> str:
        """Prepend (shell-quoted) environment variable exports to a command line."""
        return build_remote_command_line(command, None, self.get_env() or None)

    async def run(self, command: str, *, input: str | None = None) -> SSHCompletedProcess:  # noqa: A002
        """Run a command line on the remote machine with login shell.

        Args:
            command: Shell command line
            input: Data for the command's stdin (empty by default)
        """
        import asyncssh

        sessions = self._open_sessions()
        command = self._prepend_env_vars(command)
        # Output that isn't valid UTF-8 (binary files, Latin-1 text) must not fail the call,
        # and without input the command reads EOF instead of waiting (`input` wins).
        return await sessions.run(
            wrap_command(command), input=input, stdin=asyncssh.DEVNULL, errors="replace"
        )

    async def __aenter__(self) -> Self:
        """Establish SSH connection and set up remote environment."""
        import asyncssh

        # Build connection arguments
        self.connect_kwargs: dict[str, Any] = {
            "host": self.host,
            "port": self.port,
            "username": self.username,
            **self.ssh_kwargs,
        }
        # Add authentication
        if self.private_key_path:
            self.connect_kwargs["client_keys"] = [self.private_key_path]
        elif self.password:
            self.connect_kwargs["password"] = self.password
        # Create and enter the asyncssh connection context manager
        self._connection_cm = asyncssh.connect(**self.connect_kwargs)
        self.connection = await self._connection_cm.__aenter__()
        async with self._cleanup_on_error():
            await self._set_up()
        return self

    async def _set_up(self) -> None:
        # Base setup (tool server, OS detection) runs commands, so it needs the connection.
        await super().__aenter__()
        # Set up remote working directory
        if self.cwd:
            self._remote_work_dir = await self._create_work_dir(self.cwd)
        else:
            # Create temporary directory
            result = await self.run("mktemp -d")
            if result.returncode != 0:
                stderr = (
                    result.stderr.decode() if isinstance(result.stderr, bytes) else result.stderr
                )
                msg = f"Failed to create remote temp directory: {stderr}"
                raise RuntimeError(msg)
            assert result.stdout
            stdout = result.stdout.decode() if isinstance(result.stdout, bytes) else result.stdout
            self._remote_work_dir = stdout.strip()

        await self._verify_tools()
        if self.dependencies:  # Install dependencies if specified
            await self._install_dependencies()
        # Create filesystem with proper event loop
        self._fs = await self._create_fs()

    async def _create_work_dir(self, cwd: str) -> str:
        """Create the working directory if needed and return its absolute path.

        Args:
            cwd: Directory, relative to the user's home directory; may start with `~`

        Raises:
            RuntimeError: If it can't be created or entered
        """
        home, separator, rest = cwd.partition("/")
        # `~` and `~user` only mean something to the shell outside of quotes
        if re.fullmatch(r"~[\w.-]*", home):
            directory = home + separator + (shlex.quote(rest) if rest else "")
        else:  # `./`: a name can look like an option, or be found through CDPATH
            directory = shlex.quote(cwd if cwd.startswith("/") else f"./{cwd}")
        result = await self.run(f"mkdir -p {directory} && cd {directory} && pwd")
        if result.returncode != 0:
            msg = f"Failed to use the remote directory {cwd}: {result.stderr}"
            raise RuntimeError(msg)
        # A login shell may print something first
        return str(result.stdout).splitlines()[-1]

    @property
    def _work_dir_arg(self) -> str:
        """The remote working directory, quoted for a shell command line."""
        return shlex.quote(self._remote_work_dir or ".")

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """End the background processes, then the connection, then the tool server."""
        try:
            await self._end_processes()
        finally:
            await super().__aexit__(exc_type, exc_val, exc_tb)

    async def _end_processes(self) -> None:
        """Kill the background processes, but don't wait for them forever.

        Some servers don't pass signals on (sshd: root logins, forced commands), and
        killing a process there takes until it ends on its own. Those are given up,
        so that the environment can close.
        """
        from exxec.process_manager import BaseProcessManager

        manager = self._process_manager
        if not isinstance(manager, BaseProcessManager):
            return
        kills = [manager.kill_process(process_id) for process_id in await manager.list_processes()]
        try:
            await asyncio.wait_for(asyncio.gather(*kills), timeout=PROCESS_CLEANUP_TIMEOUT)
        except TimeoutError:
            logger.warning("Some processes on %s could not be ended", self.host)
            self._process_manager = None

    async def _close_sandbox(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Clean up remote environment and close SSH connection."""
        if self.connection and self._connection_cm:
            try:
                # Clean up temporary working directory if we created it
                if not self.cwd and self._remote_work_dir:
                    try:
                        await self.run(f"rm -rf {self._work_dir_arg}")
                    except Exception:
                        logger.warning("Failed to remove remote workdir", exc_info=True)
                    finally:
                        self._remote_work_dir = None
            finally:
                cm, self._connection_cm = self._connection_cm, None
                sessions, self._sessions = self._sessions, None
                self.connection = None
                try:
                    if sessions is not None:
                        await sessions.close()
                    await cm.__aexit__(exc_type, exc_val, exc_tb)
                except Exception:
                    logger.warning("Failed to close SSH connection", exc_info=True)
        try:
            await self._close_fs()
        except Exception:
            logger.warning("Failed to close SSH filesystem", exc_info=True)

    async def _close_fs(self) -> None:
        """Close the SFTP channel pool and the filesystem's own SSH connection."""
        pool, stack = self._sftp_pool, self._sftp_stack
        self._sftp_pool = self._sftp_stack = None
        self._fs = None
        if pool is not None:
            await pool.close()
        if stack is not None:
            # A partially initialized SFTP client may fail on close; mirror sshfs.
            with contextlib.suppress(BrokenPipeError):
                await stack.aclose()

    async def _create_fs(self) -> WrapperFileSystem:
        """Create SSHFileSystem with proper event loop integration."""
        import os

        from fsspec.dircache import DirCache
        from sshfs import SSHFileSystem  # type: ignore[import-untyped]
        from sshfs.pools import SFTPSoftChannelPool  # type: ignore[import-untyped]
        from upathtools.filesystems.base.wrapper import WrapperFileSystem

        # SSH filesystem doesnt work with existing connections, so we hack around it.
        loop = asyncio.get_running_loop()
        # Mirror what `SSHFileSystem.__init__` (and fsspec's base) set up; keep in sync.
        sftp_client_kwargs = {"path_errors": "surrogateescape"}
        fs = SSHFileSystem.__new__(SSHFileSystem)
        fs._loop = loop
        fs._pid = os.getpid()
        fs.asynchronous = True
        fs.batch_size = None
        fs._intrans = False
        fs._transaction = None
        fs.dircache = DirCache()
        fs.active_executors = 0
        fs._path_encoding = "utf-8"
        fs._path_errors = sftp_client_kwargs["path_errors"]
        fs._system = None
        stack = AsyncExitStack()
        fs._stack = stack
        fs._client, fs._pool = await fs._connect(
            self.connect_kwargs["host"],
            SFTPSoftChannelPool,
            max_sftp_channels=8,
            connect_args={k: v for k, v in self.connect_kwargs.items() if k != "host"},
            sftp_client_kwargs=sftp_client_kwargs,
        )
        self._sftp_pool = fs._pool
        self._sftp_stack = stack
        return WrapperFileSystem(fs)

    def get_fs(self) -> WrapperFileSystem:
        """Return a SSHFileSystem instance for the remote machine."""
        if self._fs is None:
            msg = "Filesystem not available. Use 'async with' context manager first."
            raise RuntimeError(msg)
        return self._fs

    def _resolve_path(self, path: str) -> str:
        if path.startswith("~"):
            return path
        # SFTP starts in the home directory, which a relative `cwd` refers to as well
        return posixpath.join(self._remote_work_dir or "", path)

    async def spawn(
        self,
        command: str,
        args: list[str] | None = None,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        pty: PtySize | None = None,
    ) -> ProcessHandle:
        """Start a process on the remote machine in its own SSH session channel.

        Environment variables are exported in the command line (servers usually
        restrict which variables clients may set via SSH env requests).

        Args:
            command: Program (with `args`) or shell command line (without)
            args: Program arguments; the program replaces the shell via `exec`
            cwd: Remote working directory (defaults to the environment's directory)
            env: Additional environment variables, merged over `env_vars`
            pty: Request a pseudo-terminal of this size

        Returns:
            Handle to the running process
        """
        from exxec.command_line import build_spawn_command_line
        from exxec.ssh_provider.process_handle import SshProcessHandle

        sessions = self._open_sessions()
        merged_env = {**self.env_vars, **(env or {})}
        command_line = build_spawn_command_line(
            command, args, cwd or self._remote_work_dir, merged_env or None
        )
        return await SshProcessHandle.start(sessions, command_line, size=pty)

    async def _verify_tools(self) -> None:
        """Verify that required tools are available on the remote machine."""
        if self.language == "python":
            # Require uv to be available - use login shell to load profile
            uv_result = await self.run("which uv")
            if uv_result.returncode != 0:
                msg = "uv not found on remote machine. Please install uv first."
                raise RuntimeError(msg)
        elif self.language in ("javascript", "typescript"):
            node_result = await self.run("which node")
            if node_result.returncode != 0:
                msg = "Node.js not found on remote machine"
                raise RuntimeError(msg)

    async def _install_dependencies(self) -> None:
        """Install dependencies on the remote machine."""
        # For Python, dependencies are handled via uv run --with
        # For JS/TS, we still need to install them in the working directory
        if self.language in ("javascript", "typescript") and self.dependencies:
            cmd = f"npm init -y && {shlex.join(['npm', 'install', *self.dependencies])}"
            result = await self.run_in_working_dir(cmd)
            if result.returncode != 0:
                stderr = (
                    result.stderr.decode() if isinstance(result.stderr, bytes) else result.stderr
                )
                msg = f"Failed to install Node.js dependencies: {stderr}"
                raise RuntimeError(msg)

    async def execute(self, code: str) -> ExecutionResult:
        """Execute code on the remote machine."""
        self._ensure_connected()
        start_time = time.time()
        try:
            if self.language == "python":
                result = await self._execute_python(code)
            elif self.language == "javascript":
                result = await self._execute_javascript(code)
            elif self.language == "typescript":
                result = await self._execute_typescript(code)
            else:
                msg = f"Unsupported language: {self.language}"
                raise ValueError(msg)  # noqa: TRY301

            raw_out, raw_err = result.stdout, result.stderr
            stdout = raw_out.decode() if isinstance(raw_out, bytes) else (raw_out or "")
            stderr = raw_err.decode() if isinstance(raw_err, bytes) else (raw_err or "")
            if interrupted := _interruption(result, "Execution", self.default_command_timeout):
                error, error_type, exit_code = interrupted
                return ExecutionResult(
                    result=None,
                    duration=time.time() - start_time,
                    success=False,
                    error=error,
                    error_type=error_type,
                    exit_code=exit_code,
                    stdout=strip_result_line(stdout),
                    stderr=stderr,
                )
            execution_result, error_info = parse_output(stdout, result.returncode)
            stdout = strip_result_line(stdout)
            if result.returncode == 0 and error_info is None:
                return ExecutionResult(
                    result=execution_result,
                    duration=time.time() - start_time,
                    success=True,
                    exit_code=result.returncode,
                    stdout=stdout,
                    stderr=stderr,
                )

            return ExecutionResult(
                result=None,
                duration=time.time() - start_time,
                success=False,
                error=error_info.get("error", stderr) if error_info else stderr,
                error_type=error_info.get("type", "RemoteExecutionError")
                if error_info
                else "RemoteExecutionError",
                exit_code=result.returncode,
                stdout=stdout,
                stderr=stderr,
            )

        except Exception as e:  # noqa: BLE001
            return ExecutionResult.failed(e, start_time)

    async def run_in_working_dir(
        self,
        cmd: str,
        timeout: float | None = None,
    ) -> SSHCompletedProcess:
        """Run a command in the working directory.

        At the limit, or if the call is cancelled, the command ends with all it has started.

        Args:
            cmd: Command to run
            timeout: Optional timeout in seconds (None means no timeout)

        Returns:
            The result. At the limit, `returncode` is 124 and `exit_status` is None.
        """
        from exxec.ssh_provider.command import CommandLine, run_command

        sessions = self._open_sessions()
        command = CommandLine(cmd, timeout)
        work_dir = self._remote_work_dir or "."
        line = self._prepend_env_vars(build_remote_command_line(command.text, work_dir, None))
        return await run_command(sessions, wrap_command(line), command)

    def _new_script_path(self) -> str:
        """A new script path (no extension): concurrent runs must not share a script."""
        return f"{self._remote_work_dir}/exxec-script-{uuid.uuid4().hex}"

    async def _remove_files(self, *paths: str) -> None:
        try:
            await self.run(shlex.join(["rm", "-f", *paths]))
        except Exception:
            logger.warning("Failed to remove remote scripts %s", paths, exc_info=True)

    async def _execute_python(self, code: str) -> SSHCompletedProcess:
        """Execute Python code using uv run --with for dependencies."""
        self._ensure_connected()
        script_path = f"{self._new_script_path()}.py"
        try:
            await self.write_file(script_path, wrap_code(code, language="python"))
            # Build uv run command with dependencies
            with_args = [arg for dep in self.dependencies for arg in ("--with", dep)]
            cmd = shlex.join(["uv", "run", *with_args, "python", script_path])
            return await self.run_in_working_dir(cmd, timeout=self.default_command_timeout)
        finally:
            await self._remove_files(script_path)

    async def write_file(self, path: str, content: str) -> None:
        """Write content to a file on the remote server (exactly, via stdin)."""
        result = await self.run(f"cat > {shlex.quote(path)}", input=content)
        if result.returncode != 0:
            msg = f"Failed to write {path}: {result.stderr}"
            raise RuntimeError(msg)

    async def _execute_javascript(self, code: str) -> Any:
        """Execute JavaScript code using node."""
        self._ensure_connected()
        script_path = f"{self._new_script_path()}.js"
        try:
            await self.write_file(script_path, wrap_code(code, language="javascript"))
            return await self.run_in_working_dir(
                shlex.join(["node", script_path]), timeout=self.default_command_timeout
            )
        finally:
            await self._remove_files(script_path)

    async def _execute_typescript(self, code: str) -> Any:
        """Execute TypeScript code using tsx."""
        self._ensure_connected()
        script_path = f"{self._new_script_path()}.ts"
        try:
            await self.write_file(script_path, wrap_code(code, language="typescript"))
            cmd = shlex.join([*TYPESCRIPT_COMMAND, script_path])
            return await self.run_in_working_dir(cmd, timeout=self.default_command_timeout)
        finally:
            await self._remove_files(script_path)

    async def execute_command(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> ExecutionResult:
        """Execute a shell command on the remote machine."""
        self._ensure_connected()
        start_time = time.time()
        effective_timeout = timeout if timeout is not None else self.default_command_timeout

        try:
            result = await self.run_in_working_dir(command, timeout=effective_timeout)
            success = result.returncode == 0
            stderr = err.decode() if isinstance(err := result.stderr, bytes) else err
            stdout = out.decode() if isinstance(out := result.stdout, bytes) else out
            duration = time.time() - start_time
            error, error_type, exit_code = _interruption(result, "Command", effective_timeout) or (
                stderr,
                "RemoteCommandError",
                result.returncode,
            )
            return ExecutionResult(
                result=result.stdout if success else None,
                duration=duration,
                success=success,
                error=error if not success else None,
                error_type=error_type if not success else None,
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
            )

        except Exception as e:  # noqa: BLE001
            return ExecutionResult.failed(e, start_time)

    @hides_result_line
    async def stream_code(self, code: str) -> AsyncIterator[ExecutionEvent]:
        """Execute code and stream events over SSH."""
        connection = self._ensure_connected()
        process_id = f"ssh_{id(connection)}"
        yield ProcessStartedEvent(process_id=process_id, command=f"execute({len(code)} chars)")

        try:
            if self.language == "python":
                result = await self._execute_python(code)
            elif self.language == "javascript":
                result = await self._execute_javascript(code)
            elif self.language == "typescript":
                result = await self._execute_typescript(code)
            else:
                msg = f"Unsupported language: {self.language}"
                yield ProcessErrorEvent(process_id=process_id, error=msg, error_type="ValueError")
                return

            stdout = result.stdout.decode() if isinstance(result.stdout, bytes) else result.stdout
            stderr = result.stderr.decode() if isinstance(result.stderr, bytes) else result.stderr

            if stdout:
                yield OutputEvent(process_id=process_id, data=stdout, stream="stdout")
            if stderr:
                yield OutputEvent(process_id=process_id, data=stderr, stream="stderr")

            if result.returncode == 0:
                yield ProcessCompletedEvent(process_id=process_id, exit_code=0)
                return
            error, error_type, exit_code = _interruption(
                result, "Process", self.default_command_timeout
            ) or (
                f"Process exited with code {result.returncode}",
                "ProcessError",
                result.returncode,
            )
            yield ProcessErrorEvent(
                process_id=process_id, error=error, error_type=error_type, exit_code=exit_code
            )

        except Exception as e:  # noqa: BLE001
            yield ProcessErrorEvent.failed(e, process_id=process_id)

    async def stream_command(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> AsyncIterator[ExecutionEvent]:
        """Execute a command (login shell, working dir) and stream its output as produced.

        Args:
            command: Shell command line
            timeout: Total time limit in seconds (defaults to `default_command_timeout`);
                on expiry the process is killed.

        Yields:
            Started, output (raw chunks, stdout and stderr in order, see `OutputEvent`)
            and completed/error events
        """
        from exxec.spawn_stream import stream_command_via_spawn

        connection = self._ensure_connected()
        async for event in stream_command_via_spawn(
            self,
            wrap_command(command),
            timeout=timeout,
            process_id=f"ssh_cmd_{id(connection)}",
            display_command=command,
        ):
            yield event


if __name__ == "__main__":

    async def _main() -> None:
        async with SshExecutionEnvironment("91.99.102.138", "root") as sandbox:
            fs = sandbox.get_fs()
            print(await fs._ls("/"))

    asyncio.run(_main())
