"""Daytona execution environment that runs code in remote sandboxes (daytona SDK 2.x)."""

import asyncio
import contextlib
from datetime import UTC, datetime, timedelta
import math
import shlex
import time
from typing import TYPE_CHECKING, Literal, Self

from exxec.base import ExecutionEnvironment
from exxec.events import OutputEvent, ProcessCompletedEvent, ProcessErrorEvent, ProcessStartedEvent
from exxec.log import get_logger
from exxec.models import ExecutionResult
from exxec.parse_output import (
    get_script_path,
    parse_output,
    strip_result_line,
    wrap_python_code,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from contextlib import AbstractAsyncContextManager
    from types import TracebackType

    from asyncssh import SSHClientConnection
    from daytona import AsyncDaytona
    from daytona.v2 import (
        AsyncProcessHandle,
        AsyncSandbox,
        LifecyclePolicyOptions,
        ProcessResult,
        SandboxAccessToken,
        WaitResult,
    )
    from upathtools.filesystems import DaytonaFS

    from exxec.events import ExecutionEvent
    from exxec.models import ServerInfo
    from exxec.process_handle import ProcessHandle
    from exxec.pty_manager import PtySize


logger = get_logger(__name__)

SSH_TOKEN_REFRESH_MARGIN = timedelta(seconds=60)
"""Mint a fresh SSH access token when the held one expires within this margin."""

STREAM_RESUME_ATTEMPTS = 3
"""How often `stream_command()` resumes a process log stream that was cut short."""

_SHELL_EXIT_TIMED_OUT = 124
"""Exit code reported for a command stopped by its time limit (as `timeout(1)` does)."""


class DaytonaExecutionEnvironment(ExecutionEnvironment):
    """Executes code in a Daytona sandbox (Daytona Cloud, daytona SDK 2.x)."""

    supports_spawn = True
    supports_pty = True

    def __init__(
        self,
        lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
        dependencies: list[str] | None = None,
        api_key: str | None = None,
        region: str | None = None,
        image: str | None = None,
        registry_image: str | None = None,
        timeout: float = 300.0,
        keep_alive: bool = False,
        cwd: str | None = None,
        env_vars: dict[str, str] | None = None,
        inherit_env: bool = False,
        default_command_timeout: float | None = None,
        ssh_known_hosts: str | None = None,
    ) -> None:
        """Initialize Daytona environment.

        The daytona SDK 2.x always talks to Daytona Cloud (`DAYTONA_V2_API_URL` selects
        a regional endpoint); a custom API URL needs the 0.x SDK, which is not supported.

        Args:
            lifespan_handler: Async context manager for tool server (optional)
            dependencies: Python packages to install with pip after the sandbox started
            api_key: API key (the SDK reads DAYTONA_API_KEY or DAYTONA_JWT_TOKEN if None)
            region: Region to create the sandbox in (project / organization default if None)
            image: Registered Daytona image name or `img_...` id (see
                `images.pull()` in the SDK); None boots the platform default image
            registry_image: Container registry image (e.g. `python:3.13-slim`) imported
                for this sandbox instead of a registered image; excludes `image`
            timeout: Sandbox lifetime in seconds (its lifecycle policy timeout) and the
                execution time limit of `execute()`
            keep_alive: Keep the sandbox after the environment exits (it still ends
                when its lifetime runs out)
            cwd: Working directory for commands and processes
            env_vars: Environment variables to set for all executions
            inherit_env: If True, inherit environment variables from os.environ
            default_command_timeout: Default timeout for command execution in seconds
            ssh_known_hosts: known_hosts file used to verify Daytona's SSH gateway for
                `spawn()`. None disables host key verification: the gateway
                authenticates with a short-lived token scoped to this sandbox's SSH
                access.
        """
        if image is not None and registry_image is not None:
            msg = "Pass either image or registry_image, not both"
            raise ValueError(msg)
        super().__init__(
            lifespan_handler=lifespan_handler,
            dependencies=dependencies,
            cwd=cwd,
            env_vars=env_vars,
            inherit_env=inherit_env,
            default_command_timeout=default_command_timeout,
        )
        self.api_key = api_key
        self.region = region
        self.image = image
        self.registry_image = registry_image
        self.timeout = timeout
        self.keep_alive = keep_alive
        self._client: AsyncDaytona | None = None
        self._sandbox: AsyncSandbox | None = None
        self._failed_sandbox_id: str | None = None
        # Daytona sandboxes created by `create()` run Linux containers
        self._os_type = "Linux"
        self.ssh_known_hosts = ssh_known_hosts
        self._ssh: SSHClientConnection | None = None
        self._ssh_token: SandboxAccessToken | None = None
        self._ssh_lock = asyncio.Lock()

    @property
    def sandbox_id(self) -> str | None:
        """Daytona sandbox ID, or None before the sandbox is created."""
        return self._sandbox.id if self._sandbox is not None else None

    @property
    def sandbox(self) -> AsyncSandbox:
        """Return the initialized sandbox."""
        assert self._sandbox is not None, "Sandbox not initialized"
        return self._sandbox

    async def __aenter__(self) -> Self:
        """Create the Daytona client and sandbox, then install dependencies."""
        from daytona import AsyncDaytona, DaytonaConfig
        from daytona.v2 import SandboxTerminalStateError

        await super().__aenter__()
        async with self._cleanup_on_error():
            # Without an explicit key the SDK reads DAYTONA_API_KEY / DAYTONA_JWT_TOKEN.
            config = DaytonaConfig(api_key=self.api_key) if self.api_key else None
            self._client = AsyncDaytona(config)
            client = self._client.v2
            lifecycle: LifecyclePolicyOptions = {"timeout_seconds": max(1, math.ceil(self.timeout))}
            try:
                if self.registry_image is not None:
                    from daytona.v2 import ImageBuilder

                    builder = ImageBuilder.from_registry(self.registry_image)
                    self._sandbox = await client.create_from_build(
                        builder, region=self.region, lifecycle_policy=lifecycle
                    )
                else:
                    self._sandbox = await client.create(
                        self.image, region=self.region, lifecycle_policy=lifecycle
                    )
            except SandboxTerminalStateError as e:
                # Raised by SDK >= 2.15 instead of returning a handle: the failed sandbox
                # may still exist, so remember it for the cleanup in __aexit__.
                if e.state != "destroyed":
                    self._failed_sandbox_id = e.sandbox_id
                raise
            # create() returns the handle even when its wait ended before `started`.
            if self.sandbox.state != "started":
                await self.sandbox.wait(until="started", timeout=self.timeout)
            if self.dependencies:
                cmd = shlex.join(["python3", "-m", "pip", "install", *self.dependencies])
                result = await self.sandbox.process.run(cmd)
                if result.exit_code != 0:
                    msg = f"Failed to install dependencies: {cmd}\n{result.output}"
                    raise RuntimeError(msg)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Close SSH access, delete the sandbox (unless kept alive) and the API client."""
        try:
            # Base cleanup first: it terminates spawned processes, which need the connection.
            await super().__aexit__(exc_type, exc_val, exc_tb)
        finally:
            try:
                await self._close_ssh()
            except Exception:
                logger.warning("Failed to close Daytona SSH connection", exc_info=True)
            if self._sandbox is not None:
                sandbox, self._sandbox = self._sandbox, None
                if not self.keep_alive:
                    try:
                        await sandbox.delete()
                    except Exception:
                        logger.warning("Failed to delete Daytona sandbox", exc_info=True)
            if self._client is not None:
                client, self._client = self._client, None
                failed_id, self._failed_sandbox_id = self._failed_sandbox_id, None
                if failed_id is not None and not self.keep_alive:
                    try:
                        await client.v2.delete(failed_id)
                    except Exception:
                        logger.warning("Failed to delete Daytona sandbox", exc_info=True)
                try:
                    await client.close()
                except Exception:
                    logger.warning("Failed to close Daytona client", exc_info=True)

    async def _ssh_connection(self) -> SSHClientConnection:
        """Return the SSH connection to the sandbox, creating access on first use."""
        import asyncssh

        async with self._ssh_lock:
            if self._ssh is not None and not self._ssh.is_closed():
                return self._ssh
            token = self._ssh_token
            if token is None or token.expires_at - datetime.now(UTC) < SSH_TOKEN_REFRESH_MARGIN:
                token = await self.sandbox.create_access_token(operations=["ssh"])
                self._ssh_token = token
            if self.sandbox.ssh_gateway_host is None:
                # Only a detail read reports the gateway (a create handle may lack it).
                await self.sandbox.refresh_data()
            host = self.sandbox.ssh_gateway_host
            if host is None:
                msg = f"Daytona reported no SSH gateway for sandbox {self.sandbox.id}"
                raise RuntimeError(msg)
            self._ssh = await asyncssh.connect(
                host,
                port=self.sandbox.ssh_gateway_port or 22,
                username=f"{self.sandbox.id}#{token.access_token}",
                known_hosts=self.ssh_known_hosts,
            )
            return self._ssh

    async def _close_ssh(self) -> None:
        # SDK 2.x tokens cannot be revoked: they expire on their own.
        self._ssh_token = None
        if self._ssh is not None:
            self._ssh.close()
            with contextlib.suppress(Exception):
                await self._ssh.wait_closed()
            self._ssh = None

    async def spawn(
        self,
        command: str,
        args: list[str] | None = None,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        pty: PtySize | None = None,
    ) -> ProcessHandle:
        """Start a process in the sandbox over Daytona's SSH gateway.

        The SSH connection (and its access token) is created on first use and shared
        by all spawned processes; each process gets its own session channel.

        Args:
            command: Program (with `args`) or shell command line (without)
            args: Program arguments; the program replaces the shell via `exec`
            cwd: Working directory (defaults to the environment's, else the user's home)
            env: Additional environment variables, merged over `env_vars`
            pty: Request a pseudo-terminal of this size

        Returns:
            Handle to the running process
        """
        from exxec.command_line import build_spawn_command_line
        from exxec.ssh_provider.process_handle import SshProcessHandle

        connection = await self._ssh_connection()
        merged_env = {**self.env_vars, **(env or {})} or None
        command_line = build_spawn_command_line(command, args, cwd or self.cwd, merged_env)
        return await SshProcessHandle.start(connection, command_line, size=pty)

    async def get_domain(self, port: int) -> str:
        """Return the preview URL of a sandbox port (exposed privately if needed)."""
        link = await self.sandbox.ports.preview_link(port)
        return link.url

    def get_fs(self) -> DaytonaFS:
        """Return a DaytonaFS on this sandbox (async API; the sandbox stays ours)."""
        from upathtools.filesystems import DaytonaFS

        return DaytonaFS(sandbox=self.sandbox, asynchronous=True)

    async def set_file_content(self, path: str, content: str | bytes) -> None:
        """Write a file in the sandbox."""
        if isinstance(content, str):
            content = content.encode()
        await self.sandbox.fs.write_bytes(path, content)

    async def get_file_content(self, path: str) -> bytes:
        """Read a file from the sandbox."""
        return await self.sandbox.fs.read_bytes(path)

    async def execute(self, code: str) -> ExecutionResult:
        """Execute code in the Daytona sandbox."""
        start_time = time.time()
        wrapped_code = wrap_python_code(code)
        script_path = get_script_path("python")
        uploaded = False
        try:
            await self.sandbox.fs.write_bytes(script_path, wrapped_code.encode("utf-8"))
            uploaded = True
            response = await self.sandbox.process.run(
                argv=["python3", script_path],
                cwd=self.cwd,
                env=self.get_env(),
                execution_timeout=self.timeout,
            )
            if response.exit_code == 0:
                result, error_info = parse_output(response.stdout)
                stdout = strip_result_line(response.stdout)
                if error_info is None:
                    return ExecutionResult(
                        result=result,
                        duration=time.time() - start_time,
                        success=True,
                        stdout=stdout,
                        stderr=response.stderr,
                        exit_code=0,
                    )
                return ExecutionResult(
                    result=None,
                    duration=time.time() - start_time,
                    success=False,
                    error=error_info.get("error", "Unknown error"),
                    error_type=error_info.get("type", "ExecutionError"),
                    stdout=stdout,
                    stderr=response.stderr,
                    exit_code=0,
                )
            return ExecutionResult(
                result=None,
                duration=time.time() - start_time,
                success=False,
                error=_failure_message(response),
                error_type=_failure_type(response),
                stdout=response.stdout,
                stderr=response.stderr,
                exit_code=response.exit_code,
            )
        except Exception as e:  # noqa: BLE001
            return ExecutionResult.failed(e, start_time)
        finally:
            if uploaded:
                with contextlib.suppress(Exception):
                    await self.sandbox.fs.remove(script_path)

    async def execute_command(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> ExecutionResult:
        """Execute a terminal command in the Daytona sandbox."""
        start_time = time.time()
        effective_timeout = timeout if timeout is not None else self.default_command_timeout
        try:
            response = await self.sandbox.process.run(
                command,
                cwd=self.cwd,
                env=self.get_env(),
                execution_timeout=effective_timeout,
            )
            success = response.exit_code == 0
            return ExecutionResult(
                result=response.stdout if success else None,
                duration=time.time() - start_time,
                success=success,
                error=_failure_message(response) if not success else None,
                error_type=_failure_type(response) if not success else None,
                exit_code=response.exit_code,
                stdout=response.stdout,
                stderr=response.stderr,
            )
        except Exception as e:  # noqa: BLE001
            return ExecutionResult.failed(e, start_time)

    async def stream_code(self, code: str) -> AsyncIterator[ExecutionEvent]:
        """Execute code and stream events in the Daytona sandbox."""
        process_id = f"daytona_{id(self.sandbox)}"
        yield ProcessStartedEvent(process_id=process_id, command=f"execute({len(code)} chars)")

        try:
            result = await self.execute(code)

            if result.stdout:
                yield OutputEvent(process_id=process_id, data=result.stdout, stream="stdout")
            if result.stderr:
                yield OutputEvent(process_id=process_id, data=result.stderr, stream="stderr")

            if result.success:
                yield ProcessCompletedEvent(process_id=process_id, exit_code=result.exit_code or 0)
            else:
                yield ProcessErrorEvent(
                    process_id=process_id,
                    error=result.error or "Unknown error",
                    error_type=result.error_type or "ExecutionError",
                    exit_code=result.exit_code,
                )

        except Exception as e:  # noqa: BLE001
            yield ProcessErrorEvent.failed(e, process_id=process_id)

    async def stream_command(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> AsyncIterator[ExecutionEvent]:
        """Run a command and stream its output from the process log, chunk by chunk.

        The time limit is enforced by the sandbox (it kills the process tree); closing
        the stream early kills the process.
        """
        effective_timeout = timeout if timeout is not None else self.default_command_timeout
        try:
            handle = await self.sandbox.process.start(
                command,
                cwd=self.cwd,
                env=self.get_env(),
                execution_timeout=effective_timeout,
            )
        except Exception as e:  # noqa: BLE001
            process_id = f"daytona_cmd_{id(self)}"
            yield ProcessStartedEvent(process_id=process_id, command=command)
            yield ProcessErrorEvent.failed(e, process_id=process_id)
            return
        process_id = handle.id
        yield ProcessStartedEvent(process_id=process_id, command=command)
        finished = False
        try:
            async for channel, chunk in _stream_chunks(handle):
                yield OutputEvent(process_id=process_id, data=chunk, stream=channel)
            end = await handle.wait()
            finished = True
        except Exception as e:  # noqa: BLE001
            yield ProcessErrorEvent.failed(e, process_id=process_id)
            return
        finally:
            if not finished:
                with contextlib.suppress(Exception):
                    await asyncio.shield(handle.kill(signal="KILL"))
        if end.reason == "timed_out":
            yield ProcessErrorEvent(
                process_id=process_id,
                error=f"Command timed out after {effective_timeout} seconds",
                error_type="TimeoutError",
                exit_code=_SHELL_EXIT_TIMED_OUT,
            )
        elif end.exit_code == 0:
            yield ProcessCompletedEvent(process_id=process_id, exit_code=0)
        else:
            yield ProcessErrorEvent(
                process_id=process_id,
                error=_end_message(end),
                error_type="CommandError",
                exit_code=end.exit_code,
            )


async def _stream_chunks(
    handle: AsyncProcessHandle,
) -> AsyncIterator[tuple[Literal["stdout", "stderr"], str]]:
    """Follow a process log and yield `(channel, data)` per non-empty log frame.

    Frames are passed on as they are (raw chunks, line breaks kept). A stream cut
    short is resumed from its last cursor (up to `STREAM_RESUME_ATTEMPTS` times).
    PTY output counts as stdout.
    """
    cursor: str | None = None
    attempts = 0
    while True:
        try:
            async for event in handle.stream_logs(cursor=cursor):
                cursor = event.cursor
                if event.type != "log":
                    continue
                channel: Literal["stdout", "stderr"] = (
                    "stderr" if event.frame.channel == "stderr" else "stdout"
                )
                if event.frame.data:
                    yield channel, event.frame.data
            break
        except ConnectionError:
            attempts += 1
            if attempts > STREAM_RESUME_ATTEMPTS:
                raise


def _failure_type(response: ProcessResult) -> str:
    return "TimeoutError" if response.reason == "timed_out" else "CommandError"


def _failure_message(response: ProcessResult) -> str:
    return response.stderr or response.output or _end_message(response)


def _end_message(end: WaitResult) -> str:
    if end.reason == "timed_out":
        return "Command timed out"
    if end.signal is not None:
        return f"Command was killed by signal {end.signal}"
    if end.exit_code is not None:
        return f"Command exited with code {end.exit_code}"
    return f"Command ended without an exit code ({end.raw_reason or end.reason})"


if __name__ == "__main__":

    async def _main() -> None:
        async with DaytonaExecutionEnvironment() as sandbox:
            async for event in sandbox.stream_command("echo 'Hello, Daytona!'"):
                print(event)

    asyncio.run(_main())
