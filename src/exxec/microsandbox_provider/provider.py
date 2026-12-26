"""Microsandbox execution environment that runs code in lightweight sandboxes."""

import asyncio
import contextlib
import shlex
import time
from typing import TYPE_CHECKING, Self
import uuid

from exxec.base import ExecutionEnvironment
from exxec.command_line import (
    TIMEOUT_EXIT_CODE,
    build_remote_command_line,
    hit_timeout,
    with_timeout,
)
from exxec.events import OutputEvent, ProcessCompletedEvent, ProcessErrorEvent, ProcessStartedEvent
from exxec.exceptions import NotInitializedError
from exxec.log import get_logger
from exxec.models import ExecutionResult
from exxec.parse_output import (
    TYPESCRIPT_COMMAND,
    get_script_path,
    npm_install_command,
    parse_output,
    strip_result_line,
    wrap_code,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from contextlib import AbstractAsyncContextManager
    from types import TracebackType

    from microsandbox import Sandbox
    from upathtools.filesystems import MicrosandboxFS

    from exxec.events import ExecutionEvent
    from exxec.models import Language, ServerInfo
    from exxec.process_handle import ProcessHandle
    from exxec.pty_manager import PtySize


logger = get_logger(__name__)


def _inject_env_vars_to_code(env_vars: dict[str, str], code: str) -> str:
    """Inject environment variables into Python code."""
    if not env_vars:
        return code
    # Prepend os.environ updates
    env_setup = "import os\n"
    for key, value in env_vars.items():
        env_setup += f"os.environ[{key!r}] = {value!r}\n"
    return env_setup + code


def _get_execution_command(language: Language, script_path: str) -> tuple[str, list[str]]:
    """Get interpreter executable and arguments for the language."""
    match language:
        case "python":
            return "python", [script_path]
        case "javascript":
            return "node", [script_path]
        case "typescript":
            return TYPESCRIPT_COMMAND[0], [*TYPESCRIPT_COMMAND[1:], script_path]
        case _:
            return "python", [script_path]


DEFAULT_IMAGES: dict[str, str] = {
    "python": "python:3.13-slim",
    "javascript": "node:22-slim",
    "typescript": "node:22-slim",
}
"""OCI images used when no image is configured, by language."""


class MicrosandboxExecutionEnvironment(ExecutionEnvironment):
    """Executes code in a Microsandbox microVM."""

    supports_spawn = True
    supports_pty = True

    def __init__(
        self,
        lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
        dependencies: list[str] | None = None,
        namespace: str = "exxec",
        api_key: str | None = None,
        memory: int = 512,
        cpus: int = 1,
        timeout: float = 180.0,
        language: Language = "python",
        image: str | None = None,
        cwd: str | None = None,
        env_vars: dict[str, str] | None = None,
        inherit_env: bool = False,
        default_command_timeout: float | None = None,
    ) -> None:
        """Initialize Microsandbox environment.

        Args:
            lifespan_handler: Async context manager for tool server (optional)
            dependencies: List of packages to install via pip / npm
            namespace: Prefix for the sandbox name (a unique suffix is appended)
            api_key: Key for the Microsandbox cloud (SDK 0.8 or newer). If None, the SDK
                decides: local, or the cloud with MSB_BACKEND=remote and MSB_API_KEY
            memory: Memory limit in MiB
            cpus: Number of virtual CPUs
            timeout: Sandbox lifetime in seconds, also the limit for the start. The
                sandbox is stopped then, even if it is in use
            language: Programming language to use
            image: OCI image (defaults to a slim image for the language)
            cwd: Working directory in the sandbox
            env_vars: Environment variables for all processes in the sandbox
            inherit_env: If True, inherit environment variables from os.environ
            default_command_timeout: Default timeout for command execution in seconds
        """
        super().__init__(
            lifespan_handler=lifespan_handler,
            dependencies=dependencies,
            cwd=cwd,
            env_vars=env_vars,
            inherit_env=inherit_env,
            default_command_timeout=default_command_timeout,
        )
        self.namespace = namespace
        self.api_key = api_key
        self.memory = memory
        self.cpus = cpus
        self.timeout = timeout
        self.language = language
        self.image = image
        self.sandbox: Sandbox | None = None
        self._sandbox_name: str | None = None
        # Microsandbox runs Linux containers
        self._os_type = "Linux"

    @property
    def sandbox_id(self) -> str | None:
        """Microsandbox name, or None before the sandbox is created."""
        # Not `sandbox.name`: awaitable before SDK 0.8
        return self._sandbox_name if self.sandbox is not None else None

    def _ensure_initialized(self) -> Sandbox:
        """Validate that the environment is properly initialized.

        Returns:
            The sandbox instance.

        Raises:
            NotInitializedError: If environment not entered via async context manager.
        """
        if self.sandbox is None:
            raise NotInitializedError("Microsandbox")
        return self.sandbox

    async def __aenter__(self) -> Self:
        """Setup Microsandbox environment."""
        # Start tool server via base class
        from microsandbox import Sandbox

        await super().__aenter__()
        async with self._cleanup_on_error():
            self._sandbox_name = f"{self.namespace}-{uuid.uuid4().hex[:12]}"
            if self.api_key:
                # Since SDK 0.8: local sandboxes work with older ones too
                from microsandbox import RemoteContext

                target = Sandbox.ctx(RemoteContext(api_key=self.api_key))
            else:
                target = Sandbox
            self.sandbox = await asyncio.wait_for(
                target.create(
                    self._sandbox_name,
                    image=self.image or DEFAULT_IMAGES.get(self.language, DEFAULT_IMAGES["python"]),
                    memory=self.memory,
                    cpus=self.cpus,
                    workdir=self.cwd,
                    # Only the configured variables: the host environment is meaningless in the VM.
                    env=self.env_vars or None,
                    ephemeral=True,
                    max_duration=self.timeout,
                ),
                timeout=self.timeout,
            )
            if self.dependencies:
                if self.language == "python":
                    cmd = shlex.join(["pip", "install", *self.dependencies])
                else:
                    cmd = npm_install_command(self.dependencies)
                install_result = await self.sandbox.shell(cmd)
                if install_result.exit_code != 0:
                    output = install_result.stderr_text or install_result.stdout_text or ""
                    logger.warning("%s failed: %s", cmd, output)

        return self

    async def _close_sandbox(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Stop the sandbox."""
        if self.sandbox is not None:
            sandbox, self.sandbox = self.sandbox, None
            try:
                await sandbox.stop()
            except Exception:
                logger.warning("Failed to stop Microsandbox", exc_info=True)

    async def spawn(
        self,
        command: str,
        args: list[str] | None = None,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        pty: PtySize | None = None,
    ) -> ProcessHandle:
        """Start a process in the microVM via `exec_stream()`.

        Args:
            command: Program (with `args`) or shell command line (without)
            args: Program arguments, passed without shell interpretation
            cwd: Working directory (defaults to the sandbox workdir)
            env: Additional environment variables (sandbox-wide `env_vars` apply too)
            pty: Allocate a TTY of this size

        Returns:
            Handle to the running process
        """
        from exxec.microsandbox_provider.process_handle import MicrosandboxProcessHandle

        sandbox = self._ensure_initialized()
        argv = [command, *args] if args else ["sh", "-c", command]
        return await MicrosandboxProcessHandle.start(
            sandbox, argv, cwd=cwd or self.cwd, env=env or None, size=pty
        )

    def get_fs(self) -> MicrosandboxFS:
        """Return a MicrosandboxFS instance for the sandbox."""
        from upathtools.filesystems import MicrosandboxFS

        sandbox = self._ensure_initialized()
        return MicrosandboxFS(sandbox=sandbox)

    async def execute(self, code: str) -> ExecutionResult:
        """Execute code in the Microsandbox environment."""
        sandbox = self._ensure_initialized()
        start_time = time.time()
        script_path = get_script_path(self.language)
        written = False
        try:
            wrapped_code = wrap_code(code, language=self.language)
            # Inject environment variables into the outer wrapper for Python
            if self.language == "python":
                wrapped_code = _inject_env_vars_to_code(self.get_env() or {}, wrapped_code)
            await sandbox.fs.write(script_path, wrapped_code.encode("utf-8"))
            written = True
            cmd, args = _get_execution_command(self.language, script_path)
            execution = await sandbox.exec(cmd, args, cwd=self.cwd, env=self.get_env() or None)
            stdout = execution.stdout_text
            stderr = execution.stderr_text
            execution_result, error_info = parse_output(stdout, execution.exit_code)
            stdout = strip_result_line(stdout)
            if execution.success and error_info is None:
                return ExecutionResult(
                    result=execution_result,
                    duration=time.time() - start_time,
                    success=True,
                    exit_code=execution.exit_code,
                    stdout=stdout,
                    stderr=stderr,
                )

            return ExecutionResult(
                result=None,
                duration=time.time() - start_time,
                success=False,
                exit_code=execution.exit_code,
                error=error_info.get("error", stderr or "Code execution failed")
                if error_info
                else (stderr or "Code execution failed"),
                error_type=error_info.get("type", "ExecutionError")
                if error_info
                else "ExecutionError",
                stdout=stdout,
                stderr=stderr,
            )

        except Exception as e:  # noqa: BLE001
            return ExecutionResult.failed(e, start_time)
        finally:
            if written:
                with contextlib.suppress(Exception):
                    await sandbox.fs.remove(script_path)

    async def execute_command(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> ExecutionResult:
        """Execute a terminal command in the Microsandbox environment."""
        sandbox = self._ensure_initialized()
        effective_timeout = timeout if timeout is not None else self.default_command_timeout
        # Export environment variables, limit the whole line if a timeout is set
        full_command = build_remote_command_line(
            with_timeout(command, effective_timeout), None, self.get_env() or None
        )
        start_time = time.time()
        try:
            execution = await sandbox.shell(full_command)
            stdout = execution.stdout_text
            stderr = execution.stderr_text
            if hit_timeout(execution.exit_code, effective_timeout, time.time() - start_time):
                return ExecutionResult(
                    result=None,
                    duration=time.time() - start_time,
                    success=False,
                    error=f"Command timed out after {effective_timeout} seconds",
                    error_type="TimeoutError",
                    exit_code=TIMEOUT_EXIT_CODE,
                    stdout=stdout,
                    stderr=stderr,
                )
            success = execution.success
            return ExecutionResult(
                result=stdout if success else None,
                duration=time.time() - start_time,
                success=success,
                error=stderr if not success else None,
                error_type="CommandError" if not success else None,
                exit_code=execution.exit_code,
                stdout=stdout,
                stderr=stderr,
            )

        except Exception as e:  # noqa: BLE001
            return ExecutionResult.failed(e, start_time)

    async def stream_code(self, code: str) -> AsyncIterator[ExecutionEvent]:
        """Execute code and emit combined events (no real-time streaming)."""
        process_id = f"microsandbox_{id(self.sandbox)}"
        yield ProcessStartedEvent(process_id=process_id, command=f"execute({len(code)} chars)")

        try:
            result = await self.execute(code)  # Emit output as single combined event
            if result.stdout:
                yield OutputEvent(process_id=process_id, data=result.stdout, stream="combined")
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
        """Execute a shell command and stream its output in real time (raw chunks)."""
        from exxec.spawn_stream import stream_command_via_spawn

        async for event in stream_command_via_spawn(
            self,
            command,
            timeout=timeout,
            process_id=f"microsandbox_cmd_{id(self.sandbox)}",
        ):
            yield event
