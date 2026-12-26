"""E2B execution environment that runs code in cloud sandboxes."""

import shlex
import time
from typing import TYPE_CHECKING, Any, Self

from exxec.base import ExecutionEnvironment
from exxec.events import OutputEvent, ProcessCompletedEvent, ProcessErrorEvent, ProcessStartedEvent
from exxec.exceptions import NotInitializedError
from exxec.log import get_logger
from exxec.models import ExecutionResult
from exxec.parse_output import (
    TYPESCRIPT_COMMAND,
    get_script_path,
    hides_result_line,
    npm_install_command,
    parse_output,
    strip_result_line,
    wrap_code,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from contextlib import AbstractAsyncContextManager
    from types import TracebackType

    from e2b import AsyncSandbox, CommandResult
    from upathtools.filesystems import E2BFS

    from exxec.events import ExecutionEvent
    from exxec.models import Language, ServerInfo
    from exxec.process_handle import ProcessHandle
    from exxec.pty_manager import PtySize


logger = get_logger(__name__)


def _get_error_type(e: Exception) -> str:
    error_type = type(e).__name__
    error_message = str(e)
    if error_type == "CommandExitException":
        # Check if it's a syntax error based on the error message
        if "SyntaxError:" in error_message:
            return "SyntaxError"
        if "IndentationError:" in error_message:
            return "IndentationError"
        return "CommandError"
    return error_type


def _limit(timeout: float | None) -> float:
    """E2B command timeout: 0 disables it (the SDK's own default is 60 s)."""
    return 0 if timeout is None else timeout


async def _run(sandbox: AsyncSandbox, command: str, **kwargs: Any) -> CommandResult[str]:
    """`commands.run`, returning a non-zero exit as a result instead of raising.

    E2B raises `CommandExitException` (a `CommandResult` with output and exit code)
    for every non-zero exit of a foreground command.
    """
    from e2b import CommandExitException

    try:
        return await sandbox.commands.run(command, **kwargs)
    except CommandExitException as e:
        return e


def _get_execution_command(language: Language, script_path: str) -> str:
    """Get execution command based on language."""
    match language:
        case "python":
            return f"python {script_path}"
        case "javascript":
            return f"node {script_path}"
        case "typescript":
            return shlex.join([*TYPESCRIPT_COMMAND, script_path])
        case _:
            return f"python {script_path}"


class E2bExecutionEnvironment(ExecutionEnvironment):
    """Executes code in an E2B cloud sandbox."""

    supports_spawn = True
    supports_pty = True

    def __init__(
        self,
        lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
        dependencies: list[str] | None = None,
        template: str | None = None,
        timeout: float = 300.0,
        default_command_timeout: float | None = None,
        keep_alive: bool = False,
        language: Language = "python",
        cwd: str | None = None,
        env_vars: dict[str, str] | None = None,
        inherit_env: bool = False,
    ) -> None:
        """Initialize E2B environment.

        Args:
            lifespan_handler: Async context manager for tool server (optional)
            dependencies: List of packages to install via pip / npm
            template: E2B template name/ID (uses 'base' if None)
            timeout: Sandbox lifetime in seconds (how long the sandbox stays alive)
            default_command_timeout: Default timeout for command execution in seconds.
                If None, commands run without timeout unless explicitly specified.
            keep_alive: Keep sandbox running after execution
            language: Programming language to use
            cwd: Working directory for the sandbox
            env_vars: Environment variables to set for all executions
            inherit_env: If True, inherit environment variables from os.environ
        """
        super().__init__(
            lifespan_handler=lifespan_handler,
            dependencies=dependencies,
            cwd=cwd,
            env_vars=env_vars,
            inherit_env=inherit_env,
            default_command_timeout=default_command_timeout,
        )
        self.template = template
        self.timeout = timeout
        self.keep_alive = keep_alive
        self.language: Language = language
        self.sandbox: AsyncSandbox | None = None
        # E2B sandboxes run Linux
        self._os_type = "Linux"

    @property
    def sandbox_id(self) -> str | None:
        """E2B sandbox ID, or None before the sandbox is created."""
        return self.sandbox.sandbox_id if self.sandbox is not None else None

    def _ensure_initialized(self) -> AsyncSandbox:
        """Ensure async context."""
        if self.sandbox is None:
            raise NotInitializedError("E2B")
        return self.sandbox

    async def __aenter__(self) -> Self:
        """Setup E2B sandbox."""
        from e2b import AsyncSandbox

        await super().__aenter__()
        async with self._cleanup_on_error():
            self.sandbox = await AsyncSandbox.create(
                template=self.template, timeout=int(self.timeout)
            )
            if self.dependencies:  # Install dependencies if specified
                cmd: str | None = None
                match self.language:
                    case "python":
                        cmd = shlex.join(["pip", "install", *self.dependencies])
                    case "javascript" | "typescript":
                        cmd = npm_install_command(self.dependencies)
                if cmd is not None:
                    # As long as the sandbox lives, not the SDK's 60 s
                    install_result = await _run(self.sandbox, cmd, timeout=_limit(None))
                    if install_result.exit_code != 0:
                        output = "\n".join(
                            part for part in (install_result.stdout, install_result.stderr) if part
                        )
                        logger.warning("%s failed: %s", cmd, output)

        return self

    async def _close_sandbox(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Stop the sandbox."""
        if self.sandbox is not None and not self.keep_alive:
            sandbox, self.sandbox = self.sandbox, None
            try:
                await sandbox.kill()
            except Exception:
                logger.warning("Failed to kill E2B sandbox", exc_info=True)

    def get_fs(self) -> E2BFS:
        """Return a E2BFs instance for the sandbox."""
        from upathtools.filesystems import E2BFS

        sandbox = self._ensure_initialized()
        return E2BFS(sandbox_id=sandbox.sandbox_id)

    async def spawn(
        self,
        command: str,
        args: list[str] | None = None,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        pty: PtySize | None = None,
    ) -> ProcessHandle:
        """Start a process in the e2b sandbox.

        Args:
            command: Program (with `args`) or shell command line (without)
            args: Program arguments; the program replaces the shell via `exec`
            cwd: Working directory (defaults to the environment's)
            env: Additional environment variables, merged over `env_vars`
            pty: Allocate a PTY of this size

        Returns:
            Handle to the running process
        """
        from exxec.command_line import build_spawn_command_line
        from exxec.e2b_provider.process_handle import E2BProcessHandle
        from exxec.spawn_pty_manager import DEFAULT_SHELL_COMMAND

        sandbox = self._ensure_initialized()
        merged_env = {**self.env_vars, **(env or {})} or None
        work_dir = cwd or self.cwd
        # The login shell is what e2b's PTY starts anyway: no need to exec another one.
        login_shell = pty is not None and not args and command == DEFAULT_SHELL_COMMAND
        command_line = build_spawn_command_line(command, args, None, None)
        return await E2BProcessHandle.start(
            sandbox,
            command_line,
            cwd=work_dir,
            env=merged_env,
            size=pty,
            login_shell=login_shell,
        )

    async def get_domain(self, port: int) -> str:
        """Return the domain name for the sandbox."""
        sandbox = self._ensure_initialized()
        return sandbox.get_host(port)

    async def execute(self, code: str) -> ExecutionResult:
        """Execute code in the E2B sandbox."""
        sandbox = self._ensure_initialized()
        start_time = time.time()
        try:
            wrapped_code = wrap_code(code, language=self.language)
            script_path = get_script_path(self.language)
            await sandbox.files.write(script_path, wrapped_code)
            command = _get_execution_command(self.language, script_path)
            result = await _run(
                sandbox,
                command,
                cwd=self.cwd,
                envs=self.get_env(),
                timeout=_limit(self.default_command_timeout),
            )
            execution_result, error_info = parse_output(result.stdout, result.exit_code)
            stdout = strip_result_line(result.stdout)
            if result.exit_code == 0 and error_info is None:
                return ExecutionResult(
                    result=execution_result,
                    duration=time.time() - start_time,
                    success=True,
                    exit_code=result.exit_code,
                    stdout=stdout,
                    stderr=result.stderr,
                )

            return ExecutionResult(
                result=None,
                duration=time.time() - start_time,
                success=False,
                exit_code=result.exit_code,
                error=(error_info or {}).get("error", result.stderr or "Command execution failed"),
                error_type=(error_info or {}).get("type", "ExecutionError"),
                stdout=stdout,
                stderr=result.stderr,
            )

        except Exception as e:  # noqa: BLE001
            # Map E2B specific exceptions to our error types
            error_type = _get_error_type(e)
            return ExecutionResult.failed(e, start_time, error_type=error_type)

    async def execute_command(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> ExecutionResult:
        """Execute a terminal command in the E2B sandbox."""
        sandbox = self._ensure_initialized()
        start_time = time.time()
        effective_timeout = timeout if timeout is not None else self.default_command_timeout
        try:
            result = await _run(
                sandbox,
                command,
                cwd=self.cwd,
                envs=self.get_env(),
                timeout=_limit(effective_timeout),
            )
            success = result.exit_code == 0
            return ExecutionResult(
                result=result.stdout if success else None,
                duration=time.time() - start_time,
                success=success,
                error=result.stderr if not success else None,
                error_type="CommandError" if not success else None,
                exit_code=result.exit_code,
                stdout=result.stdout,
                stderr=result.stderr,
            )
        except Exception as e:  # noqa: BLE001
            error_type = _get_error_type(e)
            return ExecutionResult.failed(e, start_time, error_type=error_type)

    @hides_result_line
    async def stream_code(self, code: str) -> AsyncIterator[ExecutionEvent]:
        """Execute code and stream events in the E2B sandbox."""
        sandbox = self._ensure_initialized()
        process_id = f"e2b_{id(sandbox)}"
        # Write code to script file and execute via commands.run
        wrapped_code = wrap_code(code, language=self.language)
        script_path = get_script_path(self.language)
        await sandbox.files.write(script_path, wrapped_code)
        command = _get_execution_command(self.language, script_path)
        yield ProcessStartedEvent(process_id=process_id, command=f"execute({len(code)} chars)")
        try:
            stdout_events: list[OutputEvent] = []
            stderr_events: list[OutputEvent] = []

            def on_stdout(data: str) -> None:
                if data:
                    event = OutputEvent(process_id=process_id, data=data, stream="stdout")
                    stdout_events.append(event)

            def on_stderr(data: str) -> None:
                if data:
                    event = OutputEvent(process_id=process_id, data=data, stream="stderr")
                    stderr_events.append(event)

            result = await _run(
                sandbox,
                command,
                timeout=self.timeout,
                on_stdout=on_stdout,
                on_stderr=on_stderr,
                cwd=self.cwd,
                envs=self.get_env(),
            )

            for event in stdout_events:
                yield event
            for event in stderr_events:
                yield event

            if result.exit_code != 0:
                yield ProcessErrorEvent(
                    process_id=process_id,
                    error=result.stderr or f"Command exited with code {result.exit_code}",
                    error_type="ExecutionError",
                    exit_code=result.exit_code,
                )
            else:
                yield ProcessCompletedEvent(process_id=process_id, exit_code=0)

        except Exception as e:  # noqa: BLE001
            yield ProcessErrorEvent.failed(e, process_id=process_id)

    async def stream_command(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> AsyncIterator[ExecutionEvent]:
        """Execute a terminal command and stream events in the E2B sandbox."""
        sandbox = self._ensure_initialized()
        effective_timeout = timeout if timeout is not None else self.default_command_timeout
        process_id = f"e2b_cmd_{id(sandbox)}"
        yield ProcessStartedEvent(process_id=process_id, command=command)
        try:
            stdout_events = []
            stderr_events = []

            def on_stdout(data: str) -> None:
                if data:
                    event = OutputEvent(process_id=process_id, data=data, stream="stdout")
                    stdout_events.append(event)

            def on_stderr(data: str) -> None:
                if data:
                    event = OutputEvent(process_id=process_id, data=data, stream="stderr")
                    stderr_events.append(event)

            result = await _run(
                sandbox,
                command,
                on_stdout=on_stdout,
                on_stderr=on_stderr,
                cwd=self.cwd,
                envs=self.get_env(),
                timeout=_limit(effective_timeout),
            )

            for event in stdout_events:
                yield event
            for event in stderr_events:
                yield event

            if result.exit_code == 0:
                yield ProcessCompletedEvent(process_id=process_id, exit_code=result.exit_code)
            else:
                yield ProcessErrorEvent(
                    process_id=process_id,
                    error=f"Command exited with code {result.exit_code}",
                    error_type="CommandError",
                    exit_code=result.exit_code,
                )

        except Exception as e:  # noqa: BLE001
            yield ProcessErrorEvent.failed(e, process_id=process_id)


if __name__ == "__main__":

    async def _main() -> None:
        async with E2bExecutionEnvironment() as sandbox:
            await sandbox.execute_command("mkdir test")
            result = await sandbox.execute_command("ls")
            print(result)

    import asyncio

    asyncio.run(_main())
