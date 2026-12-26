"""Beam execution environment that runs code in cloud sandboxes."""

import asyncio
import contextlib
import time
from typing import TYPE_CHECKING, Any, Self

from exxec.base import ExecutionEnvironment, create_in_thread
from exxec.beam_provider.helpers import get_image
from exxec.command_line import KILL_AFTER, TIMEOUT_EXIT_CODE, hit_timeout, with_timeout
from exxec.events import (
    OutputEvent,
    ProcessCompletedEvent,
    ProcessErrorEvent,
    ProcessStartedEvent,
)
from exxec.log import get_logger
from exxec.models import ExecutionResult
from exxec.parse_output import (
    TYPESCRIPT_COMMAND,
    get_script_path,
    hides_result_line,
    parse_output,
    strip_result_line,
    wrap_code,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from contextlib import AbstractAsyncContextManager
    from types import TracebackType

    from beam import SandboxInstance  # type: ignore[import-untyped]
    from upathtools.filesystems import BeamFS

    from exxec.events import ExecutionEvent
    from exxec.models import Language, ServerInfo
    from exxec.process_handle import ProcessHandle
    from exxec.pty_manager import PtySize


logger = get_logger(__name__)

_WAIT_MARGIN = 5.0
"""Seconds the sandbox gets to report the end of a command after its time limit."""


class BeamExecutionEnvironment(ExecutionEnvironment):
    """Executes code in a Beam cloud sandbox."""

    supports_spawn = True

    def __init__(
        self,
        lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
        dependencies: list[str] | None = None,
        cpu: float | str = 1.0,
        memory: int | str = 128,
        keep_warm_seconds: int = 600,
        timeout: float = 300.0,
        language: Language = "python",
        cwd: str | None = None,
        env_vars: dict[str, str] | None = None,
        inherit_env: bool = False,
        default_command_timeout: float | None = None,
    ) -> None:
        """Initialize Beam environment.

        Args:
            lifespan_handler: Async context manager for tool server (optional)
            dependencies: List of packages to install via pip / npm
            cpu: CPU cores allocated to the container
            memory: Memory allocated to the container (MiB or string with units)
            keep_warm_seconds: Seconds to keep sandbox alive (-1 for no timeout)
            timeout: Sandbox lifetime timeout in seconds
            language: Programming language to use
            cwd: Working directory for the sandbox
            env_vars: Environment variables to set for all executions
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
        self.cpu = cpu
        self.memory = memory
        self.keep_warm_seconds = keep_warm_seconds
        self.timeout = timeout
        self.language: Language = language
        self.instance: SandboxInstance | None = None
        # Beam sandboxes run Linux
        self._os_type = "Linux"

    @property
    def sandbox_id(self) -> str | None:
        """Beam sandbox container ID, or None before the sandbox is created."""
        return self.instance.container_id if self.instance is not None else None

    def get_fs(self) -> BeamFS:
        """Return a BeamFS instance for the sandbox."""
        from upathtools.filesystems import BeamFS

        assert self.instance
        return BeamFS(sandbox_id=self.instance.container_id)

    async def __aenter__(self) -> Self:
        """Setup Beam sandbox."""
        from beam import Sandbox

        await super().__aenter__()
        async with self._cleanup_on_error():

            def create() -> SandboxInstance:  # also builds the image, which can take minutes
                sandbox = Sandbox(
                    cpu=self.cpu,
                    memory=self.memory,
                    image=get_image(self.language, self.dependencies),
                    keep_warm_seconds=self.keep_warm_seconds,
                )
                return sandbox.create()

            self.instance = await create_in_thread(create, lambda instance: instance.terminate())
            self.validate_instance()
        return self

    def validate_instance(self) -> SandboxInstance:
        """Validate the Beam sandbox instance."""
        if not self.instance or not self.instance.ok:
            error_msg = "Beam environment not properly initialized"
            raise RuntimeError(error_msg)
        return self.instance

    async def _close_sandbox(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Stop the sandbox."""
        if self.instance is not None:
            instance, self.instance = self.instance, None
            if not getattr(instance, "terminated", False):
                try:
                    await asyncio.to_thread(instance.terminate)
                except Exception:
                    logger.warning("Failed to terminate Beam sandbox", exc_info=True)

    def _run_code_kwargs(self) -> dict[str, Any]:
        """Optional cwd/env kwargs for `process.run_code()`."""
        kwargs: dict[str, Any] = {}
        if self.cwd is not None:
            kwargs["cwd"] = self.cwd
        if env := self.get_env():
            kwargs["env"] = env
        return kwargs

    def _wrap_code(self, code: str) -> str:
        """Wrap code; what it writes to stderr comes before the wrapper's result line.

        The SDK reads both streams one after the other, stdout first.
        """
        wrapped = wrap_code(code, self.language)
        if self.language == "python":
            return f"import os; os.dup2(1, 2)\n{wrapped}"
        return wrapped

    def _script_command(self, script_path: str) -> list[str]:
        """Command to execute a non-Python script, with stderr in stdout."""
        program = TYPESCRIPT_COMMAND if self.language == "typescript" else ("node",)
        return ["sh", "-c", 'exec "$@" 2>&1', "sh", *program, script_path]

    async def execute(self, code: str) -> ExecutionResult:
        """Execute code in the Beam sandbox."""
        from beam import SandboxProcessResponse

        instance = self.validate_instance()
        self.instance = instance
        start_time = time.time()
        script_path: str | None = None
        try:
            wrapped_code = self._wrap_code(code)
            if self.language == "python":
                response = await asyncio.to_thread(
                    instance.process.run_code,
                    wrapped_code,
                    blocking=True,
                    **self._run_code_kwargs(),
                )
                assert isinstance(response, SandboxProcessResponse)
                output = response.result
                exit_code = response.exit_code
            else:
                script_path = get_script_path(self.language)
                await asyncio.to_thread(instance.fs.write_text, script_path, wrapped_code)
                cmd = self._script_command(script_path)
                process = await asyncio.to_thread(
                    instance.process.exec,
                    *cmd,
                    cwd=self.cwd or "/workspace",
                    env=self.get_env() or None,
                )
                exit_code = await asyncio.to_thread(process.wait)
                output = await asyncio.to_thread(lambda: "".join(process.logs))

            result, error_info = parse_output(output)
            output = strip_result_line(output)
            success = exit_code == 0 and error_info is None
            if exit_code != 0 and error_info is not None and error_info["type"] == "ParseError":
                # Ended before the wrapper could report: the reason is in the output
                error_info = None

            if success:
                return ExecutionResult(
                    result=result,
                    duration=time.time() - start_time,
                    success=True,
                    exit_code=exit_code,
                    stdout=output,
                    stderr="",  # Beam combines stdout/stderr in result
                )
            return ExecutionResult(
                result=None,
                duration=time.time() - start_time,
                success=False,
                exit_code=exit_code,
                error=error_info.get("error", output) if error_info else output,
                error_type=error_info.get("type", "CommandError") if error_info else "CommandError",
                stdout=output,
                stderr="",
            )

        except Exception as e:  # noqa: BLE001
            return ExecutionResult.failed(e, start_time)
        finally:
            if script_path is not None:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(instance.fs.delete_file, script_path)

    async def execute_command(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> ExecutionResult:
        """Execute a shell command line in the Beam sandbox."""
        self.instance = self.validate_instance()
        start_time = time.time()
        effective_timeout = timeout if timeout is not None else self.default_command_timeout
        process: Any = None
        try:
            process = await asyncio.to_thread(
                self.instance.process.exec,
                "sh",
                "-c",
                # In the sandbox, since `kill()` ends only the shell, not what it started
                with_timeout(command, effective_timeout),
                cwd=self.cwd or "/workspace",
                env=self.get_env(),
            )
            exit_code = await asyncio.wait_for(
                asyncio.to_thread(process.wait),
                timeout=None
                if effective_timeout is None
                else effective_timeout + KILL_AFTER + _WAIT_MARGIN,
            )
            output = await asyncio.to_thread(
                lambda: "\n".join(line.rstrip("\n\r") for line in process.logs)
            )
            if hit_timeout(exit_code, effective_timeout, time.time() - start_time):
                return ExecutionResult(
                    result=None,
                    duration=time.time() - start_time,
                    success=False,
                    error=f"Command timed out after {effective_timeout} seconds",
                    error_type="TimeoutError",
                    exit_code=TIMEOUT_EXIT_CODE,
                    stdout=output,
                    stderr="",
                )
            success = exit_code == 0
            return ExecutionResult(
                result=output if success else None,
                duration=time.time() - start_time,
                success=success,
                error=output if not success else None,
                error_type="CommandError" if not success else None,
                exit_code=exit_code,
                stdout=output,
                stderr="",  # Beam combines stdout/stderr
            )

        except TimeoutError:
            if process is not None:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(process.kill)
            return ExecutionResult(
                result=None,
                duration=time.time() - start_time,
                success=False,
                error=f"Command timed out after {effective_timeout} seconds",
                error_type="TimeoutError",
                exit_code=TIMEOUT_EXIT_CODE,
                stdout="",
                stderr="",
            )
        except Exception as e:  # noqa: BLE001
            return ExecutionResult.failed(e, start_time)

    @hides_result_line
    async def stream_code(self, code: str) -> AsyncIterator[ExecutionEvent]:
        """Execute code and stream events using Beam's real-time streaming."""
        from beam import SandboxProcess

        instance = self.validate_instance()
        self.instance = instance
        process_id = f"beam_{id(instance)}"

        yield ProcessStartedEvent(process_id=process_id, command=f"run_code({len(code)} chars)")

        script_path: str | None = None
        try:
            wrapped_code = self._wrap_code(code)
            if self.language == "python":
                process = await asyncio.to_thread(
                    instance.process.run_code,
                    wrapped_code,
                    blocking=False,
                    **self._run_code_kwargs(),
                )
            else:
                script_path = get_script_path(self.language)
                await asyncio.to_thread(instance.fs.write_text, script_path, wrapped_code)
                cmd = self._script_command(script_path)
                process = await asyncio.to_thread(
                    instance.process.exec,
                    *cmd,
                    cwd=self.cwd or "/workspace",
                    env=self.get_env() or None,
                )
            assert isinstance(process, SandboxProcess)

            # The SDK's log iterator and wait() block: run them in a worker thread.
            logs = iter(process.logs)

            def next_chunk() -> str | None:
                return next(logs, None)

            # The SDK yields lines with their "\n": passed on as they are
            while (chunk := await asyncio.to_thread(next_chunk)) is not None:
                if chunk:
                    yield OutputEvent(process_id=process_id, data=chunk, stream="combined")

            # `exit_code` stays -1 until wait() has seen the process finish
            exit_code = await asyncio.to_thread(process.wait)
            if exit_code == 0:
                yield ProcessCompletedEvent(process_id=process_id, exit_code=exit_code)
            else:
                yield ProcessErrorEvent(
                    process_id=process_id,
                    error=f"Process exited with code {exit_code}",
                    error_type="ProcessError",
                    exit_code=exit_code,
                )

        except Exception as e:  # noqa: BLE001
            yield ProcessErrorEvent.failed(e, process_id=process_id)
        finally:
            if script_path is not None:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(instance.fs.delete_file, script_path)

    async def spawn(
        self,
        command: str,
        args: list[str] | None = None,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        pty: PtySize | None = None,
    ) -> ProcessHandle:
        """Start a process in the Beam sandbox (pipes only: no stdin, no PTY).

        Args:
            command: Program (with `args`) or shell command line (without)
            args: Program arguments, passed without shell interpretation
            cwd: Working directory (defaults to the environment's, else /workspace)
            env: Additional environment variables, merged over `env_vars`
            pty: Not supported by Beam

        Returns:
            Handle to the running process
        """
        from exxec.beam_provider.process_handle import BeamProcessHandle

        self._check_spawn_pty(pty)
        instance = self.validate_instance()
        argv = [command, *args] if args else ["sh", "-c", command]
        merged_env = {**self.env_vars, **(env or {})} or None
        return await BeamProcessHandle.start(instance, argv, cwd=cwd or self.cwd, env=merged_env)

    async def stream_command(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> AsyncIterator[ExecutionEvent]:
        """Execute a shell command and stream its output as it is produced.

        Runs via `spawn()`, so the synchronous Beam SDK no longer blocks the event loop.
        """
        from exxec.spawn_stream import stream_command_via_spawn

        async for event in stream_command_via_spawn(
            self, command, timeout=timeout, process_id=f"beam_cmd_{id(self)}"
        ):
            yield event


if __name__ == "__main__":
    import asyncio

    async def main() -> None:
        """Example."""
        async with BeamExecutionEnvironment() as provider:
            result = await provider.execute("""
async def main():
    return "Hello from Beam!"
""")
            print(f"Success: {result.success}, Result: {result.result}")

    asyncio.run(main())
