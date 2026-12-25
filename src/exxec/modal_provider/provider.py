"""Modal execution environment that runs code in serverless sandboxes."""

import asyncio
import contextlib
import shlex
import time
from typing import TYPE_CHECKING, Any, Literal, Self

import anyenv

from exxec.base import ExecutionEnvironment
from exxec.events import OutputEvent, ProcessCompletedEvent, ProcessErrorEvent, ProcessStartedEvent
from exxec.exceptions import NotInitializedError
from exxec.log import get_logger
from exxec.models import ExecutionResult
from exxec.parse_output import (
    TYPESCRIPT_COMMAND,
    get_script_path,
    hides_result_line,
    parse_command,
    parse_output,
    strip_result_line,
    wrap_code,
)


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Collection
    from contextlib import AbstractAsyncContextManager
    import os
    from types import TracebackType

    import modal
    from modal import App, Image, Sandbox
    from upathtools.filesystems import ModalFS

    from exxec.events import ExecutionEvent
    from exxec.models import Language, ServerInfo
    from exxec.process_handle import ProcessHandle
    from exxec.pty_manager import PtySize


logger = get_logger(__name__)


def _get_execution_command(language: Language, script_path: str) -> list[str]:
    """Get execution command based on language."""
    match language:
        case "python":
            return ["python", script_path]
        case "javascript":
            return ["node", script_path]
        case "typescript":
            return [*TYPESCRIPT_COMMAND, script_path]
        case _:
            return ["python", script_path]


async def _read_output(process: Any) -> AsyncGenerator[tuple[Literal["stdout", "stderr"], str]]:
    """Yield the output of a Modal process as it arrives, from both streams at once."""
    queue: asyncio.Queue[tuple[Literal["stdout", "stderr"], str] | Exception | None]
    queue = asyncio.Queue()

    async def read(name: Literal["stdout", "stderr"], stream: Any) -> None:
        try:
            async for chunk in stream:  # text mode: incrementally decoded chunks
                queue.put_nowait((name, chunk))
        except Exception as e:  # noqa: BLE001
            queue.put_nowait(e)
        finally:  # also if the SDK cancels the read: the consumer must not wait forever
            queue.put_nowait(None)

    tasks = [
        asyncio.create_task(read("stdout", process.stdout)),
        asyncio.create_task(read("stderr", process.stderr)),
    ]
    running = len(tasks)
    try:
        while running:
            item = await queue.get()
            if isinstance(item, Exception):
                raise item
            if item is None:
                running -= 1
            else:
                yield item
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.wait(tasks)


class ModalExecutionEnvironment(ExecutionEnvironment):
    """Executes code in a Modal serverless sandbox."""

    supports_spawn = True
    supports_pty = True

    def __init__(
        self,
        lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
        dependencies: list[str] | None = None,
        app_name: str | None = None,
        image: Image | None = None,
        volumes: dict[
            str | os.PathLike[str], modal.volume.Volume | modal.cloud_bucket_mount.CloudBucketMount
        ]
        | None = None,
        secrets: Collection[modal.secret.Secret] | None = None,
        cpu: float | None = None,
        memory: int | None = None,
        gpu: str | None = None,
        timeout: int = 300,
        idle_timeout: int | None = None,
        workdir: str = "/tmp",
        language: Language = "python",
        cwd: str | None = None,
        env_vars: dict[str, str] | None = None,
        inherit_env: bool = False,
        default_command_timeout: float | None = None,
    ) -> None:
        """Initialize Modal sandbox environment.

        Args:
            lifespan_handler: Async context manager for tool server (optional)
            dependencies: List of packages to install via pip / npm
            app_name: Modal app name (creates if missing)
            image: Modal Image object (uses default if None)
            volumes: Dict of mount paths to Modal Volume objects
            secrets: List of Modal Secret objects
            cpu: CPU allocation (cores)
            memory: Memory allocation (MB)
            gpu: GPU type (e.g., "T4", "A100")
            timeout: Maximum sandbox lifetime in seconds
            idle_timeout: Idle timeout in seconds
            workdir: Working directory in sandbox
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
        self.app_name = app_name or "anyenv-execution"
        self.image = image
        self.volumes = volumes or {}
        self.secrets = secrets
        self.cpu = cpu
        self.memory = memory
        self.gpu = gpu
        self.timeout = timeout
        self.idle_timeout = idle_timeout
        self.workdir = workdir
        self.language: Language = language
        self.app: App | None = None
        self.sandbox: Sandbox | None = None
        # Modal sandboxes run Linux
        self._os_type = "Linux"

    @property
    def sandbox_id(self) -> str | None:
        """Modal sandbox object ID, or None before the sandbox is created."""
        return self.sandbox.object_id if self.sandbox is not None else None

    def _ensure_initialized(self) -> Sandbox:
        """Validate that the environment is properly initialized.

        Returns:
            The sandbox instance.

        Raises:
            NotInitializedError: If environment not entered via async context manager.
        """
        if self.sandbox is None:
            raise NotInitializedError("Modal")
        return self.sandbox

    async def __aenter__(self) -> Self:
        """Setup Modal sandbox."""
        import modal

        # Start tool server via base class
        await super().__aenter__()
        async with self._cleanup_on_error():
            self.app = await modal.App.lookup.aio(self.app_name, create_if_missing=True)

            # Use default image if none provided
            if self.image is None:
                match self.language:
                    case "python":
                        # debian_slim comes with Python and pip
                        base_image = modal.Image.debian_slim()
                        if self.dependencies:
                            self.image = base_image.pip_install(*self.dependencies)
                        else:
                            self.image = base_image
                    case "javascript":
                        self.image = modal.Image.debian_slim().apt_install("nodejs", "npm")
                    case "typescript":
                        self.image = (
                            modal.Image
                            .debian_slim()
                            .apt_install("nodejs", "npm")
                            .run_commands("npm install -g typescript tsx")
                        )
                    case _:
                        self.image = modal.Image.debian_slim()
                if self.dependencies and self.language in ("javascript", "typescript"):
                    # In the root directory, where Node finds them for any script
                    install = shlex.join(["npm", "install", *self.dependencies])
                    self.image = self.image.run_commands(f"cd / && {install}")
            # Create sandbox with configuration
            self.sandbox = await modal.Sandbox.create.aio(
                app=self.app,
                image=self.image,
                timeout=self.timeout,
                workdir=self.workdir,
                volumes=self.volumes,
                secrets=self.secrets,
                cpu=self.cpu,
                memory=self.memory,
                gpu=self.gpu,
                idle_timeout=self.idle_timeout,
            )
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
                await sandbox.terminate.aio()
            except Exception:
                logger.warning("Failed to terminate Modal sandbox", exc_info=True)

    async def send(self, message: str) -> None:
        """Test the Modal environment."""
        # https://modal.com/docs/guide/sandbox-networking
        import websockets

        sandbox = self._ensure_initialized()
        creds = await sandbox.create_connect_token.aio(user_metadata={"user_id": "foo"})
        # Make an HTTP request, passing the token in the Authorization header.
        await anyenv.get(creds.url, headers={"Authorization": f"Bearer {creds.token}"})
        # You can also put the token in a `_modal_connect_token` query param.
        url = f"{creds.url}/?_modal_connect_token={creds.token}"
        ws_url = url.replace("https://", "wss://")
        async with websockets.connect(ws_url) as socket:
            await socket.send(message)

    def _exec_env(self) -> dict[str, str | None] | None:
        """Environment for `Sandbox.exec()` (which accepts None values to unset)."""
        env = self.get_env()
        return dict(env) if env else None

    def get_fs(self) -> ModalFS:
        """Return a ModalFS instance for the sandbox."""
        from upathtools.filesystems import ModalFS

        sandbox = self._ensure_initialized()
        return ModalFS(sandbox_id=sandbox.object_id)

    async def spawn(
        self,
        command: str,
        args: list[str] | None = None,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        pty: PtySize | None = None,
    ) -> ProcessHandle:
        """Start a process in the Modal sandbox via `Sandbox.exec()`.

        Args:
            command: Program (with `args`) or shell command line (without)
            args: Program arguments, passed without shell interpretation
            cwd: Working directory (defaults to the environment's)
            env: Additional environment variables, merged over `env_vars`
            pty: Attach to a pseudo-terminal of this size

        Returns:
            Handle to the running process
        """
        from exxec.modal_provider.process_handle import ModalProcessHandle

        sandbox = self._ensure_initialized()
        argv = [command, *args] if args else ["sh", "-c", command]
        merged_env = {**self.env_vars, **(env or {})} or None
        return await ModalProcessHandle.start(
            sandbox, argv, cwd=cwd or self.cwd, env=merged_env, size=pty
        )

    async def execute(self, code: str) -> ExecutionResult:
        """Execute code in the Modal sandbox."""
        sandbox = self._ensure_initialized()
        start_time = time.time()
        try:
            # Create temporary script file
            script_content = wrap_code(code, language=self.language)
            script_path = get_script_path(self.language)
            # Write script to sandbox using filesystem API
            await sandbox.filesystem.write_text.aio(script_content, script_path)
            cmd = _get_execution_command(self.language, script_path)
            process = await sandbox.exec.aio(
                *cmd, timeout=self.timeout, workdir=self.cwd, env=self._exec_env()
            )
            await process.wait.aio()
            stdout = await process.stdout.read.aio() if process.stdout else ""
            stderr = await process.stderr.read.aio() if process.stderr else ""
            execution_result, error_info = parse_output(stdout)
            stdout = strip_result_line(stdout)
            if process.returncode == 0 and error_info is None:
                return ExecutionResult(
                    result=execution_result,
                    duration=time.time() - start_time,
                    success=True,
                    stdout=stdout,
                    exit_code=process.returncode,
                    stderr=stderr,
                )

            return ExecutionResult(
                result=None,
                duration=time.time() - start_time,
                success=False,
                error=error_info.get("error", stderr) if error_info else stderr,
                exit_code=process.returncode,
                error_type=error_info.get("type", "ExecutionError")
                if error_info
                else "ExecutionError",
                stdout=stdout,
                stderr=stderr,
            )

        except Exception as e:  # noqa: BLE001
            return ExecutionResult.failed(e, start_time)

    async def execute_command(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> ExecutionResult:
        """Execute a terminal command in the Modal sandbox."""
        sandbox = self._ensure_initialized()
        cmd, args = parse_command(command)
        start_time = time.time()
        effective_timeout = timeout if timeout is not None else self.default_command_timeout

        try:
            exec_kwargs: dict[str, Any] = {"env": self.get_env(), "workdir": self.cwd}
            if effective_timeout is not None:
                exec_kwargs["timeout"] = int(effective_timeout)
            process = await sandbox.exec.aio(cmd, *args, **exec_kwargs)
            await process.wait.aio()
            stdout = await process.stdout.read.aio() if process.stdout else ""
            stderr = await process.stderr.read.aio() if process.stderr else ""
            success = process.returncode == 0
            return ExecutionResult(
                result=stdout if success else None,
                duration=time.time() - start_time,
                success=success,
                error=stderr if not success else None,
                exit_code=process.returncode,
                error_type="CommandError" if not success else None,
                stdout=stdout,
                stderr=stderr,
            )

        except Exception as e:  # noqa: BLE001
            return ExecutionResult.failed(e, start_time)

    @hides_result_line
    async def stream_code(self, code: str) -> AsyncIterator[ExecutionEvent]:
        """Execute code and stream events in the Modal sandbox."""
        sandbox = self._ensure_initialized()
        process_id = f"modal_{id(sandbox)}"
        yield ProcessStartedEvent(process_id=process_id, command=f"execute({len(code)} chars)")

        try:
            script_content = wrap_code(code, language=self.language)
            script_path = get_script_path(self.language)
            await sandbox.filesystem.write_text.aio(script_content, script_path)
            exec_cmd = _get_execution_command(self.language, script_path)
            process = await sandbox.exec.aio(
                *exec_cmd, timeout=self.timeout, workdir=self.cwd, env=self._exec_env()
            )

            async with contextlib.aclosing(_read_output(process)) as output:
                async for stream, chunk in output:
                    yield OutputEvent(process_id=process_id, data=chunk, stream=stream)

            exit_code = await process.wait.aio()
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

    async def stream_command(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> AsyncIterator[ExecutionEvent]:
        """Execute a terminal command and stream events in the Modal sandbox."""
        sandbox = self._ensure_initialized()
        effective_timeout = timeout if timeout is not None else self.default_command_timeout
        cmd, args = parse_command(command)
        process_id = f"modal_cmd_{id(sandbox)}"
        yield ProcessStartedEvent(process_id=process_id, command=command)
        try:
            exec_kwargs: dict[str, Any] = {"env": self.get_env(), "workdir": self.cwd}
            if effective_timeout is not None:
                exec_kwargs["timeout"] = int(effective_timeout)
            process = await sandbox.exec.aio(cmd, *args, **exec_kwargs)
            async with contextlib.aclosing(_read_output(process)) as output:
                async for stream, chunk in output:
                    yield OutputEvent(process_id=process_id, data=chunk, stream=stream)

            exit_code = await process.wait.aio()
            if exit_code == 0:
                yield ProcessCompletedEvent(process_id=process_id, exit_code=exit_code)
            else:
                yield ProcessErrorEvent(
                    process_id=process_id,
                    error=f"Command exited with code {exit_code}",
                    error_type="CommandError",
                    exit_code=exit_code,
                )

        except Exception as e:  # noqa: BLE001
            yield ProcessErrorEvent.failed(e, process_id=process_id)


if __name__ == "__main__":

    async def _main() -> None:
        async with ModalExecutionEnvironment() as sandbox:
            await sandbox.execute_command("mkdir test")
            result = await sandbox.execute_command("ls")
            print(result)

    import asyncio

    asyncio.run(_main())
