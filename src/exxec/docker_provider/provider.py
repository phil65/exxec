"""Docker execution environment that runs code in isolated containers."""

import asyncio
import contextlib
from pathlib import Path
import posixpath
import shlex
import shutil
import tempfile
import time
from typing import TYPE_CHECKING, Self
import uuid

from exxec.base import ExecutionEnvironment, create_in_thread
from exxec.events import ProcessErrorEvent, ProcessStartedEvent
from exxec.log import get_logger
from exxec.models import ExecutionResult
from exxec.parse_output import (
    TYPESCRIPT_COMMAND,
    hides_result_line,
    parse_output,
    strip_result_line,
    wrap_code,
)


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from contextlib import AbstractAsyncContextManager
    from types import TracebackType

    from testcontainers.core.container import DockerContainer

    from exxec.docker_provider.shared_dir_fs import SharedDirFileSystem
    from exxec.events import ExecutionEvent
    from exxec.models import Language, ServerInfo
    from exxec.process_handle import ProcessHandle
    from exxec.pty_manager import PtySize


logger = get_logger(__name__)
WORKSPACE = "/workspace"
"""Where the directory shared with the host is mounted."""


class DockerExecutionEnvironment(ExecutionEnvironment):
    """Executes code in a Docker container with HTTP tool callbacks."""

    supports_spawn = True
    supports_pty = True

    def __init__(
        self,
        lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
        dependencies: list[str] | None = None,
        image: str = "python:3.13-slim",
        default_command_timeout: float | None = 60.0,
        language: Language = "python",
        cwd: str | None = None,
        env_vars: dict[str, str] | None = None,
        inherit_env: bool = False,
    ) -> None:
        """Initialize Docker environment.

        Args:
            lifespan_handler: Async context manager for tool server (optional)
            dependencies: List of packages to install (pip for Python, npm for JS/TS)
            image: Docker image to use
            default_command_timeout: Default timeout for command execution in seconds.
                If None, commands run without timeout unless explicitly specified.
            language: Programming language to use
            cwd: Working directory in the container (default: the shared /workspace,
                which a relative path refers to). Created if it doesn't exist.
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
        self.image = image
        self.language: Language = language
        self.container: DockerContainer | None = None
        self.host_workdir: str | None = None
        # Docker containers are always Linux
        self._os_type = "Linux"

    @property
    def sandbox_id(self) -> str | None:
        """Docker container ID, or None before the container has started."""
        if self.container is None:
            return None
        try:
            return self.container.get_container_id()
        except Exception:  # noqa: BLE001
            return None

    async def __aenter__(self) -> Self:
        from testcontainers.core.container import DockerContainer

        await super().__aenter__()
        async with self._cleanup_on_error():
            await self._start_container(DockerContainer)
        return self

    @property
    def _work_dir(self) -> str:
        """The directory in the container that commands and code run in."""
        return posixpath.normpath(posixpath.join(WORKSPACE, self.cwd or ""))

    async def _start_container(self, container_class: type[DockerContainer]) -> None:
        host_workdir = tempfile.mkdtemp()  # Create temp dir on host for shared fs
        self.host_workdir = host_workdir
        container = container_class(self.image).with_volume_mapping(host_workdir, WORKSPACE, "rw")
        # Add environment variables if specified
        env = self.get_env() or {}
        for key, value in env.items():
            container = container.with_env(key, value)
        if self.server_info:
            container = container.with_kwargs(network_mode="host")
        container = container.with_command(["sh", "-c", "sleep infinity"])

        def start() -> DockerContainer:
            try:
                container.start()
            except BaseException:
                _remove_container(container)  # it may exist already
                raise
            return container

        def remove(container: DockerContainer) -> None:
            _remove_container(container)
            # Docker creates the directory again if the container starts without it
            shutil.rmtree(host_workdir, ignore_errors=True)

        self.container = container = await create_in_thread(start, remove)

        # Set up once, before the first command can run (not in the background).
        # Each step on its own: one failing doesn't skip the others.
        setup_commands: list[list[str]] = []
        if self.cwd:
            setup_commands.append(["mkdir", "-p", self._work_dir])
        if self.server_info:
            setup_commands.append(["pip", "install", "httpx2"])
        if self.dependencies:
            match self.language:
                case "python":
                    setup_commands.append(["pip", "install", *self.dependencies])
                case "javascript" | "typescript":
                    setup_commands.append(["npm", "install", *self.dependencies])
        for argv in setup_commands:
            result = await asyncio.to_thread(container.exec, argv)
            if result.exit_code != 0:
                output = _decode(result.output)
                logger.warning("%s failed: %s", shlex.join(argv), output)

    async def _close_sandbox(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Stop the container and remove its working directory."""
        try:
            if container := self.container:  # Cleanup container
                self.container = None
                await asyncio.shield(asyncio.to_thread(_remove_container, container))
        finally:
            if host_workdir := self.host_workdir:  # Cleanup host working directory
                self.host_workdir = None
                try:
                    shutil.rmtree(host_workdir)
                except Exception:
                    logger.warning(
                        "Failed to remove Docker host workdir %s", host_workdir, exc_info=True
                    )

    def get_fs(self) -> SharedDirFileSystem:
        """Return a filesystem for the shared host directory (the container's /workspace).

        `/workspace/x` and `/x` are the same file in it; the rest of the container isn't there.
        Symlinks the container put there are not followed out of the directory.
        """
        from upathtools.filesystems import AsyncLocalFileSystem

        from exxec.docker_provider.shared_dir_fs import SharedDirFileSystem

        if not self.host_workdir:
            msg = "Docker environment not started"
            raise RuntimeError(msg)
        return SharedDirFileSystem(
            path=self.host_workdir, fs=AsyncLocalFileSystem(), mount=WORKSPACE
        )

    def _resolve_path(self, path: str) -> str:
        if posixpath.isabs(path) or self._work_dir == WORKSPACE:
            return path
        if not self._work_dir.startswith(f"{WORKSPACE}/"):
            msg = (
                f"{path!r} refers to {self._work_dir} in the container, but only "
                f"{WORKSPACE} is shared with the host"
            )
            raise ValueError(msg)
        return posixpath.join(posixpath.relpath(self._work_dir, WORKSPACE), path)

    async def spawn(
        self,
        command: str,
        args: list[str] | None = None,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        pty: PtySize | None = None,
    ) -> ProcessHandle:
        """Start a process in the container via `docker exec`.

        Args:
            command: Program (with `args`) or shell command line (without)
            args: Program arguments, passed without shell interpretation
            cwd: Working directory in the container (defaults to the environment's)
            env: Additional environment variables, merged over `env_vars`
            pty: Allocate a TTY of this size

        Returns:
            Handle to the running process

        Raises:
            RuntimeError: If the container has not been started
        """
        from exxec.docker_provider.process_handle import DockerProcessHandle

        if not self.container:
            msg = "Docker environment not started"
            raise RuntimeError(msg)
        wrapped = self.container.get_wrapped_container()
        if wrapped.client is None:
            msg = "Docker container has no API client"
            raise RuntimeError(msg)
        argv = [command, *args] if args else ["sh", "-c", command]
        merged_env = {**self.env_vars, **(env or {})}
        return await DockerProcessHandle.start(
            wrapped.client.api,
            str(wrapped.id),
            argv,
            cwd=posixpath.join(self._work_dir, cwd) if cwd else self._work_dir,
            env=merged_env or None,
            size=pty,
        )

    async def _run(
        self, command: str, args: list[str] | None, timeout: float | None
    ) -> tuple[str, int]:
        """Run a process via `spawn()` and collect its (combined) output.

        Raises:
            TimeoutError: After killing the process, if it ran longer than `timeout`
        """
        handle = await self.spawn(command, args)
        async with handle:
            chunks: list[bytes] = []
            try:
                async with asyncio.timeout(timeout):
                    chunks.extend([chunk async for chunk in handle.output()])
                    exit_code = await handle.wait()
            except TimeoutError:
                await handle.kill(grace=1.0)
                raise
        return _decode(b"".join(chunks)), exit_code

    def _write_script(self, code: str) -> str:
        """Write wrapped code to a script of its own in the shared workdir; return its name."""
        if not self.host_workdir:
            error_msg = "Host working directory not initialized"
            raise RuntimeError(error_msg)
        ext = {"python": "py", "javascript": "js", "typescript": "ts"}.get(self.language, "py")
        name = f"script-{uuid.uuid4().hex}.{ext}"
        Path(self.host_workdir, name).write_text(wrap_code(code, self.language), encoding="utf-8")
        return name

    def _remove_script(self, name: str) -> None:
        if self.host_workdir:
            with contextlib.suppress(OSError):
                Path(self.host_workdir, name).unlink()

    def _get_script_argv(self, name: str) -> list[str]:
        return get_execution_argv(self.language, posixpath.join(WORKSPACE, name))

    async def execute(self, code: str) -> ExecutionResult:
        """Execute code in Docker container."""
        start_time = time.time()
        if not self.container:
            error_msg = "Docker environment not properly initialized"
            raise RuntimeError(error_msg)
        if not self.host_workdir:
            error_msg = "Host working directory not initialized"
            raise RuntimeError(error_msg)
        try:
            script = self._write_script(code)
        except Exception as e:  # noqa: BLE001
            return ExecutionResult.failed(e, start_time)
        try:
            program, *args = self._get_script_argv(script)
            output, exit_code = await self._run(program, args, self.default_command_timeout)
        except TimeoutError:
            msg = f"Execution timed out after {self.default_command_timeout} seconds"
            return ExecutionResult.failed(TimeoutError(msg), start_time)
        except Exception as e:  # noqa: BLE001
            return ExecutionResult.failed(e, start_time)
        finally:
            self._remove_script(script)
        duration = time.time() - start_time
        execution_result, error_info = parse_output(output, exit_code)
        output = strip_result_line(output)
        if exit_code == 0 and error_info is None:
            return ExecutionResult(
                result=execution_result,
                duration=duration,
                success=True,
                exit_code=exit_code,
                stdout=output,
                stderr="",
            )
        return ExecutionResult(
            result=None,
            duration=duration,
            success=False,
            error=(error_info or {}).get("error", output or "Container execution failed"),
            error_type=error_info.get("type", "ContainerError") if error_info else "ContainerError",
            exit_code=exit_code,
            stdout=output,
            stderr="",
        )

    async def execute_command(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> ExecutionResult:
        """Execute a shell command in the working directory and return the result."""
        start_time = time.time()
        effective_timeout = timeout if timeout is not None else self.default_command_timeout
        try:
            if not self.container:
                error_msg = "Docker environment not properly initialized"
                raise RuntimeError(error_msg)  # noqa: TRY301
            stdout, exit_code = await self._run(command, None, effective_timeout)
        except TimeoutError:
            return ExecutionResult(
                result=None,
                duration=time.time() - start_time,
                success=False,
                error=f"Command timed out after {effective_timeout} seconds",
                error_type="TimeoutError",
                exit_code=1,
                stdout="",
                stderr="",
            )
        except Exception as e:  # noqa: BLE001
            return ExecutionResult.failed(e, start_time)
        success = exit_code == 0
        return ExecutionResult(
            result=stdout if success else None,
            duration=time.time() - start_time,
            success=success,
            error=stdout if not success else None,  # stderr is merged into stdout
            error_type="CommandError" if not success else None,
            exit_code=exit_code,
            stdout=stdout,
            stderr="",
        )

    @hides_result_line
    async def stream_code(self, code: str) -> AsyncIterator[ExecutionEvent]:
        """Execute code and stream events in the Docker container."""
        from exxec.spawn_stream import stream_command_via_spawn

        process_id = f"docker_{id(self.container)}"
        if not self.container or not self.host_workdir:
            yield ProcessStartedEvent(process_id=process_id, command=f"execute({len(code)} chars)")
            msg = "Docker container not initialized"
            yield ProcessErrorEvent(process_id=process_id, error=msg, error_type="RuntimeError")
            return
        try:
            script = self._write_script(code)
        except Exception as e:  # noqa: BLE001
            yield ProcessStartedEvent(process_id=process_id, command=f"execute({len(code)} chars)")
            yield ProcessErrorEvent.failed(e, process_id=process_id)
            return
        try:
            async for event in stream_command_via_spawn(
                self,
                shlex.join(self._get_script_argv(script)),
                timeout=None,
                process_id=process_id,
                display_command=f"execute({len(code)} chars)",
            ):
                yield event
        finally:
            self._remove_script(script)

    async def stream_command(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> AsyncIterator[ExecutionEvent]:
        """Execute a shell command and stream its output as it is produced.

        Args:
            command: Shell command line
            timeout: Total time limit in seconds (defaults to `default_command_timeout`);
                on expiry the process group is killed.

        Yields:
            Started, output (raw chunks, see `OutputEvent`) and completed/error events
        """
        from exxec.spawn_stream import stream_command_via_spawn

        process_id = f"docker_cmd_{id(self.container)}"
        if not self.container:
            yield ProcessStartedEvent(process_id=process_id, command=command)
            yield ProcessErrorEvent(
                process_id=process_id,
                error="Docker container not initialized",
                error_type="RuntimeError",
            )
            return
        async for event in stream_command_via_spawn(
            self, command, timeout=timeout, process_id=process_id
        ):
            yield event


def _remove_container(container: DockerContainer) -> None:
    # Files the container created in the bind mount belong to its (root) user: remove them
    # from inside, so the host directory can go too. find, not a glob, which can exceed the
    # argument limit.
    with contextlib.suppress(Exception):
        container.exec(["find", "/workspace", "-mindepth", "1", "-delete"])
    try:
        container.stop()
    except Exception:
        logger.warning("Failed to stop Docker container", exc_info=True)


def _decode(data: bytes | None) -> str:
    return data.decode(errors="replace") if data else ""


def get_execution_argv(language: Language, script: str) -> list[str]:
    """Get the program and arguments that run a script of the language."""
    match language:
        case "javascript":
            return ["node", script]
        case "typescript":
            return [*TYPESCRIPT_COMMAND, script]
        case _:
            return ["python", script]


if __name__ == "__main__":
    import asyncio

    async def main() -> None:
        """Example."""
        async with DockerExecutionEnvironment() as provider:
            await provider.execute_command("mkdir test")
            async for line in provider.execute_command_stream("ls"):
                print(line)

    asyncio.run(main())
