"""Base execution environment interface."""

from abc import ABC, abstractmethod
import asyncio
import contextlib
import os
import re
import threading
from typing import TYPE_CHECKING, ClassVar, Literal, Self

from exxec.log import get_logger


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable
    from contextlib import AbstractAsyncContextManager
    from types import TracebackType
    from typing import Any

    from anyenv.process_manager import ProcessManagerProtocol
    from fsspec.asyn import AsyncFileSystem  # type: ignore[import-untyped]

    from exxec.events import ExecutionEvent
    from exxec.models import ExecutionResult, ServerInfo
    from exxec.pep723 import ScriptMetadata
    from exxec.process_handle import ProcessHandle
    from exxec.pty_manager import BasePtyManager, PtyManagerProtocol, PtySize
    from exxec.spawn_pty_manager import SpawnPtyManager


logger = get_logger(__name__)


async def create_in_thread[T](create: Callable[[], T], remove: Callable[[T], object]) -> T:
    """Create something with a blocking call, in a thread.

    A thread can't be stopped: if the call is cancelled meanwhile, what comes out of it is
    removed as soon as it is there.

    Args:
        create: Creates it
        remove: Removes it again (blocking, runs in a thread)
    """
    lock = threading.Lock()
    cancelled = False
    results: list[T] = []

    def run() -> None:
        result = create()
        with lock:
            results.append(result)
            if not cancelled:
                return
        discard(result)

    def discard(result: T) -> None:
        try:
            remove(result)
        except Exception:
            logger.warning("Cleanup after a cancelled start failed", exc_info=True)

    try:
        await asyncio.to_thread(run)
    except asyncio.CancelledError:
        with lock:
            cancelled = True
        if results:  # it was done, but didn't get here any more
            await asyncio.shield(asyncio.to_thread(discard, results[0]))
        raise
    return results[0]


# Strong references for shielded rollback tasks so a second cancellation cannot GC them mid-run.
_cleanups: set[asyncio.Task[None]] = set()
OSType = Literal["Windows", "Darwin", "Linux"]


class ExecutionEnvironment(ABC):
    """Abstract base class for code execution environments."""

    supports_spawn: ClassVar[bool] = False
    """Whether `spawn()` is implemented for this environment."""

    supports_pty: ClassVar[bool] = False
    """Whether `spawn(pty=...)` can attach processes to a pseudo-terminal."""

    def __init__(
        self,
        lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
        dependencies: list[str] | None = None,
        cwd: str | None = None,
        env_vars: dict[str, str] | None = None,
        inherit_env: bool = False,
        default_command_timeout: float | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize execution environment with optional lifespan handler.

        Args:
            lifespan_handler: Optional async context manager for tool server
            dependencies: Optional list of dependencies to install
            cwd: Working directory for the environment (None means use default/auto)
            env_vars: Environment variables to set for all executions
            inherit_env: If True, inherit environment variables from os.environ
            default_command_timeout: Default timeout for command execution in seconds.
                If None, commands run without timeout unless explicitly specified.
                This is separate from sandbox/instance lifetime timeouts.
            **kwargs: Additional keyword arguments for specific providers
        """
        self.lifespan_handler = lifespan_handler
        self.server_info: ServerInfo | None = None
        self.dependencies = dependencies or []
        self.cwd = cwd
        self.env_vars = env_vars or {}
        self.inherit_env = inherit_env
        self.default_command_timeout = default_command_timeout
        self._process_manager: ProcessManagerProtocol | None = None
        self._spawn_pty_manager: SpawnPtyManager | None = None
        self._pty_manager: BasePtyManager | None = None
        self._os_type: OSType | None = None
        self._lifespan_entered = False

    def get_env(self) -> dict[str, str] | None:
        """Get environment variables, optionally merged with os.environ.

        Returns:
            Merged environment dict if inherit_env=True or env_vars set,
            None otherwise.
        """
        if not self.env_vars and not self.inherit_env:
            return None
        if self.inherit_env:
            return {**os.environ, **(self.env_vars or {})}
        return self.env_vars or None

    async def __aenter__(self) -> Self:
        """Setup environment (start server, spawn process, etc.)."""
        # Start tool server if provided
        if self.lifespan_handler:
            self.server_info = await self.lifespan_handler.__aenter__()
            self._lifespan_entered = True
        # Detect OS type if not already set by subclass
        if self._os_type is None:
            try:
                self._os_type = await self._detect_os_type()
            except BaseException as e:
                if self.lifespan_handler and self._lifespan_entered:
                    self._lifespan_entered = False
                    await self._run_shielded_cleanup(
                        self.lifespan_handler.__aexit__(type(e), e, e.__traceback__),
                        "Lifespan cleanup failed after %s.__aenter__ error",
                    )
                raise
        return self

    async def _run_shielded_cleanup(
        self,
        coro: Any,
        message: str,
    ) -> None:
        """Run a cleanup coroutine shielded from cancellation, suppressing and logging errors."""

        async def _run() -> None:
            try:
                await coro
            except Exception:
                logger.warning(message, type(self).__name__, exc_info=True)

        task = asyncio.ensure_future(_run())
        _cleanups.add(task)
        task.add_done_callback(_cleanups.discard)
        await asyncio.shield(task)

    @contextlib.asynccontextmanager
    async def _cleanup_on_error(self) -> AsyncGenerator[None]:
        """Tear down via `__aexit__` if setup raises or is cancelled.

        Python does not call `__aexit__` when `__aenter__` fails. Wrap
        post-acquisition setup steps with this context manager so any failure
        or cancellation runs `__aexit__` (shielded from cancellation) without
        masking the original exception.
        """
        try:
            yield
        except BaseException as exc:
            await self._run_shielded_cleanup(
                self.__aexit__(type(exc), exc, exc.__traceback__),
                "Cleanup failed after %s.__aenter__ error",
            )
            raise

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """End the spawned processes, then the sandbox, then the tool server.

        In this order, since ending a process takes calls to the sandbox and the sandbox
        may use the server. A failing step doesn't keep the next ones from running.
        """
        from exxec.process_manager import BaseProcessManager

        try:
            try:
                if isinstance(self._process_manager, BaseProcessManager):
                    await self._process_manager.cleanup()
            finally:
                try:
                    if self._spawn_pty_manager is not None:
                        await self._spawn_pty_manager.cleanup()
                finally:
                    if self._pty_manager is not None:
                        await self._pty_manager.cleanup()
        finally:
            try:
                await self._close_sandbox(exc_type, exc_val, exc_tb)
            finally:
                if self.lifespan_handler and self._lifespan_entered:
                    self._lifespan_entered = False
                    await self.lifespan_handler.__aexit__(exc_type, exc_val, exc_tb)

    async def _close_sandbox(  # noqa: B027
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Release what the environment runs in (nothing by default)."""

    @property
    def sandbox_id(self) -> str | None:
        """The backend's own ID for the sandbox, or None if unavailable.

        Allows a supervisor outside this process to address the sandbox with
        the vendor's CLI/API (e.g. ``docker rm -f``) or reattach to it. Returns
        ``None`` when there is nothing to address or before ``__aenter__``.
        """
        return None

    @property
    def process_manager(self) -> ProcessManagerProtocol:
        """Get the process manager for this execution environment.

        Environments with `supports_spawn` get a `SpawnProcessManager`; others fall
        back to `StreamingProcessManager`, which runs processes through
        `stream_command()`. Both run processes inside the environment.
        """
        if self._process_manager is None:
            from exxec.process_manager import SpawnProcessManager, StreamingProcessManager

            self._process_manager = (
                SpawnProcessManager(self) if self.supports_spawn else StreamingProcessManager(self)
            )
        return self._process_manager

    @property
    def os_type(self) -> OSType:
        """Get the OS type of the execution environment.

        Returns:
            "Windows", "Darwin", or "Linux"

        Raises:
            RuntimeError: If accessed before entering the async context manager.
        """
        if self._os_type is None:
            msg = "OS type not detected. Use 'async with' context manager first."
            raise RuntimeError(msg)
        return self._os_type

    async def _detect_os_type(self) -> OSType:
        """Detect OS type by running commands in the environment.

        Providers can override this if they know the OS statically.

        Returns:
            "Windows", "Darwin", or "Linux"
        """
        # Try uname first (works on Linux/macOS)
        result = await self.execute_command("uname -s")
        if result.exit_code == 0 and result.stdout:
            uname = result.stdout.strip()
            if uname == "Darwin":
                return "Darwin"
            if uname == "Linux":
                return "Linux"

        # Check for Windows
        result = await self.execute_command("ver")
        if result.exit_code == 0 and result.stdout and "Windows" in result.stdout:
            return "Windows"

        # Default to Linux for Unix-like systems
        return "Linux"

    @abstractmethod
    async def execute(self, code: str) -> ExecutionResult:
        """Execute code and return result with metadata."""
        ...

    def get_fs(self) -> AsyncFileSystem:
        """Return an async fsspec filesystem for the environment.

        Use absolute paths with it: what relative ones refer to depends on the provider.

        Raises:
            NotImplementedError: If the provider has no filesystem access.
        """
        msg = "VFS is not supported"
        raise NotImplementedError(msg)

    async def spawn(
        self,
        command: str,
        args: list[str] | None = None,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        pty: PtySize | None = None,
    ) -> ProcessHandle:
        """Start a process inside the environment and return a handle to it.

        This is the low-level primitive process managers and terminals build on.
        Unlike `stream_command()`, no timeout is applied; the caller owns the
        process lifetime (use the handle as an async context manager).

        Args:
            command: Program to execute when `args` is given, otherwise a shell
                command line (pipes, redirects, etc. are supported)
            args: Program arguments; passed without shell interpretation
            cwd: Working directory (defaults to the environment's working directory)
            env: Additional environment variables, merged over the environment's own
            pty: Attach the process to a pseudo-terminal of this size. Requires
                `supports_pty`. Output then contains raw terminal escape sequences.

        Returns:
            Handle to the running process

        Raises:
            NotImplementedError: If the environment does not support spawning
                (see `supports_spawn`), or a PTY was requested without `supports_pty`
        """
        msg = f"{type(self).__name__} does not support spawn()"
        raise NotImplementedError(msg)

    def _check_spawn_pty(self, pty: PtySize | None) -> None:
        """Raise if a PTY was requested but the environment cannot provide one."""
        if pty is not None and not self.supports_pty:
            msg = f"{type(self).__name__} does not support PTY processes"
            raise NotImplementedError(msg)

    def get_pty_manager(self) -> PtyManagerProtocol:
        """Return a PTY manager for interactive terminal sessions.

        Environments with `supports_pty` get a `SpawnPtyManager`. Providers with a
        native PTY API that do not implement `spawn()` yet override this.

        Returns:
            A PtyManagerProtocol implementation for this environment.

        Raises:
            NotImplementedError: If PTY is not supported by this provider.
        """
        if not self.supports_pty:
            msg = f"{type(self).__name__} does not support PTY sessions"
            raise NotImplementedError(msg)
        if self._spawn_pty_manager is None:
            from exxec.spawn_pty_manager import SpawnPtyManager

            self._spawn_pty_manager = SpawnPtyManager(self)
        return self._spawn_pty_manager

    def _resolve_path(self, path: str) -> str:
        """Return the path for `get_fs()` of a path as a command would use it.

        Override where relative paths mean something else to the filesystem than to
        commands, which run in the environment's working directory.
        """
        return path

    async def set_file_content(self, path: str, content: str | bytes) -> None:
        """Set file content in the filesystem.

        Args:
            path: Path in the filesystem (relative: to the working directory)
            content: File content (str or bytes)
        """
        if isinstance(content, str):
            content = content.encode()
        await self.get_fs()._pipe_file(self._resolve_path(path), content)

    async def get_file_content(self, path: str) -> bytes:
        """Get file content from the filesystem.

        Args:
            path: Path in the filesystem (relative: to the working directory)

        Returns:
            File content as bytes
        """
        return await self.get_fs()._cat_file(self._resolve_path(path))  # type: ignore[no-any-return]

    @abstractmethod
    def stream_code(self, code: str) -> AsyncIterator[ExecutionEvent]:
        """Execute code and stream events (required).

        Output comes as `OutputEvent`s holding raw chunks: line breaks kept, chunk
        boundaries arbitrary (see `OutputEvent` for the full contract). Where the code
        runs in exxec's wrapper script, the wrapper's own result line is not part of the
        output (`parse_output.without_result_line()`), and an exception raised by the
        code ends the stream with a `ProcessErrorEvent` (its traceback as `error`).

        Args:
            code: Code to execute

        Yields:
            ExecutionEvent objects as they occur
        """
        ...

    @abstractmethod
    def stream_command(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> AsyncIterator[ExecutionEvent]:
        """Execute a terminal command and stream events (required).

        Output comes as `OutputEvent`s holding raw chunks: line breaks kept, chunk
        boundaries arbitrary (see `OutputEvent` for the full contract).

        Args:
            command: Terminal command to execute
            timeout: Command timeout in seconds. If None, uses default_command_timeout.
                If both are None, command runs without timeout.

        Yields:
            ExecutionEvent objects as they occur
        """
        ...

    async def execute_stream(self, code: str) -> AsyncIterator[str]:
        """Execute code and stream its output as it is produced.

        Default implementation delegates to stream_code() and filters OutputEvents.

        Args:
            code: Code to execute

        Yields:
            Raw output chunks (line breaks kept, chunk boundaries arbitrary; see
            `OutputEvent`)
        """
        from exxec.events import OutputEvent

        async for event in self.stream_code(code):
            if isinstance(event, OutputEvent):
                yield event.data

    @abstractmethod
    async def execute_command(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> ExecutionResult:
        """Execute a terminal command and return result with metadata.

        Args:
            command: Terminal command to execute
            timeout: Command timeout in seconds. If None, uses default_command_timeout.
                If both are None, command runs without timeout.

        Returns:
            ExecutionResult with command output and metadata
        """
        ...

    async def execute_command_stream(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> AsyncIterator[str]:
        """Execute a terminal command and stream its output as it is produced.

        Default implementation delegates to stream_command() and filters OutputEvents.

        Args:
            command: Terminal command to execute
            timeout: Command timeout in seconds. If None, uses default_command_timeout.
                If both are None, command runs without timeout.

        Yields:
            Raw output chunks (line breaks kept, chunk boundaries arbitrary; see
            `OutputEvent`)
        """
        from exxec.events import OutputEvent

        async for event in self.stream_command(command, timeout=timeout):
            if isinstance(event, OutputEvent):
                yield event.data

    @classmethod
    def _for_script(cls, metadata: ScriptMetadata, **kwargs: Any) -> Self:
        """Create the environment that runs a PEP 723 script."""
        return cls(dependencies=metadata.dependencies, **kwargs)

    async def _python_version(self) -> str | None:
        """Version of the Python that `execute()` uses, None if it can't be found out."""
        code = "import platform\n_result = platform.python_version()\nprint(_result)"
        result = await self.execute(code)
        # Not every provider returns `_result`
        lines = (result.stdout or str(result.result or "")).split()
        return next((line for line in lines if re.match(r"\d+\.\d+", line)), None)

    async def _check_script(self, metadata: ScriptMetadata) -> None:
        """Raise if the script asks for another Python version."""
        from exxec.pep723 import check_python_version

        if metadata.python_version and (version := await self._python_version()):
            check_python_version(metadata.python_version, "<script>", version)

    @classmethod
    async def execute_script(cls, script_content: str, **kwargs: Any) -> ExecutionResult:
        """Execute a PEP 723 script with automatic dependency management.

        Creates a new execution environment configured for the script's dependencies.

        Args:
            script_content: Python source code with PEP 723 metadata
            **kwargs: Additional keyword arguments for the execution environment

        Returns:
            ExecutionResult with script output and metadata

        Raises:
            ScriptError: If the script metadata is invalid or malformed
            DependencyError: If the environment's Python doesn't match `requires-python`, or
                a local script needs a package that can't be installed
        """
        from exxec.pep723 import parse_script_metadata

        metadata = parse_script_metadata(script_content)
        async with cls._for_script(metadata, **kwargs) as env:
            await env._check_script(metadata)
            return await env.execute(script_content)

    @classmethod
    async def execute_script_stream(cls, script_content: str, **kwargs: Any) -> AsyncIterator[str]:
        """Execute a PEP 723 script and stream output with dependency management.

        Creates a new execution environment configured for the script's dependencies.

        Args:
            script_content: Python source code with PEP 723 metadata
            **kwargs: Additional keyword arguments for the execution environment

        Yields:
            Raw output chunks (see `execute_stream()`)

        Raises:
            ScriptError: If the script metadata is invalid or malformed
            DependencyError: If the environment's Python doesn't match `requires-python`, or
                a local script needs a package that can't be installed
        """
        from exxec.pep723 import parse_script_metadata

        metadata = parse_script_metadata(script_content)
        async with cls._for_script(metadata, **kwargs) as env:
            await env._check_script(metadata)
            async for chunk in env.execute_stream(script_content):
                yield chunk
