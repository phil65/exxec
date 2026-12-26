"""Local execution environment that runs code locally."""

import asyncio
import codecs
import contextlib
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time
from typing import TYPE_CHECKING, Literal, Self

from anyenv.processes import create_process, create_shell_process

from exxec.base import ExecutionEnvironment, OSType
from exxec.events import OutputEvent, ProcessCompletedEvent, ProcessErrorEvent, ProcessStartedEvent
from exxec.local_provider.in_process import CodeOutcome, CodeRun, capture_output, not_captured
from exxec.local_provider.utils import find_executable, host_python
from exxec.log import get_logger
from exxec.models import ExecutionResult
from exxec.parse_output import (
    TYPESCRIPT_COMMAND,
    has_top_level_await,
    hides_result_line,
    parse_output,
    strip_result_line,
    wrap_code,
)


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator
    from contextlib import AbstractAsyncContextManager
    from types import TracebackType

    from fsspec.asyn import AsyncFileSystem  # type: ignore[import-untyped]

    from exxec.events import ExecutionEvent
    from exxec.models import Language, ServerInfo
    from exxec.pep723 import ScriptMetadata
    from exxec.process_handle import ProcessHandle
    from exxec.pty_manager import PtySize


logger = get_logger(__name__)
NEW_SESSION = sys.platform != "win32"
"""Start subprocesses in their own session, so a timeout can kill the whole group."""
_READ_CHUNK_SIZE = 65536
_MAX_CODE_ARGUMENT = 100_000
"""Longer TypeScript code goes through stdin. Linux allows 128 KiB for one argument, and tsx
hands the code on as one, a bit longer."""

PYTHON_EXECUTABLES = [
    "python3",
    "python",
    "python3.13",
    "python3.12",
    "python3.11",
    "python3.14",
]


def _decode(data: bytes | None) -> str:
    return data.decode(errors="replace") if data else ""


# Cleanups run as tasks (shielded from the caller's cancellation); strong refs here.
_cleanups: set[asyncio.Task[None]] = set()


async def _kill_process_group(
    process: asyncio.subprocess.Process, grace: float = 1.0, *, leftovers: bool = True
) -> None:
    """Terminate a process started with `NEW_SESSION` and everything in its group.

    Sends TERM to the group, then KILL after `grace` seconds (members that outlive the
    leader get the whole grace period), and reaps the process. With `leftovers=False`
    a process that already exited is left alone, and so are its background children
    (a finished command's; they end with the environment). The cleanup finishes even
    if the caller is cancelled meanwhile.
    """
    if process.returncode is not None and not leftovers:
        return
    task = asyncio.ensure_future(_end_process_group(process, grace))
    _cleanups.add(task)
    task.add_done_callback(_cleanups.discard)
    await asyncio.shield(task)


async def _end_process_group(process: asyncio.subprocess.Process, grace: float) -> None:
    from exxec.local_provider.process_handle import _kill_tree_windows, wait_for_exit

    if sys.platform == "win32":
        if process.returncode is None:
            await _kill_tree_windows(process)
    else:
        # Polls the group, leader included; KILLs only a group that still has members
        # (an empty group's id may already name an unrelated one).
        await _kill_process_groups({process.pid}, grace)
    if process.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
    await wait_for_exit(process)


async def _kill_process_groups(pgids: set[int], grace: float) -> None:
    """Terminate whole process groups whose leaders may have exited: TERM, then KILL.

    The members aren't necessarily our children, so their exit is polled.
    """
    import signal

    from exxec.local_provider.process_handle import _group_alive, _signal_group

    alive = {pgid for pgid in pgids if _group_alive(pgid)}
    for pgid in alive:
        _signal_group(pgid, signal.SIGTERM)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + grace
    while alive := {pgid for pgid in alive if _group_alive(pgid)}:
        if loop.time() >= deadline:
            for pgid in alive:
                _signal_group(pgid, signal.SIGKILL)
            return
        await asyncio.sleep(0.05)


def _platform_os_type() -> OSType:
    """Map `platform.system()` to the supported OS types (other Unixes count as Linux)."""
    match platform.system():
        case "Windows":
            return "Windows"
        case "Darwin":
            return "Darwin"
        case _:
            return "Linux"


class LocalExecutionEnvironment(ExecutionEnvironment):
    """Executes code in the same process or isolated subprocess.

    In the same process (the default), code runs in a thread. After a timeout, an async
    `main()` is cancelled, while synchronous code can't be stopped and goes on. Code that
    only works in the main thread, like `signal.signal()`, needs `isolated=True`.

    On POSIX every process it starts leads its own session; leaving the environment ends
    all those process groups, also those of commands that already finished (their
    background children). Nothing started here outlives the environment.
    """

    supports_spawn = True
    supports_pty = sys.platform != "win32"

    def __init__(
        self,
        lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
        dependencies: list[str] | None = None,
        default_command_timeout: float | None = 30.0,
        isolated: bool = False,
        executable: str | None = None,
        language: Language = "python",
        root_path: str | None = None,
        cwd: str | None = None,
        env_vars: dict[str, str] | None = None,
        inherit_env: bool = False,
    ) -> None:
        """Initialize local environment.

        Args:
            lifespan_handler: Async context manager for tool server (optional)
            dependencies: Python packages to `pip install` in isolated mode (npm packages
                are not installed)
            default_command_timeout: Default timeout for command execution in seconds.
                If None, commands run without timeout unless explicitly specified.
            isolated: If True, run code in subprocess; if False, run in same process
            executable: Executable to use for isolated mode (if None, auto-detect)
            language: Programming language to use (for isolated mode)
            root_path: Path to become to root of the filesystem
            cwd: Working directory for the environment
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
        self.isolated = isolated
        self.language: Language = language
        self.executable = executable or (find_executable(language) if isolated else None)
        self.process: asyncio.subprocess.Process | None = None
        """The last started isolated process (kept for compatibility)."""
        self._processes: set[asyncio.subprocess.Process] = set()
        self._process_groups: set[int] = set()
        """Process groups started here (each process starts its own session): all of
        them, with whatever they left running, end when the environment closes."""
        self._own_packages = False
        """Install the dependencies for this environment only, not into the interpreter."""
        self._packages_dir: tempfile.TemporaryDirectory[str] | None = None
        self.root_path = root_path
        # Local provider knows OS statically
        self._os_type = _platform_os_type()

    async def __aenter__(self) -> Self:
        # Start tool server via base class
        await super().__aenter__()
        async with self._cleanup_on_error():
            # Install dependencies if specified and in isolated mode
            if (
                self.isolated
                and self.dependencies
                and self.language == "python"
                and self.executable
            ):
                # The dependency list is the environment's own configuration, so this runs
                # outside a sandbox.
                if self._own_packages:
                    await self._install_own_packages()
                # Into the interpreter that runs the code
                elif error := await self._install_dependencies():
                    # Don't fail: the code might still work
                    logger.warning("Installing %s failed: %s", self.dependencies, error)
            elif self.dependencies and self.language != "python":
                # Not into the user's own project
                logger.warning(
                    "npm packages are not installed locally, the code has to find them: %s",
                    self.dependencies,
                )
        return self

    async def _install_dependencies(self) -> str | None:
        try:
            pip = await asyncio.to_thread(self._pip_command)
        except RuntimeError as e:
            return str(e)
        return await self._run_installer([*pip, "install", *self.dependencies])

    async def _run_installer(self, argv: list[str]) -> str | None:
        """Run a package installer; returns why it failed, None if it didn't."""
        try:
            process = await create_process(
                *argv,
                stdout="pipe",
                stderr="pipe",
                env=self._pip_env(),
                start_new_session=NEW_SESSION,
            )
            self._track_group(process.pid)
            try:
                _, stderr = await asyncio.wait_for(
                    process.communicate(), timeout=self.default_command_timeout
                )
            finally:
                await _kill_process_group(process)
        except TimeoutError:
            return f"timed out after {self.default_command_timeout} seconds"
        except Exception as e:  # noqa: BLE001
            return str(e)
        if process.returncode:
            return _decode(stderr).strip() or f"exit code {process.returncode}"
        return None

    async def _install_own_packages(self) -> None:
        """Install the dependencies where only the processes of this environment find them.

        Raises:
            DependencyError: If that fails and a dependency isn't installed in any version
        """
        from exxec.pep723 import DependencyError, missing_dependencies

        assert self.executable
        self._packages_dir = tempfile.TemporaryDirectory(
            prefix="exxec-packages-", ignore_cleanup_errors=True
        )
        options = ["--target", self._packages_dir.name, *self.dependencies]
        error = await self._run_installer([
            *self._pip_command(),
            "install",
            "--no-compile",
            *options,
        ])
        # Virtual environments made by uv have no pip
        if error and "No module named pip" in error and (uv := shutil.which("uv")):
            uv_install = [uv, "pip", "install", "--python", self.executable]
            error = await self._run_installer([*uv_install, *options])
        if error is None:
            return
        await self._remove_packages()
        if absent := missing_dependencies(self.dependencies, any_version=True):
            msg = f"Installing {', '.join(absent)} failed: {error}"
            raise DependencyError(msg)
        # The code might still work with the versions the host program has
        logger.warning("Installing %s failed: %s", self.dependencies, error)

    async def _remove_packages(self) -> None:
        packages_dir, self._packages_dir = self._packages_dir, None
        if packages_dir is not None:
            await asyncio.to_thread(packages_dir.cleanup)

    def get_env(self) -> dict[str, str] | None:
        """Environment variables of the processes, with the packages installed for them."""
        env = super().get_env()
        if self._packages_dir is None:
            return env
        env = dict(os.environ) if env is None else env
        packages = self._packages_dir.name
        python_path = [packages, *filter(None, [env.get("PYTHONPATH")])]
        path = [os.path.join(packages, "bin"), env.get("PATH", os.defpath)]  # noqa: PTH118
        return {**env, "PYTHONPATH": os.pathsep.join(python_path), "PATH": os.pathsep.join(path)}

    async def _close_sandbox(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """End everything that was started here and is still running.

        The process manager and the PTY sessions have ended theirs before: a terminal
        must be hung up, since an interactive shell ignores TERM and passes only a hangup
        on to its background jobs (which are in process groups of their own).
        """
        try:
            # All at once: the grace periods run in parallel, not one after another.
            processes, self._processes = list(self._processes), set()
            await asyncio.gather(*(_kill_process_group(p, grace=5.0) for p in processes))
            # Including the groups of commands that already finished: their background
            # children would otherwise outlive the environment.
            await _kill_process_groups(self._process_groups, grace=5.0)
            self._process_groups.clear()
        finally:
            await self._remove_packages()

    def _pip_command(self) -> list[str]:
        """Program and arguments that start pip for the interpreter running the code."""
        assert self.executable
        return [self.executable, "-m", "pip"]

    def _pip_env(self) -> dict[str, str] | None:
        """Environment variables for pip, None for the ones of this process."""
        return None

    def _track_group(self, pid: int) -> None:
        """Remember the process group a new session leader `pid` heads.

        Groups left empty are dropped first: their id is free again and could be
        reused by an unrelated group.
        """
        if not NEW_SESSION:
            return
        from exxec.local_provider.process_handle import _group_alive

        # In place: the filesystem's synchronous methods get here from another thread.
        for group in tuple(self._process_groups):
            if not _group_alive(group):
                self._process_groups.discard(group)
        self._process_groups.add(pid)

    def get_fs(self) -> AsyncFileSystem:
        """Return an AsyncLocalFileSystem for the current working directory."""
        from fsspec.implementations.dirfs import DirFileSystem  # type: ignore[import-untyped]
        from upathtools.filesystems import AsyncLocalFileSystem

        fs = AsyncLocalFileSystem()
        if self.root_path:
            return DirFileSystem(self.root_path, fs)
        return fs

    def _resolve_path(self, path: str) -> str:
        if not self.cwd or self.root_path or path.startswith("~") or "://" in path:
            return path
        return str(Path(self.cwd).absolute() / path)

    async def execute(self, code: str) -> ExecutionResult:
        """Execute code in same process or isolated subprocess."""
        if self.isolated:
            return await self._execute_subprocess(code)
        return await self._execute_local(code)

    async def _execute_local(self, code: str) -> ExecutionResult:
        """Execute code in a thread of the current process."""
        start_time = time.time()
        try:
            with not_captured():
                outcome = await CodeRun(code).run(self.default_command_timeout)
        except TimeoutError as e:
            return ExecutionResult.failed(e, start_time)
        if outcome.error is not None:
            result = ExecutionResult.failed(outcome.error, start_time)
            result.exit_code = outcome.exit_code
            return result
        duration = time.time() - start_time
        return ExecutionResult(result=outcome.result, duration=duration, success=True)

    async def _start_code_process(
        self, code: str, *, stderr: Literal["pipe", "stdout"]
    ) -> tuple[asyncio.subprocess.Process, bytes]:
        """Start the interpreter for isolated code, through `wrap_argv()` (sandboxes).

        Returns:
            The process, and what it has to get on stdin
        """
        script = wrap_code(code, self.language)
        arguments = self._get_code_arguments(code, script)
        process = await create_process(
            *self.wrap_argv([*self._get_subprocess_args(), *arguments]),
            stdin="pipe",
            stdout="pipe",
            stderr=stderr,
            cwd=self.cwd,
            env=self.get_env(),
            start_new_session=NEW_SESSION,
        )
        self._track_group(process.pid)
        self.process = process
        self._processes.add(process)
        return process, b"" if arguments else script.encode()

    async def _finish_process(
        self, process: asyncio.subprocess.Process, *, finished: bool = False
    ) -> None:
        """Kill what's left of a process (timeout, cancellation) and forget it.

        A `finished` process's background children stay (until the environment ends).
        """
        try:
            await _kill_process_group(process, leftovers=not finished)
        finally:
            self._processes.discard(process)

    async def _execute_subprocess(self, code: str) -> ExecutionResult:
        """Execute code in subprocess with communication via stdin/stdout."""
        start_time = time.time()
        process: asyncio.subprocess.Process | None = None
        finished = False
        try:
            process, stdin_data = await self._start_code_process(code, stderr="pipe")
            try:
                stdout_data, stderr_data = await asyncio.wait_for(
                    process.communicate(stdin_data),
                    timeout=self.default_command_timeout,
                )
                finished = True
            except TimeoutError:
                msg = f"Execution timed out after {self.default_command_timeout} seconds"
                return ExecutionResult.failed(TimeoutError(msg), start_time)
            stdout = _decode(stdout_data)
            stderr = _decode(stderr_data)
            if process.returncode == 0:
                execution_result, error_info = parse_output(stdout)
                stdout = strip_result_line(stdout)
                if error_info is None:
                    return ExecutionResult(
                        result=execution_result,
                        duration=time.time() - start_time,
                        success=True,
                        exit_code=process.returncode,
                        stdout=stdout,
                        stderr=stderr,
                    )
                return ExecutionResult(
                    result=None,
                    duration=time.time() - start_time,
                    success=False,
                    error=error_info.get("error", "Subprocess execution failed"),
                    error_type=error_info.get("type", "SubprocessError"),
                    exit_code=process.returncode,
                    stdout=stdout,
                    stderr=stderr,
                )
            return ExecutionResult(
                result=None,
                duration=time.time() - start_time,
                success=False,
                error=stderr or "Subprocess execution failed",
                error_type="SubprocessError",
                exit_code=process.returncode,
                stdout=stdout,
                stderr=stderr,
            )

        except Exception as e:  # noqa: BLE001
            return ExecutionResult.failed(e, start_time)
        finally:
            if process is not None:
                await self._finish_process(process, finished=finished)

    def _get_subprocess_args(self) -> list[str]:
        """Get subprocess arguments based on language."""
        if not self.executable:
            msg = "No executable found for subprocess execution"
            raise RuntimeError(msg)

        match self.language:
            case "python":
                return [self.executable]
            case "javascript":
                return [self.executable]
            case "typescript":
                return ["tsx"] if shutil.which("tsx") else [*TYPESCRIPT_COMMAND]
            case _:
                return [self.executable]

    def _get_code_arguments(self, code: str, script: str) -> list[str]:
        """Return the arguments that hand over the script, if it doesn't go through stdin.

        tsx doesn't translate code from stdin: Node gets it as it is, and knows simple types
        at most (since 22.18). As with stdin, imports are relative to the working directory.
        """
        if self.language != "typescript":
            return []
        if len(script.encode("ascii", "backslashreplace")) > _MAX_CODE_ARGUMENT:
            return []
        # Like Node: a script (CommonJS) unless it has to be a module
        is_module = has_top_level_await(code) or "import.meta" in code
        options = ["--input-type=module"] if is_module else []
        return [*options, "--eval", script]

    def wrap_command(self, command: str) -> str:
        """Wrap a shell command before execution.

        Subclasses can override to add sandboxing, containers, etc.
        Default implementation returns command unchanged.

        Args:
            command: Shell command to wrap

        Returns:
            Wrapped command string
        """
        return command

    def wrap_argv(self, argv: list[str]) -> list[str]:
        """Wrap a program invocation (argv form) before direct execution.

        Counterpart of `wrap_command` for processes executed without a shell.
        Subclasses adding sandboxing must override both.
        Default implementation returns argv unchanged.

        Args:
            argv: Program and arguments

        Returns:
            Wrapped argv
        """
        return argv

    @classmethod
    def _for_script(cls, metadata: ScriptMetadata, **kwargs: object) -> Self:
        """Create the environment that runs a PEP 723 script.

        Dependencies are only installed for isolated code. So a script with dependencies
        that this process doesn't have runs isolated, unless the caller decides on it: with
        this process's interpreter and variables, and packages of its own on top.
        """
        from exxec.pep723 import missing_dependencies

        env = super()._for_script(metadata, **kwargs)
        if env.isolated or not (missing := missing_dependencies(metadata.dependencies)):
            return env
        if "isolated" not in kwargs:
            if env.language == "python":
                kwargs["executable"] = env.executable or host_python()
            kwargs.setdefault("inherit_env", True)
            env = super()._for_script(metadata, isolated=True, **kwargs)
            env._own_packages = True
            return env
        logger.warning("Not installed, since the script doesn't run isolated: %s", missing)
        return env

    async def _python_version(self) -> str | None:
        return await super()._python_version() if self.isolated else platform.python_version()

    async def spawn(
        self,
        command: str,
        args: list[str] | None = None,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        pty: PtySize | None = None,
    ) -> ProcessHandle:
        """Start a local process and return a handle to it.

        With `args`, the program is executed directly after `wrap_argv()`;
        otherwise `command` runs as a shell command line after `wrap_command()`.
        Both hooks keep sandboxing subclasses in effect.

        Args:
            command: Program (with `args`) or shell command line (without)
            args: Program arguments
            cwd: Working directory (defaults to the environment's cwd)
            env: Additional environment variables
            pty: Attach to a pseudo-terminal of this size (POSIX only)

        Returns:
            Handle to the running process
        """
        from exxec.local_provider.process_handle import (
            LocalPipeProcessHandle,
            LocalPtyProcessHandle,
        )

        self._check_spawn_pty(pty)
        work_dir = cwd or self.cwd
        base_env = self.get_env()
        if pty is not None:
            pty_env = {**(base_env if base_env is not None else os.environ), **(env or {})}
            pty_env.setdefault("TERM", "xterm-256color")
            if args:
                argv = self.wrap_argv([command, *args])
            else:
                argv = ["/bin/sh", "-c", self.wrap_command(command)]
            handle: ProcessHandle = await LocalPtyProcessHandle.start(
                argv, cwd=work_dir, env=pty_env, size=pty
            )
        else:
            pipe_env = (
                {**(base_env if base_env is not None else os.environ), **env} if env else base_env
            )
            if args:
                handle = await LocalPipeProcessHandle.start(
                    self.wrap_argv([command, *args]), None, cwd=work_dir, env=pipe_env
                )
            else:
                handle = await LocalPipeProcessHandle.start(
                    None, self.wrap_command(command), cwd=work_dir, env=pipe_env
                )
        if handle.pid is not None:
            self._track_group(handle.pid)
        return handle

    async def execute_command(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> ExecutionResult:
        """Execute a shell command and return result with metadata."""
        start_time = time.time()
        command = self.wrap_command(command)
        effective_timeout = timeout if timeout is not None else self.default_command_timeout

        try:
            process = await create_shell_process(
                command,
                stdin="devnull",  # not the host's own input
                stdout="pipe",
                stderr="pipe",
                cwd=self.cwd,
                env=self.get_env(),
                start_new_session=NEW_SESSION,
            )
        except Exception as e:  # noqa: BLE001
            return ExecutionResult.failed(e, start_time)
        self._track_group(process.pid)
        finished = False
        try:
            stdout_data, stderr_data = await asyncio.wait_for(
                process.communicate(), timeout=effective_timeout
            )
            finished = True
        except TimeoutError:
            msg = f"Command timed out after {effective_timeout} seconds"
            return ExecutionResult.failed(TimeoutError(msg), start_time)
        except Exception as e:  # noqa: BLE001
            return ExecutionResult.failed(e, start_time)
        finally:
            # On timeout or cancellation: the shell and everything it started.
            await _kill_process_group(process, leftovers=not finished)

        stdout = _decode(stdout_data)
        stderr = _decode(stderr_data)
        success = process.returncode == 0
        return ExecutionResult(
            result=stdout if success else None,
            duration=time.time() - start_time,
            success=success,
            error=stderr if not success else None,
            error_type="CommandError" if not success else None,
            stdout=stdout,
            stderr=stderr,
            exit_code=process.returncode,
        )

    async def stream_code(self, code: str) -> AsyncIterator[ExecutionEvent]:
        """Execute code and stream events."""
        from exxec.events import ProcessErrorEvent

        process_id = f"local_{id(self)}"
        yield ProcessStartedEvent(process_id=process_id, command=f"execute({len(code)} chars)")

        try:
            if self.isolated:
                async for event in self._stream_code_subprocess(code, process_id):
                    yield event
            else:
                events = self._stream_code_local(code, process_id)
                # Closing this stream ends the code right away
                async with contextlib.aclosing(events):
                    async for event in events:
                        yield event
        except Exception as e:  # noqa: BLE001
            yield ProcessErrorEvent.failed(e, process_id=process_id)

    @hides_result_line
    async def _stream_code_subprocess(
        self, code: str, process_id: str
    ) -> AsyncIterator[ExecutionEvent]:
        """Execute code in subprocess and stream events."""
        from exxec.local_provider.process_handle import wait_for_exit

        try:
            process, stdin_data = await self._start_code_process(code, stderr="stdout")
        except Exception as e:  # noqa: BLE001
            yield ProcessErrorEvent.failed(e, process_id=process_id)
            return
        finished = False
        timeout = self.default_command_timeout
        try:
            if process.stdin:
                process.stdin.write(stdin_data)
                process.stdin.close()

            # One deadline for the whole run: steady output doesn't extend it. (No
            # timeout scope: it would span the yields and cancel the consumer.)
            loop = asyncio.get_running_loop()
            deadline = None if timeout is None else loop.time() + timeout

            def left() -> float | None:
                return None if deadline is None else max(0.0, deadline - loop.time())

            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            try:
                while process.stdout:
                    raw = await asyncio.wait_for(process.stdout.read(_READ_CHUNK_SIZE), left())
                    if data := decoder.decode(raw, final=not raw):
                        yield OutputEvent(process_id=process_id, data=data, stream="combined")
                    if not raw:
                        break
                exit_code = await asyncio.wait_for(wait_for_exit(process), left())
            except TimeoutError:
                await _kill_process_group(process)
                yield ProcessErrorEvent(
                    process_id=process_id,
                    error=f"Process timed out after {timeout} seconds",
                    error_type="TimeoutError",
                    exit_code=1,
                )
                return
            finished = True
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
            await self._finish_process(process, finished=finished)

    async def _stream_code_local(
        self, code: str, process_id: str
    ) -> AsyncGenerator[ExecutionEvent]:
        """Execute code in a thread of the current process and stream events."""
        output_queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def execute_code() -> CodeOutcome:
            try:
                with capture_output(output_queue):
                    outcome = await CodeRun(code).run(self.default_command_timeout)
                    if outcome.result is not None:
                        print(f"Result: {outcome.result}")
                    return outcome
            finally:
                output_queue.put_nowait(None)  # end of output

        execute_task = asyncio.create_task(execute_code())
        try:
            while (chunk := await output_queue.get()) is not None:
                yield OutputEvent(process_id=process_id, data=chunk, stream="combined")
            outcome = await execute_task
        except Exception as e:  # noqa: BLE001
            yield ProcessErrorEvent.failed(e, process_id=process_id)
        else:
            if outcome.error is None:
                yield ProcessCompletedEvent(process_id=process_id, exit_code=0)
            else:
                yield ProcessErrorEvent.failed(outcome.error, process_id, outcome.exit_code)
        finally:
            # A closed stream ends the code (synchronous code can only be left alone).
            execute_task.cancel()
            await asyncio.gather(execute_task, return_exceptions=True)

    async def stream_command(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> AsyncIterator[ExecutionEvent]:
        """Execute a shell command and stream its output as it is produced.

        The command runs via `spawn()`, i.e. wrapped by `wrap_command()`, in the
        environment's cwd and in its own process group. Closing or cancelling the
        stream terminates the process.

        Args:
            command: Shell command line
            timeout: Total time limit in seconds (defaults to `default_command_timeout`;
                no limit if both are None). On expiry the process group is killed.

        Yields:
            Started, output (raw chunks, see `OutputEvent`) and completed/error events
        """
        from exxec.spawn_stream import stream_command_via_spawn

        async for event in stream_command_via_spawn(
            self,
            command,
            timeout=timeout,
            process_id=f"local_cmd_{id(self)}",
            display_command=self.wrap_command(command),
        ):
            yield event


if __name__ == "__main__":
    import asyncio

    provider = LocalExecutionEnvironment()

    async def main() -> None:
        """Example."""
        async for chunk in provider.execute_command_stream("ls -l"):
            print(chunk, end="")

    asyncio.run(main())
