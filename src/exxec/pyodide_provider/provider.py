"""Pyodide execution environment using Deno subprocess with JSON-RPC protocol."""

import ast
import asyncio
import contextlib
import shutil
import time
from typing import TYPE_CHECKING, Any, Self

from anyenv.processes import create_process
from upathtools.filesystems.sandbox_filesystems.pyodide_fs import PyodideFS, build_command

from exxec.base import ExecutionEnvironment
from exxec.events import OutputEvent, ProcessCompletedEvent, ProcessErrorEvent, ProcessStartedEvent
from exxec.log import get_logger
from exxec.models import ExecutionResult
from exxec.parse_output import PYTHON_RUNNER


if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator
    from contextlib import AbstractAsyncContextManager
    from types import TracebackType

    from upathtools.filesystems.sandbox_filesystems.pyodide_fs import PyodideMethod

    from exxec.events import ExecutionEvent
    from exxec.models import ServerInfo


logger = get_logger(__name__)

_PYODIDE_RUNNER = (
    PYTHON_RUNNER
    + """
async def run_in_session(source, namespace, defines_main):
    # Like run_script(), but an event loop is running already and `await` is allowed
    run = Run(namespace)
    code = run.compiled(source, "<exec>", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    namespace[TRACK] = run.track
    try:
        waiting = eval(code, namespace)
        if waiting is not None:
            await waiting
        # Not the main() of earlier code in this session
        return await run.result() if defines_main else namespace.get("_result")
    except SystemExit as e:
        if exit_status(e) != 0:
            raise
    finally:
        namespace.pop(TRACK, None)
"""
)


def _run_in_session(code: str, tree: ast.Module, *, defines_main: bool) -> str:
    """Code that runs `code` in the session's namespace and ends with its result.

    `main()` is called unless the code does that itself, as in the other environments.
    """
    imported: dict[str, None] = {}  # in order, for packages the server installs
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(dict.fromkeys(alias.name for alias in node.names))
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            imported[node.module] = None
    # Not run: the server looks here for missing packages, not into the string below
    imports = f"if False:\n    import {', '.join(imported)}\n" if imported else ""
    runner = f"{_PYODIDE_RUNNER}\nrunning = run_in_session(source, namespace, {defines_main})"
    return f"""{imports}
def _exxec_run():
    names = {{"__name__": "exxec_runner", "source": {code!r}, "namespace": globals()}}
    del names["namespace"]["_exxec_run"]
    exec({runner!r}, names)
    return names["running"]
await _exxec_run()
"""


def _assigns_name_at_module_level(nodes: list[ast.stmt], target: str) -> bool:
    """Whether module-level statements (skipping nested defs/classes) store to `target`."""
    stack: list[ast.AST] = list(nodes)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.Name) and node.id == target and isinstance(node.ctx, ast.Store):
            return True
        stack.extend(ast.iter_child_nodes(node))
    return False


def _prepare_pyodide_code(code: str) -> str:
    """Make `main()` or `_result` the result when `code` defines one of them.

    Snippets that do neither are returned unchanged so Pyodide's last-expression result,
    session persistence, and `autoInstallImports` work unaltered.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    defines_main = any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "main"
        for node in tree.body
    )
    if defines_main or _assigns_name_at_module_level(tree.body, "_result"):
        return _run_in_session(code, tree, defines_main=defines_main)
    return code


class PyodideExecutionEnvironment(ExecutionEnvironment):
    """Execute Python code in a sandboxed Pyodide/WASM environment via Deno.

    This environment provides:
    - Secure sandboxed execution (Deno + WASM isolation)
    - Persistent state within a session (no serialization needed)
    - Configurable permissions for network, filesystem, etc.
    - Auto-installation of pure Python packages via micropip

    Limitations:
    - Only pure Python packages work (no C extensions)
    - No real shell command support (WASM limitation)
    - ~2-3s startup time for Pyodide initialization
    - Running code can't be interrupted: when `execute()` times out or is cancelled, or
      `stream_code()` is closed before its end, the server is killed. The next request
      starts a new one, without the variables, files and packages of the old session
      (`dependencies` are installed again).
    """

    def __init__(
        self,
        lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
        dependencies: list[str] | None = None,
        *,
        timeout: float = 30.0,
        startup_timeout: float = 60.0,
        allow_net: bool | list[str] = True,
        allow_read: bool | list[str] = False,
        allow_write: bool | list[str] = False,
        allow_env: bool | list[str] = False,
        allow_run: bool | list[str] = False,
        allow_ffi: bool | list[str] = False,
        deno_executable: str | None = None,
        cwd: str | None = None,
        env_vars: dict[str, str] | None = None,
        inherit_env: bool = False,
        default_command_timeout: float | None = None,
    ) -> None:
        """Initialize Pyodide environment.

        Args:
            lifespan_handler: Async context manager for tool server (optional)
            dependencies: List of Python packages to pre-install via micropip
            timeout: Execution timeout in seconds (from the start of the code: waiting for
                an earlier call or a restart of the server doesn't count)
            startup_timeout: Timeout for Pyodide initialization
            allow_net: Network access (True=all, list=specific hosts, False=none)
            allow_read: File read access
            allow_write: File write access
            allow_env: Environment variable access
            allow_run: Subprocess execution (limited in WASM)
            allow_ffi: Foreign function interface access
            deno_executable: Path to deno executable (auto-detected if None)
            cwd: Working directory for the sandbox
            env_vars: Environment variables (limited support in WASM)
            inherit_env: If True, inherit environment variables from os.environ
            default_command_timeout: Default timeout for command execution (limited in WASM)
        """
        super().__init__(
            lifespan_handler=lifespan_handler,
            dependencies=dependencies,
            cwd=cwd,
            env_vars=env_vars,
            inherit_env=inherit_env,
            default_command_timeout=default_command_timeout,
        )
        self.timeout = timeout
        self.startup_timeout = startup_timeout
        self.allow_net = allow_net
        self.allow_read = allow_read
        self.allow_write = allow_write
        self.allow_env = allow_env
        self.allow_run = allow_run
        self.allow_ffi = allow_ffi
        self.deno_executable = deno_executable or shutil.which("deno")

        self._process: asyncio.subprocess.Process | None = None
        self._ready = False
        self._interrupted = False
        """The server was killed in the middle of a request: the next one needs a new server."""
        self._request_id = 0
        self._lock = asyncio.Lock()
        # Pyodide emulates a Linux-like environment
        self._os_type = "Linux"

    async def __aenter__(self) -> Self:
        """Start the Deno/Pyodide server process."""
        await super().__aenter__()
        async with self._cleanup_on_error():
            await self._start_server()
        return self

    async def _start_server(self) -> None:
        """Start the server process, wait until it is ready and install the dependencies."""
        import anyenv

        if not self.deno_executable:
            msg = "Deno executable not found. Install from https://deno.land"
            raise RuntimeError(msg)
        cmd = build_command(
            self.deno_executable,
            allow_net=self.allow_net,
            allow_read=self.allow_read,
            allow_write=self.allow_write,
            allow_env=self.allow_env,
            allow_run=self.allow_run,
            allow_ffi=self.allow_ffi,
        )
        self._process = await create_process(*cmd, stdin="pipe", stdout="pipe", stderr="pipe")
        # Wait for ready signal
        try:
            ready_line = await asyncio.wait_for(self._read_line(), timeout=self.startup_timeout)
        except TimeoutError as e:
            msg = f"Pyodide initialization timed out after {self.startup_timeout}s"
            raise RuntimeError(msg) from e
        ready_msg = anyenv.load_json(ready_line, return_type=dict)
        if not ready_msg.get("ready"):
            msg = f"Unexpected startup message: {ready_msg}"
            raise RuntimeError(msg)
        self._ready = True
        # Pre-install dependencies if specified
        if self.dependencies:
            await self._request("install", {"packages": self.dependencies})

    async def _ensure_server(self) -> None:
        """Replace a server that was killed in the middle of a request."""
        if self._interrupted:
            await self._kill_process()
            await self._start_server()
            self._interrupted = False

    def _interrupt(self) -> None:
        """Kill the server, the only way to end code that is running there.

        Doesn't wait for the process to exit, so it can be used while cancelled.
        """
        logger.warning("Killing the Pyodide server to end running code: its state is lost")
        self._interrupted = True
        self._ready = False
        if self._process is not None and self._process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self._process.kill()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Shutdown the Deno/Pyodide server."""
        try:
            ready, self._ready = self._ready, False
            self._interrupted = False
            if self._process is not None:
                if ready and self._process.returncode is None:
                    try:
                        await asyncio.wait_for(self._send_request("shutdown", {}), timeout=5.0)
                    except Exception:
                        logger.warning("Failed to send Pyodide shutdown request", exc_info=True)
                await self._kill_process()
        finally:
            await super().__aexit__(exc_type, exc_val, exc_tb)

    async def _kill_process(self) -> None:
        """Forcefully kill the subprocess."""
        if self._process is not None:
            process, self._process = self._process, None
            if process.returncode is not None:
                return
            try:
                with contextlib.suppress(ProcessLookupError):
                    process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), timeout=2.0)
                except TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        process.kill()
                    await process.wait()
            except Exception:
                logger.warning("Failed to terminate Pyodide process", exc_info=True)

    async def _read_line(self) -> str:
        """Read a single line from stdout."""
        if not self._process or not self._process.stdout:
            msg = "Process not running"
            raise RuntimeError(msg)

        line = await self._process.stdout.readline()
        if not line:
            # Process died - check stderr for error
            if self._process.stderr:
                stderr = await self._process.stderr.read()
                msg = f"Process died unexpectedly: {stderr.decode()}"
                raise RuntimeError(msg)
            msg = "Process died unexpectedly"
            raise RuntimeError(msg)

        return line.decode().strip()

    async def _write_request(self, method: str, params: dict[str, Any]) -> int:
        """Send a JSON-RPC request and return its ID."""
        import anyenv

        if not self._process or not self._process.stdin:
            msg = "Process not running"
            raise RuntimeError(msg)

        self._request_id += 1
        request = {"id": self._request_id, "method": method, "params": params}
        request_line = anyenv.dump_json(request) + "\n"
        self._process.stdin.write(request_line.encode())  # Send request
        await self._process.stdin.drain()
        return self._request_id

    async def _read_message(self, request_id: int) -> dict[str, Any]:
        """Read the next message that belongs to a request.

        Skips the ones that are left from earlier requests nobody waited for to the end
        (e.g. a cancelled filesystem call).
        """
        import anyenv

        while True:
            message = anyenv.load_json(await self._read_line(), return_type=dict)
            # The server answers a request it can't parse with ID -1
            if message.get("id") in (request_id, -1):
                return message

    async def _request(self, method: str, params: dict[str, Any]) -> Any:
        """Send a JSON-RPC request and wait for the response (the caller holds the lock)."""
        response = await self._read_message(await self._write_request(method, params))
        if error := response.get("error"):
            msg = f"{error.get('type', 'Error')}: {error.get('message', 'Unknown')}"
            raise RuntimeError(msg)
        return response.get("result", {})

    async def _send_request(self, method: str, params: dict[str, Any]) -> Any:
        """Send a JSON-RPC request and wait for response."""
        async with self._lock:
            await self._ensure_server()
            return await self._request(method, params)

    async def _stream_request(
        self,
        method: str,
        params: dict[str, Any],
    ) -> AsyncGenerator[dict[str, Any]]:
        """Send a streaming request and yield events."""
        async with self._lock:
            await self._ensure_server()
            finished = False
            try:
                request_id = await self._write_request(method, params)
                # Read events until completion or error
                while not finished:
                    response = await self._read_message(request_id)
                    if "error" in response:
                        error = response["error"]
                        finished = True
                        yield {
                            "type": "error",
                            "error": error.get("message", "Unknown"),
                            "error_type": error.get("type", "Error"),
                        }
                    elif "event" in response:
                        event = response["event"]
                        finished = event.get("type") in ("completed", "error")
                        yield event
            except GeneratorExit, asyncio.CancelledError:
                if not finished:
                    self._interrupt()
                raise

    async def execute(self, code: str) -> ExecutionResult:
        """Execute Python code in the Pyodide environment."""
        start_time = time.time()
        try:
            async with self._lock:
                await self._ensure_server()
                try:
                    async with asyncio.timeout(self.timeout):
                        prepared = _prepare_pyodide_code(code)
                        result = await self._request("execute", {"code": prepared})
                except TimeoutError, asyncio.CancelledError:
                    self._interrupt()
                    raise
            return ExecutionResult(
                result=result.get("result"),
                duration=result.get("duration", time.time() - start_time),
                success=result.get("success", False),
                error=result.get("stderr") if not result.get("success") else None,
                error_type="ExecutionError" if not result.get("success") else None,
                stdout=result.get("stdout"),
                stderr=result.get("stderr"),
            )
        except TimeoutError:
            return ExecutionResult(
                result=None,
                duration=time.time() - start_time,
                success=False,
                error=f"Execution timed out after {self.timeout}s "
                "(the session was reset: variables, files and packages are gone)",
                error_type="TimeoutError",
            )
        except Exception as e:  # noqa: BLE001
            return ExecutionResult.failed(e, start_time)

    async def stream_code(self, code: str) -> AsyncIterator[ExecutionEvent]:
        """Execute Python code and stream events."""
        process_id = f"pyodide_{self._request_id + 1}"

        try:
            events = self._stream_request("stream", {"code": _prepare_pyodide_code(code)})
            async with contextlib.aclosing(events):
                async for event in events:
                    event_type = event.get("type")
                    pid = event.get("process_id", process_id)

                    match event_type:
                        case "started":
                            cmd = f"execute({len(code)} chars)"
                            yield ProcessStartedEvent(process_id=pid, command=cmd)
                        case "output":
                            yield OutputEvent(
                                process_id=pid,
                                data=event.get("data", ""),
                                stream=event.get("stream", "stdout"),
                            )
                        case "completed":
                            yield ProcessCompletedEvent(
                                process_id=pid,
                                exit_code=event.get("exit_code", 0),
                                duration=event.get("duration"),
                            )
                        case "error":
                            yield ProcessErrorEvent(
                                process_id=pid,
                                error=event.get("error", "Unknown error"),
                                error_type=event.get("error_type", "ExecutionError"),
                                exit_code=event.get("exit_code", 1),
                            )
        except Exception as e:  # noqa: BLE001
            yield ProcessErrorEvent.failed(e, process_id=process_id)

    async def execute_command(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> ExecutionResult:
        """Execute a shell command (limited support in WASM).

        Note: timeout parameter is accepted but not enforced in WASM environment.

        Note: True shell commands are not supported in Pyodide/WASM.
        This attempts to run the command via Python's subprocess module,
        which has significant limitations in WASM.
        """
        # Wrap command in Python subprocess call
        code = f"""
import subprocess
result = subprocess.run({command!r}, shell=True, capture_output=True, text=True)
print(result.stdout, end='')
if result.stderr:
    import sys
    print(result.stderr, end='', file=sys.stderr)
result.returncode
"""
        result = await self.execute(code)
        # Extract exit code from result if available
        exit_code = result.result if isinstance(result.result, int) else None
        return ExecutionResult(
            result=result.stdout,
            duration=result.duration,
            success=result.success and (exit_code == 0 if exit_code is not None else True),
            error=result.error,
            error_type=result.error_type,
            stdout=result.stdout,
            stderr=result.stderr,
            exit_code=exit_code,
        )

    async def stream_command(
        self,
        command: str,
        *,
        timeout: float | None = None,
    ) -> AsyncIterator[ExecutionEvent]:
        """Stream a shell command (limited support in WASM)."""
        # Delegate to execute_command since streaming shell commands
        # is not really supported in Pyodide
        process_id = f"pyodide_cmd_{self._request_id + 1}"
        yield ProcessStartedEvent(process_id=process_id, command=command)
        try:
            result = await self.execute_command(command, timeout=timeout)
            if result.stdout:
                yield OutputEvent(process_id=process_id, data=result.stdout, stream="stdout")
            if result.stderr:
                yield OutputEvent(process_id=process_id, data=result.stderr, stream="stderr")

            if result.success:
                yield ProcessCompletedEvent(
                    process_id=process_id,
                    exit_code=result.exit_code or 0,
                    duration=result.duration,
                )
            else:
                yield ProcessErrorEvent(
                    process_id=process_id,
                    error=result.error or "Command failed",
                    error_type=result.error_type or "CommandError",
                    exit_code=result.exit_code,
                )
        except Exception as e:  # noqa: BLE001
            yield ProcessErrorEvent.failed(e, process_id=process_id)

    async def install_packages(self, packages: list[str]) -> None:
        """Install Python packages via micropip.

        Args:
            packages: List of package names to install

        Raises:
            RuntimeError: If installation fails
        """
        await self._send_request("install", {"packages": packages})

    def get_fs(self) -> PyodideFS:
        """Return a PyodideFS instance for the sandbox."""

        async def fs_callback(method: PyodideMethod, params: dict[str, Any]) -> Any:
            """Filesystem-specific callback wrapper."""
            return await self._send_request(method, params)

        # PyodideFS inherits an abstract from_file() it cannot implement (upathtools base
        # class mismatch); instantiation works at runtime since the base is no ABC.
        return PyodideFS(request_callback=fs_callback)  # ty: ignore[abstract-class-instantiation]
