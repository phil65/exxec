"""Running Python code in this process, in a thread of its own."""

import asyncio
import contextlib
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
import inspect
import json
import sys
import threading
import traceback
from typing import TYPE_CHECKING, Any, Literal

from exxec.local_provider.utils import StreamCapture
from exxec.parse_output import PYTHON_RUNNER


if TYPE_CHECKING:
    from collections.abc import Coroutine, Generator
    from typing import TextIO


CANCEL_GRACE = 1.0
"""Seconds a cancelled async `main()` gets to clean up before it is left alone."""

_runner: dict[str, Any] = {"__name__": "exxec_runner"}
exec(PYTHON_RUNNER, _runner)


@dataclass
class CodeOutcome:
    """How a run ended: the code's result, or the exception it raised."""

    result: Any = None
    error: BaseException | None = None
    exit_code: int | None = None
    """Status of a `sys.exit()` that `error` stands for."""


class CodeRun:
    """One run of Python code: the module body, then `main()` unless the body ran it.

    Everything runs in one thread, so neither blocks the event loop, and both count for
    the time limit. An async `main()` gets an event loop there, like with `asyncio.run()`.

    Python can't stop a thread. When a run is given up (time limit, cancellation), an
    async `main()` is cancelled; synchronous code goes on until it ends, but `main()` is
    not started anymore. The thread doesn't keep the program from exiting.
    """

    def __init__(self, code: str) -> None:
        """Prepare a run.

        Args:
            code: Python source code
        """
        self._code = code
        self._stopped = False
        self._main_task: tuple[asyncio.AbstractEventLoop, asyncio.Task[Any]] | None = None

    async def run(self, timeout: float | None) -> CodeOutcome:
        """Run the code and return how it ended.

        Args:
            timeout: Time limit in seconds, None for no limit

        Raises:
            TimeoutError: If the time limit was reached
        """
        loop = asyncio.get_running_loop()
        done: asyncio.Future[CodeOutcome] = loop.create_future()

        def execute() -> None:
            outcome = self._execute()
            with contextlib.suppress(RuntimeError):  # the loop is closed by now
                loop.call_soon_threadsafe(done.set_result, outcome)

        context = copy_context()
        threading.Thread(
            target=context.run, args=(execute,), name="exxec-code", daemon=True
        ).start()
        try:
            await asyncio.wait({done}, timeout=timeout)
            if done.done():
                return done.result()
            msg = f"Execution timed out after {timeout} seconds"
            raise TimeoutError(msg)
        finally:
            if not done.done() and self._stop():
                await asyncio.wait({done}, timeout=CANCEL_GRACE)

    def _stop(self) -> bool:
        """Give the run up; returns whether an async `main()` is being cancelled."""
        self._stopped = True
        if self._main_task is None:
            return False
        loop, task = self._main_task
        with contextlib.suppress(RuntimeError):  # it has just ended
            loop.call_soon_threadsafe(task.cancel)
        return True

    def _execute(self) -> CodeOutcome:
        try:
            return CodeOutcome(self._result())
        except SystemExit as e:
            if (status := _runner["exit_status"](e)) == 0:
                return CodeOutcome()
            text = f"Exited with code {status}" if isinstance(e.code, int) else str(e.code)
            return CodeOutcome(error=SystemExit(text), exit_code=status)
        except BaseException as e:  # noqa: BLE001
            return CodeOutcome(error=e)

    def _result(self) -> Any:
        # Streamed code always had these names without an import
        namespace: dict[str, Any] = {
            "__builtins__": __builtins__,
            "asyncio": asyncio,
            "inspect": inspect,
            "json": json,
            "traceback": traceback,
        }
        run = _runner["Run"](namespace)
        run.body(self._code, "<string>")
        if run.main_call:
            return run.main_call["result"]
        main = namespace.get("main")
        if run.exited or not callable(main):
            return namespace.get("_result")
        if self._stopped:
            return None
        if inspect.iscoroutinefunction(main):
            return _run_main(self._await_main(main))
        return main()

    async def _await_main(self, main: Any) -> Any:
        task = asyncio.current_task()
        assert task is not None
        # `_stop()` sets its flag before it looks for the task: one of the two sees the other
        self._main_task = asyncio.get_running_loop(), task
        return None if self._stopped else await main()


def _run_main(coroutine: Coroutine[Any, Any, Any]) -> Any:
    """Run `main()` in an event loop of its own.

    Unlike `asyncio.run()` this doesn't wait for what the code left behind: threads of
    `asyncio.to_thread()` go on, tasks get `CANCEL_GRACE` to clean up.
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coroutine)
    finally:
        try:
            if tasks := asyncio.all_tasks(loop):
                for task in tasks:
                    task.cancel()
                loop.run_until_complete(asyncio.wait(tasks, timeout=CANCEL_GRACE))
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            asyncio.set_event_loop(None)
            loop.close()


@dataclass(eq=False)
class OutputCapture:
    """Receives what one run prints."""

    streams: dict[str, StreamCapture] = field(default_factory=dict)
    loop_thread: int = field(default_factory=threading.get_ident)
    active: bool = True


_capture: ContextVar[OutputCapture | None] = ContextVar("exxec_output_capture", default=None)
_NOT_CAPTURED = OutputCapture(active=False)
_install_lock = threading.Lock()


class _OutputRouter:
    """Stands in for `sys.stdout` / `sys.stderr` while code runs in this process.

    Runs can overlap, and the host program prints meanwhile: each write goes to the run
    whose context it comes from, or to the original stream. A thread that the code
    started itself has no context; its output counts as the run's if there is only one.
    """

    def __init__(self, name: Literal["stdout", "stderr"], original: TextIO) -> None:
        self.name = name
        self.original = original
        self.captures: list[OutputCapture] = []

    def _target(self) -> Any:
        capture = _capture.get()
        if capture is None and len(captures := self.captures[:2]) == 1:
            own_thread = threading.get_ident() != captures[0].loop_thread
            capture = captures[0] if own_thread else None
        if capture is None or not capture.active:
            return self.original
        return capture.streams.get(self.name, self.original)

    def write(self, text: Any) -> int:
        return self._target().write(text)  # type: ignore[no-any-return]

    def flush(self) -> None:
        self._target().flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target(), name)


@contextlib.contextmanager
def capture_output(queue: asyncio.Queue[str | None]) -> Generator[None]:
    """Put what code started in this block prints into a queue, too.

    Args:
        queue: Gets the output as raw chunks
    """
    capture = OutputCapture()
    outer = _capture.get()  # the run this block is part of, if its code uses exxec itself
    routers: list[_OutputRouter] = []
    names: tuple[Literal["stdout", "stderr"], ...] = ("stdout", "stderr")
    with _install_lock:
        for name in names:
            router = getattr(sys, name)
            if not isinstance(router, _OutputRouter):
                router = _OutputRouter(name, router)
                setattr(sys, name, router)
            target = router.original if outer is None else outer.streams.get(name, router.original)
            capture.streams[name] = StreamCapture(target, queue)
            router.captures.append(capture)
            routers.append(router)
    token = _capture.set(capture)
    try:
        yield
    finally:
        _capture.reset(token)
        with _install_lock:
            capture.active = False
            for router in routers:
                router.captures.remove(capture)
                if not router.captures and getattr(sys, router.name) is router:
                    setattr(sys, router.name, router.original)


@contextlib.contextmanager
def not_captured() -> Generator[None]:
    """Keep the output of code started in this block out of a stream running meanwhile.

    Unless that stream's code started it.
    """
    token = _capture.set(_capture.get() or _NOT_CAPTURED)
    try:
        yield
    finally:
        _capture.reset(token)
