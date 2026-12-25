"""Local execution environment that runs code locally."""

import asyncio
import contextlib
import io
from pathlib import Path
import shutil
import sys
import threading
from typing import TYPE_CHECKING, TextIO


if TYPE_CHECKING:
    from exxec.models import Language


PYTHON_EXECUTABLES = [
    "python3",
    "python",
    "python3.13",
    "python3.12",
    "python3.11",
    "python3.14",
]


class StreamCapture(io.StringIO):
    """Capture and forward output to a queue.

    Every non-empty write is forwarded as it is (one chunk, line breaks kept: the
    `OutputEvent` contract). Writes from other threads (sync code run via
    `asyncio.to_thread`) are handed to the event loop the capture was created on:
    asyncio queues are not thread-safe. The redirect this is used with
    (`contextlib.redirect_stdout`) is process-global, so output of other tasks and
    threads during a run is captured too.
    """

    def __init__(self, original_stream: TextIO, queue: asyncio.Queue[str | None]) -> None:
        super().__init__()
        self.original_stream = original_stream
        self.queue = queue
        try:
            self._loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None
        self._loop_thread = threading.get_ident()

    def _put(self, chunk: str) -> None:
        with contextlib.suppress(asyncio.QueueFull):
            self.queue.put_nowait(chunk)

    def write[S: (str, bytes)](self, s: S) -> int:
        """Capture and forward output to a queue."""
        text = s if isinstance(s, str) else s.decode(errors="replace")
        result = self.original_stream.write(text)
        if not text:
            return result
        if self._loop is None or threading.get_ident() == self._loop_thread:
            self._put(text)
        else:
            with contextlib.suppress(RuntimeError):  # loop already closed
                self._loop.call_soon_threadsafe(self._put, text)
        return result

    def flush(self) -> None:
        """Flush the stream."""
        return self.original_stream.flush()


def host_python() -> str:
    """Return the interpreter that runs this program.

    A program that isn't started by one (frozen or embedded) gets the one on `PATH`.
    """
    executable = Path(sys.executable or "")
    if executable.name.lower().startswith("python") and not getattr(sys, "frozen", False):
        return sys.executable
    return find_executable("python")


def find_executable(language: Language) -> str:
    """Find the best available executable for the given language."""
    match language:
        case "python":
            for candidate in PYTHON_EXECUTABLES:
                if shutil.which(candidate):
                    return candidate
            error_msg = "No Python executable found"
            raise RuntimeError(error_msg)

        case "javascript":
            candidates = ["node", "nodejs"]
            for candidate in candidates:
                if shutil.which(candidate):
                    return candidate
            error_msg = "No Node.js executable found"
            raise RuntimeError(error_msg)

        case "typescript":
            node_candidates = ["node", "nodejs"]
            node_exe = None
            for candidate in node_candidates:
                if shutil.which(candidate):
                    node_exe = candidate
                    break

            if not node_exe:
                error_msg = "No Node.js executable found (required for TypeScript)"
                raise RuntimeError(error_msg)

            return node_exe

        case _:
            candidates = ["python3", "python"]
            for candidate in candidates:
                if shutil.which(candidate):
                    return candidate
            error_msg = f"No suitable executable found for language: {language}"
            raise RuntimeError(error_msg)
