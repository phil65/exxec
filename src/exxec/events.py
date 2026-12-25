"""Event types for streaming code execution."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class BaseExecutionEvent(BaseModel):
    """Base event for all execution events."""

    timestamp: datetime = Field(default_factory=datetime.now)
    process_id: str


class ProcessStartedEvent(BaseExecutionEvent):
    """Process has started executing."""

    event_type: Literal["started"] = "started"
    command: str
    pid: int | None = None


class OutputEvent(BaseExecutionEvent):
    r"""A chunk of process output, exactly as the process produced it.

    The output contract, the same for every environment:

    - `data` is a raw chunk, not a line: line breaks (`\n`, `\r\n`, `\r`) are kept as
      produced, and chunk boundaries are arbitrary. A chunk may hold part of a line,
      several lines, or end in the middle of one. Joining the `data` of all output
      events of one `stream` gives the complete output of that stream.
    - `data` is text: output bytes are decoded as UTF-8 with an incremental decoder, so
      a character split across two reads is never broken (its bytes wait for the next
      chunk); invalid bytes become U+FFFD.
    - Chunks are never empty.

    Consumers that want lines split the joined text themselves (e.g. with
    `str.splitlines()`, or by buffering up to the last `\n` while streaming).
    How fine the chunks are depends on the backend: local processes and spawn-based
    streams deliver what each read returns, while some cloud SDKs only hand over
    whole lines or the complete output at the end.
    """

    event_type: Literal["output"] = "output"
    data: str
    stream: Literal["stdout", "stderr", "combined"]


class ProcessCompletedEvent(BaseExecutionEvent):
    """Process completed successfully."""

    event_type: Literal["completed"] = "completed"
    exit_code: int
    duration: float | None = None


class ProcessErrorEvent(BaseExecutionEvent):
    """Process encountered an error."""

    event_type: Literal["error"] = "error"
    error: str
    error_type: str
    exit_code: int | None = None

    @classmethod
    def failed(
        cls, exception: BaseException, process_id: str, exit_code: int | None = None
    ) -> ProcessErrorEvent:
        """Create a ProcessErrorEvent from an exception."""
        return cls(
            error=str(exception),
            error_type=type(exception).__name__,
            process_id=process_id,
            exit_code=exit_code,
        )


# Discriminated union of all execution events
ExecutionEvent = ProcessStartedEvent | OutputEvent | ProcessCompletedEvent | ProcessErrorEvent
