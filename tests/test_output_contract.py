"""The output contract of `stream_command()` / `stream_code()`, for every environment.

`OutputEvent.data` is a raw chunk: line breaks kept as produced, chunk boundaries
arbitrary, UTF-8 decoded incrementally (a character split across reads stays whole),
never empty. Joining the chunks of a stream gives its complete output.

Environments that run here (local, isolated local, srt, Docker) run real processes;
cloud providers are checked against fakes of their SDKs.
"""

import os
import platform
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest

from exxec import LocalExecutionEnvironment
from exxec.events import (
    OutputEvent,
    ProcessCompletedEvent,
    ProcessErrorEvent,
    ProcessStartedEvent,
)
from exxec.parse_output import ResultLineFilter, strip_result_line, without_result_line
from exxec.spawn_stream import decode_chunks


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from exxec.base import ExecutionEnvironment
    from exxec.events import ExecutionEvent


posix_only = pytest.mark.skipif(sys.platform == "win32", reason="uses POSIX shell syntax")

EXPECTED = "a\nb\r\npartial\nä\nend"
"""What the producers below write: LF, CRLF, a partial line written before a pause, a
two-byte UTF-8 character split across two writes (with a pause), no trailing newline."""

SHELL_PRODUCER = (
    "printf 'a\\n'; printf 'b\\r\\n'; printf 'par'; sleep 0.3; printf 'tial\\n'; "
    "printf '\\303'; sleep 0.3; printf '\\244\\n'; printf 'end'"
)
PYTHON_PRODUCER = """
import sys, time
out = sys.stdout.buffer
for part in (b"a\\n", b"b\\r\\n", b"par", None, b"tial\\n", b"\\xc3", None, b"\\xa4\\n", b"end"):
    if part is None:
        time.sleep(0.3)
    else:
        out.write(part)
        out.flush()
"""


def _chunks(events: list[ExecutionEvent], stream: str | None = None) -> list[str]:
    return [
        e.data
        for e in events
        if isinstance(e, OutputEvent) and (stream is None or e.stream == stream)
    ]


def assert_contract(chunks: list[str], expected: str = EXPECTED) -> None:
    joined = "".join(chunks)
    # For code this also checks that the wrapper's result line is not part of the output
    assert joined == expected
    assert all(chunks), "empty chunk"
    assert not any("�" in chunk for chunk in chunks), "UTF-8 split was broken"


def assert_streamed(chunks: list[str]) -> None:
    """The partial line came out before the rest of its line was written."""
    joined = ""
    for chunk in chunks:
        joined += chunk
        if joined.endswith("par"):
            return
    pytest.fail(f"partial line was held back: {chunks!r}")


# --- decode_chunks: the shared byte -> text step --------------------------------------


async def _aiter(*items: bytes) -> AsyncIterator[bytes]:
    for item in items:
        yield item


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        ((b"a\nb", b"\r\n", b"c"), ["a\nb", "\r\n", "c"]),
        ((b"\xc3", b"\xa4\n"), ["ä\n"]),
        ((b"x\xe2\x82", b"\xac"), ["x", "€"]),
        ((b"", b"a", b""), ["a"]),
        ((b"ok\xff\n",), ["ok�\n"]),
        ((b"cut\xc3",), ["cut", "�"]),
    ],
)
async def test_decode_chunks(chunks: tuple[bytes, ...], expected: list[str]):
    assert [chunk async for chunk in decode_chunks(_aiter(*chunks))] == expected


# --- real processes ---------------------------------------------------------------------


def _srt_works() -> bool:
    if sys.platform == "win32" or shutil.which("srt") is None:
        return False
    try:
        out = subprocess.run(
            ["srt", "echo", "ok"], capture_output=True, timeout=30, check=False, text=True
        )
    except subprocess.TimeoutExpired, OSError:
        return False
    return out.returncode == 0 and "ok" in out.stdout


def _docker_works() -> bool:
    if platform.system() != "Linux" or shutil.which("docker") is None:
        return False
    try:
        import testcontainers  # noqa: F401
    except ImportError:
        return False
    try:
        out = subprocess.run(["docker", "info"], capture_output=True, timeout=10, check=False)
    except subprocess.TimeoutExpired:
        return False
    return out.returncode == 0


def _local() -> ExecutionEnvironment:
    return LocalExecutionEnvironment()


def _local_isolated() -> ExecutionEnvironment:
    return LocalExecutionEnvironment(isolated=True)


def _srt() -> ExecutionEnvironment:
    from exxec.srt_provider import SRTExecutionEnvironment

    return SRTExecutionEnvironment()


def _docker() -> ExecutionEnvironment:
    from exxec import DockerExecutionEnvironment

    return DockerExecutionEnvironment()


needs_srt = pytest.mark.skipif(not _srt_works(), reason="srt not available")
needs_docker = pytest.mark.skipif(not _docker_works(), reason="Docker daemon not available")

ENVIRONMENTS = [
    pytest.param(_local, id="local"),
    pytest.param(_local_isolated, id="local-isolated"),
    pytest.param(_srt, id="srt", marks=needs_srt),
    pytest.param(_docker, id="docker", marks=needs_docker),
]


@posix_only
@pytest.mark.parametrize("factory", ENVIRONMENTS)
async def test_stream_command_output_contract(factory: Callable[[], ExecutionEnvironment]):
    async with factory() as env:
        events = [e async for e in env.stream_command(SHELL_PRODUCER, timeout=30)]
    assert isinstance(events[-1], ProcessCompletedEvent), events[-1]
    chunks = _chunks(events)
    assert_contract(chunks)
    assert_streamed(chunks)


@pytest.mark.parametrize(
    "factory",
    [p for p in ENVIRONMENTS if p.id != "local"],  # in-process: see below
)
async def test_stream_code_output_contract(factory: Callable[[], ExecutionEnvironment]):
    async with factory() as env:
        events = [e async for e in env.stream_code(PYTHON_PRODUCER)]
    assert isinstance(events[-1], ProcessCompletedEvent), events[-1]
    chunks = _chunks(events)
    assert_contract(chunks)
    assert_streamed(chunks)


async def test_stream_code_in_process_keeps_writes_as_they_are():
    # In-process code writes text, so there are no bytes to split; blank lines and
    # whitespace-only writes are output too.
    code = (
        "import sys\nprint('a')\nprint()\nsys.stdout.write('b\\r\\n')\n"
        "sys.stdout.write('  ')\nsys.stdout.write('no newline')"
    )
    async with LocalExecutionEnvironment() as env:
        events = [e async for e in env.stream_code(code)]
    assert isinstance(events[-1], ProcessCompletedEvent), events[-1]
    assert_contract(_chunks(events), "a\n\nb\r\n  no newline")


async def test_execute_command_stream_yields_raw_chunks():
    async with LocalExecutionEnvironment() as env:
        chunks = [c async for c in env.execute_command_stream("printf 'x\\n\\ny'")]
    assert_contract(chunks, "x\n\ny")


# --- cloud providers against fakes -----------------------------------------------------


async def test_modal_passes_chunks_through():
    pytest.importorskip("modal")
    from exxec.modal_provider import ModalExecutionEnvironment

    class Reader:
        def __init__(self, *chunks: str) -> None:
            self.chunks = chunks

        async def __aiter__(self) -> AsyncIterator[str]:
            for chunk in self.chunks:
                yield chunk

    class Wait:
        async def aio(self) -> int:
            return 0

    class Process:
        stdout = Reader("a\nb", "\r\npartial\nä\nend")
        stderr = Reader("warn\n")
        wait = Wait()

    class Exec:
        async def aio(self, *args: Any, **kwargs: Any) -> Process:
            return Process()

    class WriteText:
        async def aio(self, *args: Any) -> None:
            pass

    class Filesystem:
        write_text = WriteText()

    class Sandbox:
        exec = Exec()
        filesystem = Filesystem()

    env = ModalExecutionEnvironment()
    env.sandbox = Sandbox()  # type: ignore[assignment]
    for events in (
        [e async for e in env.stream_command("make")],
        [e async for e in env.stream_code("print()")],
    ):
        assert_contract(_chunks(events, "stdout"), "a\nb\r\npartial\nä\nend")
        assert _chunks(events, "stderr") == ["warn\n"]


async def test_e2b_passes_chunks_through():
    pytest.importorskip("e2b")
    from e2b import CommandResult

    from exxec.e2b_provider import E2bExecutionEnvironment

    class Commands:
        async def run(self, command: str, **kwargs: Any) -> CommandResult[str]:
            for chunk in ("a\nb", "\r\n", "par", "tial\nä\nend"):
                kwargs["on_stdout"](chunk)
            kwargs["on_stderr"]("\n")
            return CommandResult(stdout="", stderr="", exit_code=0, error=None)

    class Files:
        async def write(self, path: str, content: str) -> None:
            pass

    class Sandbox:
        sandbox_id = "fake"
        commands = Commands()
        files = Files()

    env = E2bExecutionEnvironment()
    env.sandbox = Sandbox()  # type: ignore[assignment]
    events = [e async for e in env.stream_command("make")]
    assert _chunks(events, "stdout") == ["a\nb", "\r\n", "par", "tial\nä\nend"]
    assert _chunks(events, "stderr") == ["\n"]
    # stream_code holds back a line break that could start the wrapper's result line
    events = [e async for e in env.stream_code("print()")]
    assert _chunks(events, "stdout") == ["a\nb", "\r\npar", "tial\nä\nend"]
    assert _chunks(events, "stderr") == ["\n"]


async def test_hopx_yields_whole_output():
    pytest.importorskip("hopx_ai")
    from exxec.hopx_provider import HopxExecutionEnvironment

    class Result:
        stdout = EXPECTED
        stderr = "\n"
        exit_code = 0

    class Commands:
        async def run(self, command: str, **kwargs: Any) -> Result:
            return Result()

    class Files:
        async def write(self, path: str, content: str) -> None:
            pass

    class Sandbox:
        commands = Commands()
        files = Files()

    env = HopxExecutionEnvironment()
    env.sandbox = Sandbox()  # type: ignore[assignment]
    for events in (
        [e async for e in env.stream_command("make")],
        [e async for e in env.stream_code("print()")],
    ):
        assert_contract(_chunks(events, "stdout"))
        assert _chunks(events, "stderr") == ["\n"]


async def test_sprites_yields_whole_output():
    pytest.importorskip("sprites")
    from exxec.sprites_provider import SpritesExecutionEnvironment

    class Result:
        stdout = EXPECTED.encode()
        stderr = b"\n"
        returncode = 0

    class Path:
        def write_text(self, text: str) -> None:
            pass

    class Fs:
        def path(self, path: str) -> Path:
            return Path()

    class Sprite:
        def filesystem(self, root: str) -> Fs:
            return Fs()

    async def run(*args: Any, **kwargs: Any) -> Result:
        return Result()

    env = SpritesExecutionEnvironment()
    env.sprite = Sprite()  # type: ignore[assignment]
    env._run_command_async = run  # type: ignore[method-assign]
    for events in (
        [e async for e in env.stream_command("make")],
        [e async for e in env.stream_code("print()")],
    ):
        assert_contract(_chunks(events, "stdout"))
        assert _chunks(events, "stderr") == ["\n"]


async def test_vercel_decodes_reads_incrementally():
    pytest.importorskip("vercel")
    import anyio

    from exxec.vercel_provider import VercelExecutionEnvironment

    class Reader:
        def __init__(self) -> None:
            self.reads = [b"a\nb\r", b"\npar", b"tial\n\xc3", b"\xa4\nend"]

        async def receive(self, max_bytes: int = 65536) -> bytes:
            if not self.reads:
                raise anyio.EndOfStream
            return self.reads.pop(0)

    class Command:
        id = "cmd"

        def __init__(self) -> None:
            self.stdout = Reader()

        async def wait(self) -> int:
            return 0

    class Fs:
        async def write_text(self, path: str, text: str) -> None:
            pass

    class Sandbox:
        name = "fake"
        fs = Fs()

        async def create_command(self, *args: Any, **kwargs: Any) -> Command:
            return Command()

    env = VercelExecutionEnvironment(default_command_timeout=None)
    env.sandbox = Sandbox()  # type: ignore[assignment]
    chunks = _chunks([e async for e in env.stream_command("make")])
    assert_contract(chunks)
    assert chunks == ["a\nb\r", "\npar", "tial\n", "ä\nend"]
    chunks = _chunks([e async for e in env.stream_code("print()")])
    assert_contract(chunks)


async def test_beam_stream_code_keeps_line_breaks():
    pytest.importorskip("beam")
    from beam import SandboxProcess

    from exxec.beam_provider import BeamExecutionEnvironment

    class Process(SandboxProcess):
        def __init__(self) -> None:  # no SDK state needed
            pass

        @property
        def logs(self) -> Any:  # ty: ignore[invalid-method-override]
            # Beam's log iterator yields lines with their "\n" (the last one without)
            return iter(["a\n", "b\r\n", "partial\n", "ä\n", "end"])

        def wait(self) -> int:
            return 0

    class ProcessManager:
        def run_code(self, code: str, blocking: bool = True) -> Process:
            return Process()

    class Instance:
        ok = True
        process = ProcessManager()

    env = BeamExecutionEnvironment()
    env.instance = Instance()  # type: ignore[assignment]
    events = [e async for e in env.stream_code("print()")]
    assert_contract(_chunks(events))


# --- the wrapper's result line ----------------------------------------------------------
# Wrapped code ends its output with the wrapper's "\n__RESULT__ {json}\n" ("\r\n" on
# Windows): an internal protocol line that stream_code() must not pass on as output.

RESULT = 42
OK_LINE = f'__RESULT__ {{"result": {RESULT}, "success": true}}'
ERROR_LINE = (
    '__RESULT__ {"success": false, "error": "boom", "type": "ValueError", '
    '"traceback": "Traceback (most recent call last):\\nValueError: boom\\n"}'
)
USER_OUTPUTS = [
    pytest.param("", id="empty"),
    pytest.param("hi", id="no-trailing-newline"),
    pytest.param("hi\n", id="trailing-newline"),
    pytest.param("a\r\nb\r\n", id="crlf"),
    pytest.param("\n\n", id="blank-lines"),
    pytest.param("x\r", id="trailing-cr"),
    pytest.param("say __RESULT__ {}\n", id="marker-mid-line"),
    pytest.param("__RESULT__ fake\nmore\n", id="marker-earlier-line"),
    pytest.param("a\n__RESULT__ fake\n", id="marker-line-before-wrapper"),
    pytest.param("__RES", id="marker-prefix-no-newline"),
    pytest.param("a\n__RES", id="marker-prefix-own-line"),
]


def _run_filter(chunks: list[str]) -> tuple[str, ResultLineFilter]:
    line_filter = ResultLineFilter()
    out = [line_filter.feed(chunk) for chunk in chunks]
    out.append(line_filter.finish())
    return "".join(out), line_filter


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize("user", USER_OUTPUTS)
def test_result_line_dropped_at_every_split(user: str, newline: str):
    stream = f"{user}{newline}{OK_LINE}{newline}"
    for i in range(len(stream) + 1):
        out, line_filter = _run_filter([stream[:i], stream[i:]])
        assert out == user, f"split at {i}: {stream[:i]!r} | {stream[i:]!r}"
        assert line_filter.found
        assert (line_filter.result, line_filter.error) == (RESULT, None)
    out, line_filter = _run_filter(list(stream))  # one character per chunk
    assert out == user
    assert line_filter.result == RESULT


@pytest.mark.parametrize(
    # Output ending in a marker line of its own can't be told from the wrapper's
    "user",
    [p for p in USER_OUTPUTS if p.id != "marker-line-before-wrapper"],
)
def test_output_without_result_line_passes_unchanged(user: str):
    for i in range(len(user) + 1):
        out, line_filter = _run_filter([user[:i], user[i:]])
        assert out == user
        assert not line_filter.found


def test_result_line_without_its_line_break():
    out, line_filter = _run_filter(["hi\n", f"\n{OK_LINE}"])
    assert out == "hi\n"
    assert line_filter.result == RESULT


def test_result_line_error():
    out, line_filter = _run_filter(["oops\n", f"\n{ERROR_LINE}\n"])
    assert out == "oops\n"
    assert line_filter.error == {
        "error": "boom",
        "type": "ValueError",
        "traceback": "Traceback (most recent call last):\nValueError: boom\n",
    }


def test_result_line_followed_by_output_is_user_output():
    # The wrapper's line is the program's last output: a marker line with output after it
    # came from the user's code
    stream = f"\n{OK_LINE}\nlater\n"
    out, line_filter = _run_filter([stream])
    assert out == stream
    assert not line_filter.found


def test_marker_without_the_wrappers_line_break_is_user_output():
    out, line_filter = _run_filter([f"{OK_LINE}\n"])
    assert out == f"{OK_LINE}\n"
    assert not line_filter.found


@pytest.mark.parametrize(
    ("chunk", "passed"),
    [
        ("abc", "abc"),
        ("abc\n", "abc"),  # the line break may be the wrapper's
        ("abc\r", "abc"),  # may become "\r\n"
        ("abc\r\n", "abc"),
        ("abc\n__RES", "abc"),
        ("abc\n__RESULT__ {", "abc"),
        ("abc\n__RESX", "abc\n__RESX"),
        ("abc\n\n", "abc\n"),
        ("abc\nd", "abc\nd"),
        ("__RES", "__RES"),  # not at the start of a line
    ],
)
def test_only_a_possible_result_line_is_held_back(chunk: str, passed: str):
    assert ResultLineFilter().feed(chunk) == passed


async def _events(*events: ExecutionEvent) -> AsyncIterator[ExecutionEvent]:
    for event in events:
        yield event


async def test_without_result_line_events():
    pid = "p"
    events = [
        e
        async for e in without_result_line(
            _events(
                ProcessStartedEvent(process_id=pid, command="x"),
                OutputEvent(process_id=pid, data="hi\n", stream="stdout"),
                OutputEvent(process_id=pid, data="warn\n", stream="stderr"),
                OutputEvent(process_id=pid, data=f"\n{OK_LINE}\n", stream="stdout"),
                ProcessCompletedEvent(process_id=pid, exit_code=0),
            )
        )
    ]
    assert [(e.stream, e.data) for e in events if isinstance(e, OutputEvent)] == [
        ("stdout", "hi"),
        ("stderr", "warn\n"),
        ("stdout", "\n"),
    ]
    assert isinstance(events[-1], ProcessCompletedEvent)


async def test_without_result_line_reports_the_code_error():
    pid = "p"
    events = [
        e
        async for e in without_result_line(
            _events(
                ProcessStartedEvent(process_id=pid, command="x"),
                OutputEvent(process_id=pid, data=f"oops\n\n{ERROR_LINE}\n", stream="combined"),
                ProcessCompletedEvent(process_id=pid, exit_code=0),
            )
        )
    ]
    assert _chunks(events) == ["oops\n"]
    error = events[-1]
    assert isinstance(error, ProcessErrorEvent)
    assert error.error_type == "ValueError"
    assert error.error == "Traceback (most recent call last):\nValueError: boom\n"
    assert error.exit_code == 0


async def test_without_result_line_keeps_process_errors():
    # A failed process (no result line) keeps its own error event
    pid = "p"
    failed = ProcessErrorEvent(process_id=pid, error="exit 1", error_type="ProcessError")
    events = [
        e
        async for e in without_result_line(
            _events(OutputEvent(process_id=pid, data="out\n", stream="stdout"), failed)
        )
    ]
    assert _chunks(events) == ["out", "\n"]
    assert events[-1] is failed


async def test_local_stream_code_hides_the_result_line():
    # print() writes os.linesep on Windows; the wrapper's own line too
    nl = os.linesep
    code = "print('one')\nprint('two', end='')\n_result = 42"
    async with LocalExecutionEnvironment(isolated=True) as env:
        events = [e async for e in env.stream_code(code)]
        assert isinstance(events[-1], ProcessCompletedEvent), events[-1]
        assert "".join(_chunks(events)) == f"one{nl}two"

        code = "def main():\n    print('before')\n    raise ValueError('boom')"
        events = [e async for e in env.stream_code(code)]
    assert "".join(_chunks(events)) == f"before{nl}"
    error = events[-1]
    assert isinstance(error, ProcessErrorEvent), error
    assert error.error_type == "ValueError"
    assert error.error.startswith("Traceback")
    assert "ValueError: boom" in error.error
    assert error.exit_code == 0


async def test_local_execute_stdout_has_no_result_line():
    nl = os.linesep
    async with LocalExecutionEnvironment(isolated=True) as env:
        result = await env.execute("print('one')\nprint('two', end='')\n_result = 42")
        assert (result.success, result.result, result.stdout) == (True, RESULT, f"one{nl}two")
        result = await env.execute("def main():\n    print('x')\n    raise ValueError('boom')")
    assert (result.success, result.error_type, result.stdout) == (False, "ValueError", f"x{nl}")


def test_strip_result_line():
    assert strip_result_line(f"hi\n\n{OK_LINE}\n") == "hi\n"
    assert strip_result_line(f"hi\r\n\r\n{OK_LINE}\r\n") == "hi\r\n"
    assert strip_result_line("no result line\n") == "no result line\n"
    assert strip_result_line("") == ""
