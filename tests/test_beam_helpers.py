"""Beam image setup and code streaming against fakes (no credentials needed)."""

import subprocess
import sys
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest


pytest.importorskip("beam")

from beam import SandboxProcess

from exxec.beam_provider import BeamExecutionEnvironment
from exxec.beam_provider.helpers import get_image
from exxec.events import OutputEvent, ProcessCompletedEvent, ProcessErrorEvent


if TYPE_CHECKING:
    from collections.abc import Iterator


def test_javascript_dependencies_install_in_one_build_step():
    image = get_image("javascript", ["lodash", "left pad"])
    (step,) = image.build_steps
    assert step.command.startswith("npm install lodash 'left pad' && ")
    assert "/tmp/node_modules" in step.command  # where scripts look for packages


def test_javascript_without_dependencies_has_no_build_steps():
    assert get_image("typescript", []).build_steps == []


class FakeProcess(SandboxProcess):
    """A finished process: like the SDK's, `exit_code` stays -1 until `wait()`."""

    def __init__(self, lines: list[str], exit_code: int) -> None:
        self.exit_code = -1
        self._lines = lines
        self._final_exit_code = exit_code

    @property
    def logs(self) -> Iterator[str]:  # type: ignore[override]
        return iter(self._lines)

    def wait(self, timeout: float | None = None) -> int:
        self.exit_code = self._final_exit_code
        return self.exit_code


def make_env(process: FakeProcess) -> BeamExecutionEnvironment:
    env = BeamExecutionEnvironment()
    run_code = lambda code, blocking=True: process  # noqa: E731
    env.instance = SimpleNamespace(ok=True, process=SimpleNamespace(run_code=run_code))  # type: ignore[assignment]
    return env


async def test_stream_code_reports_the_real_exit_code():
    env = make_env(FakeProcess(["hello\n"], exit_code=0))
    events = [e async for e in env.stream_code("print('hello')")]
    # A trailing line break is held back (it could start the wrapper's result line)
    assert "".join(e.data for e in events if isinstance(e, OutputEvent)) == "hello\n"
    assert isinstance(events[-1], ProcessCompletedEvent)


async def test_stream_code_failure_exit_code():
    env = make_env(FakeProcess([], exit_code=3))
    events = [e async for e in env.stream_code("raise SystemExit(3)")]
    assert isinstance(events[-1], ProcessErrorEvent)
    assert events[-1].exit_code == 3  # noqa: PLR2004


async def test_python_execute_and_stream_pass_cwd_and_env():
    from beam import SandboxProcessResponse

    calls: list[dict[str, object]] = []

    def run_code(code: str, blocking: bool = True, **kwargs: object) -> object:
        calls.append({"code": code, "blocking": blocking, **kwargs})
        if blocking:
            return SandboxProcessResponse.from_output(
                pid=1,
                exit_code=0,
                stdout='\n__RESULT__ {"result": 42, "success": true}\n',
                stderr="",
            )
        return FakeProcess(['hi\n\n__RESULT__ {"result": 42, "success": true}\n'], exit_code=0)

    env = BeamExecutionEnvironment(cwd="/app", env_vars={"FOO": "bar"})
    env.instance = SimpleNamespace(ok=True, process=SimpleNamespace(run_code=run_code))  # type: ignore[assignment]

    res = await env.execute("_result = 42")
    assert res.success, res.error
    assert res.result == 42  # noqa: PLR2004
    assert calls[0]["cwd"] == "/app"
    assert calls[0]["env"] == {"FOO": "bar"}

    events = [e async for e in env.stream_code("print('hi')")]
    assert isinstance(events[-1], ProcessCompletedEvent)
    assert calls[1]["cwd"] == "/app"
    assert calls[1]["env"] == {"FOO": "bar"}


@pytest.mark.parametrize(
    ("language", "expected_cmd", "expected_ext"),
    [
        ("javascript", ("node",), ".js"),
        ("typescript", ("npx", "--yes", "tsx"), ".ts"),
    ],
)
async def test_js_ts_execute_and_stream_use_node_or_tsx_not_run_code(
    language: str, expected_cmd: tuple[str, ...], expected_ext: str
):
    written: dict[str, str] = {}
    deleted: list[str] = []
    exec_calls: list[tuple[tuple[str, ...], dict[str, object]]] = []

    class FakeFs:
        def write_text(self, path: str, content: str) -> None:
            written[path] = content

        def delete_file(self, path: str) -> None:
            deleted.append(path)

    class FakeProcessManager:
        def run_code(self, *_args: object, **_kwargs: object) -> object:
            msg = "run_code only runs python3 -c and must not be used for JS/TS"
            raise AssertionError(msg)

        def exec(self, *args: str, **kwargs: object) -> FakeProcess:
            exec_calls.append((args, kwargs))
            return FakeProcess(
                ["hello\n", '\n__RESULT__ {"result": 9, "success": true}\n'], exit_code=0
            )

    env = BeamExecutionEnvironment(
        language=language,  # type: ignore[arg-type]
        cwd="/app",
        env_vars={"K": "V"},
    )
    env.instance = SimpleNamespace(ok=True, fs=FakeFs(), process=FakeProcessManager())  # type: ignore[assignment]

    res = await env.execute("const _result = 9;")
    assert res.success, res.error
    assert res.result == 9  # noqa: PLR2004
    assert res.stdout == "hello\n"
    args, kwargs = exec_calls[0]
    assert args[:4] == ("sh", "-c", 'exec "$@" 2>&1', "sh")
    assert args[4:-1] == expected_cmd
    assert args[-1].endswith(expected_ext)
    assert kwargs["cwd"] == "/app"
    assert kwargs["env"] == {"K": "V"}
    assert "executeMain" in written[args[-1]]
    assert args[-1] in deleted

    events = [e async for e in env.stream_code("console.log('hello');")]
    assert "".join(e.data for e in events if isinstance(e, OutputEvent)) == "hello\n"
    assert isinstance(events[-1], ProcessCompletedEvent)
    stream_args, stream_kwargs = exec_calls[1]
    assert stream_args[4:-1] == expected_cmd
    assert stream_args[-1].endswith(expected_ext)
    assert stream_kwargs["cwd"] == "/app"
    assert stream_kwargs["env"] == {"K": "V"}
    assert stream_args[-1] in deleted


async def test_output_to_stderr_leaves_the_result_line_hidden():
    """The SDK returns stdout, then stderr: text after the result line would show it."""
    from beam import SandboxProcessResponse

    def run_code(code: str, **_kwargs: object) -> object:
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        return SandboxProcessResponse.from_output(
            pid=1, exit_code=run.returncode, stdout=run.stdout, stderr=run.stderr
        )

    env = BeamExecutionEnvironment()
    env.instance = SimpleNamespace(ok=True, process=SimpleNamespace(run_code=run_code))  # type: ignore[assignment]
    code = "import sys\ndef main():\n    print('warning', file=sys.stderr)\n    return 5"
    result = await env.execute(code)
    assert (result.result, result.stdout) == (5, "warning\n")
    result = await env.execute("x = (")
    assert result.error is not None
    assert "SyntaxError" in result.error


async def test_time_limit_is_kept_in_the_sandbox():
    """kill() ends the shell but not the programs it started."""
    commands: list[tuple[str, ...]] = []

    def exec_(*args: str, **_kwargs: object) -> FakeProcess:
        commands.append(args)
        time.sleep(0.02)
        return FakeProcess(["partial\n"], exit_code=124)

    env = BeamExecutionEnvironment()
    env.instance = SimpleNamespace(ok=True, process=SimpleNamespace(exec=exec_))  # type: ignore[assignment]
    result = await env.execute_command("sleep 60", timeout=0.01)
    assert commands == [("sh", "-c", "timeout -k 2 0.01 sh -c 'sleep 60'")]
    assert (result.error_type, result.stdout) == ("TimeoutError", "partial")


async def test_execute_command_kills_process_on_timeout(monkeypatch: pytest.MonkeyPatch):
    """Also if the sandbox doesn't report the end."""
    import threading

    killed = threading.Event()

    class HangingProcess(FakeProcess):
        def __init__(self) -> None:
            super().__init__([], exit_code=0)

        def wait(self, timeout: float | None = None) -> int:
            killed.wait(timeout=5.0)
            return -9

        def kill(self) -> None:
            killed.set()

    monkeypatch.setattr("exxec.beam_provider.provider._WAIT_MARGIN", -1.9)
    proc = HangingProcess()
    env = BeamExecutionEnvironment()
    env.instance = SimpleNamespace(  # type: ignore[assignment]
        ok=True, process=SimpleNamespace(exec=lambda *_a, **_kw: proc)
    )
    result = await env.execute_command("sleep 60", timeout=0.05)
    assert result.success is False
    assert result.error_type == "TimeoutError"
    assert killed.is_set()
