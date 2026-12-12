"""Beam image setup and code streaming against fakes (no credentials needed)."""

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
    assert [step.command for step in image.build_steps] == ["npm install lodash 'left pad'"]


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
