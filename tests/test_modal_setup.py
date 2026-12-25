"""Modal sandbox setup against fakes of the SDK (no credentials needed)."""

import sys
from types import SimpleNamespace
from typing import Any, Self

import pytest


if sys.platform == "win32":
    # Importing modal on Windows switches the process to the selector event loop, which
    # can't start subprocesses: every later test in this worker would fail. These tests
    # use fakes and behave the same on every platform.
    pytest.skip("modal changes the event loop policy on Windows", allow_module_level=True)
pytest.importorskip("modal")

import modal

from exxec.modal_provider import ModalExecutionEnvironment


class FakeImage:
    def __init__(self, steps: list[tuple[str, tuple[str, ...]]]) -> None:
        self.steps = steps

    @classmethod
    def debian_slim(cls) -> FakeImage:
        return cls([("debian_slim", ())])

    def pip_install(self, *packages: str) -> Self:
        return type(self)([*self.steps, ("pip_install", packages)])

    def apt_install(self, *packages: str) -> Self:
        return type(self)([*self.steps, ("apt_install", packages)])

    def run_commands(self, *commands: str) -> Self:
        return type(self)([*self.steps, ("run_commands", commands)])


class AsyncOnly:
    """A modal function object: calling it synchronously would block the event loop."""

    def __init__(self, result: Any) -> None:
        self.result = result
        self.kwargs: dict[str, Any] = {}

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        msg = "blocking modal call inside async code"
        raise AssertionError(msg)

    async def aio(self, *args: Any, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.result


@pytest.fixture
def fake_modal(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    sandbox = SimpleNamespace(object_id="sb-1", terminate=AsyncOnly(None))
    fakes = SimpleNamespace(lookup=AsyncOnly("app"), create=AsyncOnly(sandbox))
    monkeypatch.setattr(modal, "Image", FakeImage)
    monkeypatch.setattr(modal.App, "lookup", fakes.lookup)
    monkeypatch.setattr(modal.Sandbox, "create", fakes.create)
    return fakes


async def test_setup_does_not_block_and_builds_a_valid_python_image(fake_modal):
    async with ModalExecutionEnvironment(dependencies=["rich"]) as env:
        assert env.sandbox_id == "sb-1"
    image = fake_modal.create.kwargs["image"]
    # debian_slim already has Python and pip; there is no PyPI package called "python"
    assert image.steps == [("debian_slim", ()), ("pip_install", ("rich",))]
    assert fake_modal.create.kwargs["app"] == "app"


async def test_python_image_without_dependencies(fake_modal):
    async with ModalExecutionEnvironment():
        pass
    assert fake_modal.create.kwargs["image"].steps == [("debian_slim", ())]


async def test_npm_dependencies_are_installed_above_the_scripts(fake_modal):
    for language in ("javascript", "typescript"):
        async with ModalExecutionEnvironment(language=language, dependencies=["lodash", "a b"]):
            pass
        steps = fake_modal.create.kwargs["image"].steps
        assert steps[-1] == ("run_commands", ("cd / && npm install lodash 'a b'",))


def test_modal_extra_includes_anyenv_http_client():
    """ModalExecutionEnvironment.send() calls anyenv.get(), which needs anyenv[httpx2]."""
    from pathlib import Path
    import tomllib

    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    modal_deps: list[str] = pyproject["project"]["optional-dependencies"]["modal"]
    assert any(dep.startswith("anyenv[httpx2]") for dep in modal_deps)
