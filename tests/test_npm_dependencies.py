"""npm dependencies: installed, and where the scripts of the providers find them."""

import json
import logging
import shlex
import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from exxec import (
    E2bExecutionEnvironment,
    HopxExecutionEnvironment,
    LocalExecutionEnvironment,
    MicrosandboxExecutionEnvironment,
    SpritesExecutionEnvironment,
    VercelExecutionEnvironment,
)
from exxec.parse_output import SCRIPT_DIR, npm_install_command


if TYPE_CHECKING:
    from pathlib import Path


needs_npm = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("npm") is None, reason="needs npm and a POSIX shell"
)
PACKAGES = ["lodash", "left pad"]


@needs_npm
@pytest.mark.parametrize(
    ("script_dir", "has_packages"), [("scripts dir", False), ("scripts dir", True), ("home", False)]
)
def test_scripts_and_commands_find_the_packages(
    tmp_path: Path, script_dir: str, has_packages: bool
) -> None:
    package = tmp_path / "my-package"
    package.mkdir()
    (package / "package.json").write_text(
        json.dumps({"name": "my-package", "version": "1.0.0", "main": "index.js"})
    )
    (package / "index.js").write_text("module.exports = 42")
    home, scripts = tmp_path / "home", tmp_path / script_dir
    for directory in (home, scripts):
        directory.mkdir(exist_ok=True)
        (directory / "script.js").write_text("console.log(String(require('my-package')))")
    (home / "package.json").write_text("{}")  # npm would look for one further up
    if has_packages:  # the image comes with some
        (scripts / "node_modules" / "other").mkdir(parents=True)
        (scripts / "node_modules" / "other" / "index.js").touch()
    command = npm_install_command(["../my-package"], str(scripts))
    for _ in range(2):  # also if the link exists already
        subprocess.run(["sh", "-c", command], cwd=home, check=True, capture_output=True)
    for directory in (home, scripts):
        out = subprocess.run(
            ["node", str(directory / "script.js")], capture_output=True, check=False, text=True
        )
        assert out.stdout == "42\n", out.stderr
    assert not (home / "node_modules" / "node_modules").exists()
    assert (scripts / "node_modules").is_symlink() == (scripts != home and not has_packages)


async def test_providers_install_them(monkeypatch: pytest.MonkeyPatch):
    e2b, hopx_ai, microsandbox, sprites, vercel = (
        pytest.importorskip(name)
        for name in ("e2b", "hopx_ai", "microsandbox", "sprites", "vercel.sandbox")
    )

    command = npm_install_command(PACKAGES)
    assert command.startswith("npm install lodash 'left pad' && ")
    assert f"{SCRIPT_DIR}/node_modules" in command
    calls: list[Any] = []

    async def nothing(*_: Any) -> None: ...

    async def record(*args: Any, **_: Any) -> Any:
        calls.append(args)
        return SimpleNamespace(exit_code=0, returncode=0)

    async def create(*_: Any, **__: Any) -> Any:
        commands = SimpleNamespace(run=record)
        return SimpleNamespace(shell=record, stop=nothing, commands=commands, kill=nothing)

    monkeypatch.setattr(e2b.AsyncSandbox, "create", create)
    async with E2bExecutionEnvironment(language="javascript", dependencies=PACKAGES):
        assert calls.pop() == (command,)
    monkeypatch.setattr(hopx_ai.AsyncSandbox, "create", create)
    async with HopxExecutionEnvironment(language="javascript", dependencies=PACKAGES):
        assert calls.pop() == (shlex.join(["sh", "-c", command]),)
    monkeypatch.setattr(microsandbox.Sandbox, "create", create)
    async with MicrosandboxExecutionEnvironment(language="javascript", dependencies=PACKAGES):
        assert calls.pop() == (command,)

    async def enter(*_: Any) -> Any:
        return SimpleNamespace(run_command=record)

    operation = SimpleNamespace(__aenter__=enter, __aexit__=nothing)
    client = SimpleNamespace(create_sandbox=lambda **_: operation, aclose=nothing)
    monkeypatch.setattr(vercel.SandboxClient, "create", lambda **_: client)
    async with VercelExecutionEnvironment(language="typescript", dependencies=PACKAGES):
        assert calls.pop() == ("sh", ["-c", command])

    sprite = SimpleNamespace(delete=lambda: None)
    fake = SimpleNamespace(create_sprite=lambda *_: sprite, close=lambda: None)
    monkeypatch.setattr(sprites, "SpritesClient", lambda **_: fake)
    monkeypatch.setattr(
        SpritesExecutionEnvironment, "_run_command_async", lambda _, *args: record(*args)
    )
    async with SpritesExecutionEnvironment(language="javascript", dependencies=PACKAGES):
        assert calls.pop() == ("sh", "-c", command)


async def test_local_mode_says_that_it_installs_no_npm_packages(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        async with LocalExecutionEnvironment(
            isolated=True, language="javascript", executable="node", dependencies=PACKAGES
        ):
            pass
    assert "npm packages are not installed" in caplog.text
