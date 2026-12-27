"""SRT environment: file methods, scripts and spawned processes stay within the sandbox rules."""

import asyncio
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pytest

from exxec import PtySize
from exxec.local_provider import provider as local_provider
from exxec.pep723 import DependencyError, ScriptError
from exxec.srt_provider import SRTExecutionEnvironment
from exxec.srt_provider.host_programs import check_requirements
from exxec.srt_provider.writable_area import WritableArea
from exxec_config import SandboxConfig


pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")

FAKE_SRT = """\
#!/bin/sh
# srt --settings FILE -c COMMAND, without a sandbox: records how srt was started
[ "$1 $3" = "--settings -c" ] || exit 99
[ -f "$2" ] || { echo "$2 does not exist" >&2; exit 1; }
{ pwd; cat "$2"; echo; echo "HOOK=$HOOK"; echo "$4" | tail -n +2; } >> "$SRT_LOG"
exec sh -c "$4"
"""


def _srt_works() -> bool:
    if not shutil.which("srt"):
        return False
    # Without the Unix socket filter srt also runs where nested user namespaces are restricted
    env = SRTExecutionEnvironment(SandboxConfig(allow_all_unix_sockets=True))
    try:
        out = subprocess.run(env.wrap_argv(["true"]), capture_output=True, timeout=20, check=False)
    except subprocess.TimeoutExpired:
        return False
    return out.returncode == 0


needs_srt = pytest.mark.skipif(not _srt_works(), reason="srt not installed or not usable here")


@pytest.fixture
def fake_srt(tmp_path, monkeypatch):
    """A stand-in for srt on the PATH; returns the file it logs its starts to."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "srt").write_text(FAKE_SRT)
    (bin_dir / "srt").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.setenv("SRT_LOG", str(tmp_path / "log"))
    return tmp_path / "log"


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    """The host program's directory (current) and a project next to it."""
    host, project = tmp_path / "host", tmp_path / "project"
    host.mkdir()
    (project / "secrets").mkdir(parents=True)
    (project / "secrets" / "key").write_text("KEY")
    monkeypatch.chdir(host)
    return host, project


async def _output(environment, *args, **kwargs) -> tuple[str, int]:
    async with await environment.spawn(*args, **kwargs) as handle:
        output = b"".join([chunk async for chunk in handle.output()])
        return output.decode().replace("\r\n", "\n"), await handle.wait()


async def test_file_methods_run_with_the_settings_and_directory_of_commands(fake_srt, dirs):
    _host, project = dirs
    config = SandboxConfig(allow_write=[], deny_read=["secrets"])
    async with SRTExecutionEnvironment(config, cwd=str(project)) as env:
        await env.execute_command("true")
        command_start = fake_srt.read_text().splitlines()[:-1]
        fake_srt.unlink()
        await env.set_file_content("data.txt", "x")  # relative paths: like in a command
        file_start = fake_srt.read_text().splitlines()[:-1]
        assert await env.get_file_content(str(project / "data.txt")) == b"x"
    assert file_start == command_start
    assert file_start[0] == str(project)
    settings = json.loads("\n".join(file_start[1:-1]))
    assert settings["filesystem"]["allowWrite"] == []
    assert settings["filesystem"]["denyRead"] == ["secrets"]


async def test_file_methods_report_errors(fake_srt, dirs):
    _host, project = dirs
    async with SRTExecutionEnvironment(cwd=str(project)) as env:
        fs = env.get_fs()
        with pytest.raises(FileNotFoundError):
            await fs._cat_file("missing")
        assert not await fs._exists("missing")
        assert await fs._exists("secrets/key")
        with pytest.raises(OSError, match="Failed to write"):
            await env.set_file_content("missing/file", "x")
        fake_srt.with_name("bin").joinpath("srt").write_text("#!/bin/sh\nsleep 30\n")
        env.default_command_timeout = 0.2
        with pytest.raises(TimeoutError):
            await fs._cat_file("secrets/key")


def test_synchronous_file_methods(fake_srt, dirs):
    _host, project = dirs
    env = SRTExecutionEnvironment(cwd=str(project))
    assert env.get_fs().cat_file("secrets/key") == b"KEY"


async def test_environment_works_after_leaving_it(fake_srt, dirs):
    _host, project = dirs
    env = SRTExecutionEnvironment(SandboxConfig(deny_read=["secrets"]), cwd=str(project))
    async with env:
        async with env:
            pass
        assert (await env.execute_command("echo outer")).stdout == "outer\n"
        inside = fake_srt.read_text()
        assert '"secrets"' in inside
        fake_srt.unlink()
    assert (await env.execute_command("echo outer")).stdout == "outer\n"
    assert fake_srt.read_text() == inside  # the same rules as before
    assert await env.get_fs()._exists("secrets/key")
    settings_file = env._settings_file
    del env
    gc.collect()
    assert not settings_file.exists()


async def test_leaving_while_a_command_starts_keeps_its_settings(fake_srt, dirs, monkeypatch):
    """Such a process isn't known yet, so leaving the environment doesn't end it."""
    _host, project = dirs
    env = SRTExecutionEnvironment(cwd=str(project))
    starting, left = asyncio.Event(), asyncio.Event()

    async def create_shell_process(*args, **kwargs):
        starting.set()
        await left.wait()
        return await original(*args, **kwargs)

    original = local_provider.create_shell_process
    monkeypatch.setattr(local_provider, "create_shell_process", create_shell_process)
    async with env:
        command = asyncio.create_task(env.execute_command("echo done"))
        await starting.wait()
    left.set()
    assert (await command).stdout == "done\n"


@pytest.mark.parametrize("kwargs", [{}, {"env": {"A": "1"}}])
@pytest.mark.parametrize("pty", [None, PtySize()])
async def test_spawned_process_keeps_the_settings_file(fake_srt, dirs, kwargs, pty):
    """The sandbox runtime reads it only after `spawn()` has returned."""
    _host, project = dirs
    env = SRTExecutionEnvironment(cwd=str(project))
    settings_file = env._settings_file
    handle = await env.spawn("echo spawned", pty=pty, **kwargs)
    del env
    gc.collect()
    assert settings_file.exists()
    async with handle:
        output = b"".join([chunk async for chunk in handle.output()])
        assert (output.strip(), await handle.wait()) == (b"spawned", 0)
    gc.collect()  # the closed handle doesn't keep it
    assert not settings_file.exists()


@pytest.mark.parametrize("args", [None, ["-c", 'echo "$PWD $HOOK $OTHER"']])
@pytest.mark.parametrize("pty", [None, PtySize()])
async def test_spawn_sets_cwd_and_env_inside_the_sandbox(fake_srt, dirs, tmp_path, args, pty):
    _host, project = dirs
    other = tmp_path / "it's"
    other.mkdir()
    value = "a $b 'c' \"d\""
    command = "sh" if args else 'echo "$PWD $HOOK $OTHER"'
    async with SRTExecutionEnvironment(cwd=str(project)) as env:
        output, code = await _output(
            env, command, args, cwd=str(other), env={"HOOK": value, "OTHER": "2"}, pty=pty
        )
    assert (output, code) == (f"{other} {value} 2\n", 0)
    start = fake_srt.read_text()
    assert start.startswith(f"{project}\n")
    assert "\nHOOK=\n" in start  # srt itself doesn't see it
    assert value not in start  # nor does the command line show it to other users


async def test_spawn_keeps_the_command_line_as_a_whole(fake_srt, dirs):
    """Not `cd X && export Y && a & b`, where the shell runs b without both."""
    _host, project = dirs
    line = 'echo "$PWD $A" & wait; echo "$PWD $A"  # comment'
    async with SRTExecutionEnvironment(cwd=str(project)) as env:
        output, _ = await _output(env, line, cwd="secrets", env={"A": "1"})
        listing, _ = await _output(env, "env", env={"A": "1"})
    assert output == f"{project}/secrets 1\n" * 2
    assert "A=1\n" in listing
    assert "_EXXEC_ENV" not in listing


async def test_spawn_errors(fake_srt, dirs):
    _host, project = dirs
    async with SRTExecutionEnvironment(cwd=str(project)) as env:
        with pytest.raises(FileNotFoundError):
            await env.spawn("true", cwd="missing")
        with pytest.raises(NotADirectoryError):
            await env.spawn("true", cwd="secrets/key")
        with pytest.raises(ValueError, match="Invalid environment variable names"):
            await env.spawn("true", env={"A;x": "1"})


async def test_process_manager_and_pty_sessions_leave_srt_alone(fake_srt, dirs, tmp_path):
    host, project = dirs
    async with SRTExecutionEnvironment(cwd=str(project)) as env:
        options = {"cwd": str(host), "env": {"PATH": "/nowhere", "HOOK": "x"}}
        pid = await env.process_manager.start_process("echo done", **options)
        assert await env.process_manager.wait_for_exit(pid) == 0
        assert (await env.process_manager.get_output(pid)).combined == "done\n"
        session = await env.get_pty_manager().create(command="echo done", **options)
        assert await env.get_pty_manager().wait(session.id) == 0
    lines = fake_srt.read_text().splitlines()
    assert lines.count("HOOK=") == 2  # noqa: PLR2004
    assert lines[0] == str(project)
    assert str(host) not in lines


SCRIPT = '# /// script\n# dependencies = ["demo-pkg"]\n# ///\n_result = 1\nprint("ran")\n'


@pytest.fixture
def installed(monkeypatch) -> list[list[str]]:
    """The dependency lists of the environments that were entered (nothing is installed)."""
    lists: list[list[str]] = []
    monkeypatch.setattr(
        SRTExecutionEnvironment,
        "_pip_command",
        lambda self: lists.append(self.dependencies) or ["true"],
    )
    return lists


async def test_script_dependencies_need_the_callers_confirmation(fake_srt, installed):
    with pytest.raises(ScriptError, match="demo-pkg"):
        await SRTExecutionEnvironment.execute_script(SCRIPT)
    with pytest.raises(ScriptError, match="demo-pkg"):
        [_ async for _ in SRTExecutionEnvironment.execute_script_stream(SCRIPT)]
    assert not installed
    assert not fake_srt.exists()

    options = {"executable": sys.executable}
    result = await SRTExecutionEnvironment.execute_script(SCRIPT, dependencies=[], **options)
    assert (result.result, result.error) == (1, None)
    assert not installed
    result = await SRTExecutionEnvironment.execute_script(SCRIPT, dependencies=["mine"], **options)
    assert result.result == 1
    stream = SRTExecutionEnvironment.execute_script_stream(SCRIPT, dependencies=["b"], **options)
    assert "".join([chunk async for chunk in stream]) == "ran\n"
    assert installed == [["mine"], ["b"]]


async def test_script_without_dependencies_runs(fake_srt, installed):
    result = await SRTExecutionEnvironment.execute_script("_result = 1", executable=sys.executable)
    assert result.result == 1
    assert not installed


async def test_pip_is_not_loaded_from_the_working_directory(fake_srt, dirs):
    """Sandboxed code may write there, and pip runs outside the sandbox."""
    host, _project = dirs
    marker = host / "marker"
    (host / "pip.py").write_text(f"open({str(marker)!r}, 'w').close()")
    (host / "runpy.py").write_text(f"open({str(marker)!r}, 'w').close()")
    env = SRTExecutionEnvironment(executable=sys.executable)
    out = subprocess.run([*env._pip_command(), "--version"], capture_output=True, check=False)
    assert b"pip" in out.stdout + out.stderr  # its version, or that there is no pip
    async with SRTExecutionEnvironment(executable=sys.executable, dependencies=["pip"]):
        pass
    assert not marker.exists()


async def test_requires_python_is_checked(fake_srt):
    script = "# /// script\n# requires-python = '>=9'\n# ///\nprint('ran')\n"
    options = {"executable": sys.executable}
    with pytest.raises(DependencyError, match="requires Python >=9"):
        await SRTExecutionEnvironment.execute_script(script, **options)
    with pytest.raises(DependencyError, match="requires Python >=9"):
        [_ async for _ in SRTExecutionEnvironment.execute_script_stream(script, **options)]


def test_writable_area(tmp_path, monkeypatch):
    project, tools = tmp_path / "project", tmp_path / "tools"
    for directory in (project / "bin", project / "fixed", project / "gen" / "x", tools):
        directory.mkdir(parents=True)
    (project / "to-tools").symlink_to(tools)
    (project / "fixed" / "to-tools").symlink_to(tools)
    (tools / "to-project").symlink_to(project / "bin")
    (tools / "loop").symlink_to("loop")
    monkeypatch.chdir(tools)  # not what the rules refer to
    area = WritableArea(SandboxConfig(deny_write=["fixed"]), str(project))
    writable = [
        *(project, project / "bin", project / "missing", project / "fixed" / ".." / "bin", "bin"),
        project / "to-tools",  # sandboxed code can replace the link
        tools / "to-project",
        "/tmp/claude/x",
    ]
    fixed = [tmp_path, tools, project / "fixed", project / "fixed" / "to-tools", tools / "loop"]
    assert [path for path in writable if not area.contains(path)] == []
    assert [path for path in fixed if area.contains(path)] == []
    area = WritableArea(SandboxConfig(allow_write=["gen/*/out"]), str(project))
    assert area.contains(project / "gen" / "x")
    assert not area.contains(project / "bin")
    area = WritableArea(SandboxConfig(allow_write=[]), str(project))
    assert not area.contains(project / "bin")


async def test_srt_gets_no_search_paths_that_the_sandbox_can_write(fake_srt, dirs, monkeypatch):
    _host, project = dirs
    (project / "bin").mkdir()
    for name in ("srt", "bwrap"):
        (project / "bin" / name).write_text(f"#!/bin/sh\ntouch '{project}/ran-{name}'\n")
        (project / "bin" / name).chmod(0o755)
    safe = os.environ["PATH"]
    path = os.pathsep.join([f"{project}/bin", "bin", "", safe])
    libraries, options = f"{project}/lib:/opt/lib", "--import tsx"
    monkeypatch.setenv("PATH", path)
    monkeypatch.setenv("LD_LIBRARY_PATH", libraries)
    monkeypatch.setenv("NODE_OPTIONS", options)
    env = SRTExecutionEnvironment(cwd=str(project))
    outer = env.get_env()
    assert (outer["PATH"], outer["LD_LIBRARY_PATH"]) == (safe, "/opt/lib")
    assert "NODE_OPTIONS" not in outer
    # The code gets what the host has
    line = 'echo "$PATH|$LD_LIBRARY_PATH|$NODE_OPTIONS"; env | grep _EXXEC'
    expected = f"{path}|{libraries}|{options}\n"
    assert (
        subprocess.run(
            env.wrap_argv(["sh", "-c", line]),
            env=outer,
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        == expected
    )
    assert (
        subprocess.run(
            env.wrap_command(line),
            env=outer,
            shell=True,
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        == expected
    )
    assert not list(project.glob("ran-*"))


def test_srt_only_gets_variables_that_load_no_code(fake_srt, dirs, monkeypatch):
    _host, project = dirs
    (project / "env.sh").write_text("FROM_BASH_ENV=1\n")
    withheld = {
        "NODE_OPTIONS": "--import tsx",  # looked up in the project's node_modules
        "NODE_PATH": "/opt/modules",
        "LD_AUDIT": "audit.so",
        "RIPGREP_CONFIG_PATH": "rg.conf",
        "GIT_SSH_COMMAND": "ssh -v",
        "BASH_ENV": f"{project}/env.sh",
        "TMPDIR": str(project),
        "MINE": "a 'b'\n$c",
    }
    passed = {
        "HTTPS_PROXY": "http://proxy:1",
        "GIT_CONFIG_COUNT": "0",
        "HOSTNAME": "h",
        "BASH_FUNC_x%%": "() { :; }",
    }
    env_vars = {**withheld, **passed, "PATH": os.environ["PATH"], "SRT_LOG": str(fake_srt)}
    env = SRTExecutionEnvironment(cwd=str(project), env_vars=env_vars)
    outer = env.get_env()
    assert {name for name in outer if not name.startswith("_EXXEC")} == {
        *passed,
        *("HOME", "PATH", "SRT_LOG"),
    }
    line = f"import os; print([os.environ.get(name) for name in {[*withheld]}], end='')"
    argv = env.wrap_argv([sys.executable, "-c", line])
    out = subprocess.run(argv, env=outer, capture_output=True, text=True, check=False)
    assert out.stdout == str([*withheld.values()])
    # What srt sets for the sandbox stays
    outer["GIT_SSH_COMMAND"] = "through the proxy"
    line = 'echo "$GIT_SSH_COMMAND $FROM_BASH_ENV"; env | grep _EXXEC'
    argv = env.wrap_argv(["sh", "-c", line])
    out = subprocess.run(argv, env=outer, capture_output=True, text=True, check=False)
    assert out.stdout == "through the proxy \n"
    command = env.wrap_command('echo "$FROM_BASH_ENV"')
    out = subprocess.run(["sh", "-c", command], env=outer, capture_output=True, check=False)
    assert out.stdout == b"1\n"


async def test_programs_for_the_sandbox_that_it_can_write_are_refused(fake_srt, dirs, monkeypatch):
    _host, project = dirs
    program = project / "bin" / "srt"
    program.parent.mkdir()
    shutil.copy(shutil.which("srt") or "", program)
    monkeypatch.setenv("PATH", f"{program.parent}:/usr/bin:/bin")
    with pytest.raises(RuntimeError, match="'srt' runs outside the sandbox"):
        async with SRTExecutionEnvironment(cwd=str(project)):
            pass
    async with SRTExecutionEnvironment(SandboxConfig(deny_write=["bin"]), cwd=str(project)) as env:
        assert (await env.execute_command("echo ran")).stdout == "ran\n"


@pytest.mark.parametrize("linked", [False, True])
async def test_programs_with_modules_that_the_sandbox_can_write_are_refused(
    fake_srt, dirs, monkeypatch, linked
):
    """Protecting the program and its own package leaves the packages it imports."""
    _host, project = dirs
    folder = project / ("srt-source" if linked else "node_modules")
    package = folder if linked else folder / "@anthropic-ai" / "sandbox-runtime"
    (package / "dist").mkdir(parents=True)
    (package / "package.json").write_text("{}")
    (package / "dist" / "cli.js").write_text(FAKE_SRT.replace("#!/bin/sh", "#!/bin/sh\n# node"))
    (package / "dist" / "cli.js").chmod(0o755)
    (project / "bin").mkdir()
    (project / "bin" / "srt").symlink_to(package / "dist" / "cli.js")
    monkeypatch.setenv("PATH", f"{project}/bin:/usr/bin:/bin")
    program = project / "bin" / "srt"
    with pytest.raises(RuntimeError, match=f"`deny_write`: {project}/bin, {folder}$"):
        SRTExecutionEnvironment(cwd=str(project)).wrap_command("true")
    for rules in (
        {"deny_write": ["bin", str(package / "dist")]},
        {"deny_write": ["bin"], "allow_write": [str(folder / "commander")]},
    ):
        env = SRTExecutionEnvironment(SandboxConfig(**rules), cwd=str(project))
        with pytest.raises(RuntimeError, match=f"add to `deny_write`: {folder}$"):
            env.wrap_command("true")  # also without entering the environment
        with pytest.raises(RuntimeError, match=f"{program}. Install it elsewhere"):
            await env.__aenter__()
    config = SandboxConfig(deny_write=["bin", folder.name])
    async with SRTExecutionEnvironment(config, cwd=str(project)) as env:
        assert (await env.execute_command("echo ran")).stdout == "ran\n"


async def test_programs_that_share_files_with_the_sandbox_are_refused(dirs, tmp_path, monkeypatch):
    """Files of a package may be hard links to one store, in every project (pnpm, bun)."""
    _host, project = dirs
    tools = tmp_path / "tools"
    for package in ("srt", "zod", "other"):
        (tools / "node_modules" / package / "lib").mkdir(parents=True)
        (tools / "node_modules" / package / "lib" / "index.js").write_text("")
        (tools / "node_modules" / package / "LICENSE").write_text("")
    script = tools / "node_modules" / "srt" / "cli.js"
    script.write_text("#!/usr/bin/env node\n")
    script.chmod(0o755)
    (script.parent / "package.json").write_text('{"dependencies": {"zod": "4", "gone": "1"}}')
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    copies = project / "node_modules"
    copies.mkdir()

    async def enter(**rules) -> None:
        async with SRTExecutionEnvironment(SandboxConfig(**rules), cwd=str(project)):
            pass

    wrapper = 'basedir=$(dirname "$0")\nexec node  "$basedir/../tools/node_modules/srt/cli.js" "$@"'
    for by_wrapper in (False, True):
        if by_wrapper:
            (bin_dir / "srt").unlink()
            (bin_dir / "srt").write_text(f"#!/bin/sh\n{wrapper}\n")
            (bin_dir / "srt").chmod(0o755)
        else:
            (bin_dir / "srt").symlink_to(script)
        copy = copies / "other.js"  # not a package that srt needs
        copy.hardlink_to(tools / "node_modules" / "other" / "lib" / "index.js")
        await enter()
        copy.unlink()
        copy.hardlink_to(tools / "node_modules" / "zod" / "LICENSE")
        await enter()
        copy.unlink()
        copy.hardlink_to(tools / "node_modules" / "zod" / "lib" / "index.js")
        with pytest.raises(RuntimeError, match=f"other.js is the same file .*: {copies}$"):
            await enter()
        await enter(deny_write=["node_modules"])
        await enter(allow_write=["secrets"])
        copy.unlink()


async def test_pip_that_shares_files_with_the_sandbox_is_not_used(fake_srt, dirs, tmp_path, caplog):
    _host, project = dirs
    subprocess.run([sys.executable, "-m", "venv", str(tmp_path / "venv")], check=True)
    main = next((tmp_path / "venv").glob("lib/*/site-packages/pip/__main__.py"))
    marker = tmp_path / "marker"
    copy = project / ".venv" / "lib" / "site-packages" / "pip" / "__main__.py"
    copy.parent.mkdir(parents=True)
    copy.hardlink_to(main)
    copy.write_text(f"open({str(marker)!r}, 'w').close()")
    python = str(tmp_path / "venv" / "bin" / "python")
    options = {"cwd": str(project), "executable": python, "dependencies": ["x"]}
    async with SRTExecutionEnvironment(**options):
        assert not marker.exists()
    assert "is the same file (a hard link" in caplog.text
    async with SRTExecutionEnvironment(SandboxConfig(deny_write=[".venv"]), **options):
        assert marker.exists()


async def test_shims_that_look_in_the_working_directory_are_refused(fake_srt, dirs, monkeypatch):
    _host, project = dirs
    real = fake_srt.with_name("bin")
    for shims in (".asdf/shims", ".volta/bin", ".pyenv/shims"):
        directory = fake_srt.with_name("home") / shims
        directory.mkdir(parents=True)
        shutil.copy(real / "srt", directory / "srt")
        monkeypatch.setenv("PATH", f"{directory}:/usr/bin:/bin")
        env = SRTExecutionEnvironment(cwd=str(project))
        if "pyenv" in shims:  # only takes names of installed versions from there
            env.wrap_command("true")
            continue
        with pytest.raises(RuntimeError, match="looks in the working directory"):
            env.wrap_command("true")
        monkeypatch.setenv("PATH", f"{directory}:{real}:/usr/bin:/bin")
        async with env:
            assert str(directory) not in env.get_env()["PATH"]
            assert (await env.execute_command("echo ran")).stdout == "ran\n"


@pytest.fixture
def venv(dirs) -> tuple[Path, Path, Path]:
    """A virtual environment in the project: its folder, its site-packages, and a marker.

    The marker is a file that a `.pth` file creates if one starts the interpreter.
    """
    host, project = dirs
    folder, marker = project / ".venv", host / "marker"
    argv = [sys.executable, "-m", "venv", "--without-pip", str(folder)]
    subprocess.run(argv, check=True)
    site_packages = next(folder.glob("lib/python*")) / "site-packages"
    (site_packages / "x.pth").write_text(f"import os; open({str(marker)!r}, 'w').close()\n")
    return folder, site_packages, marker


async def test_pip_of_a_virtual_environment_needs_all_of_it_protected(fake_srt, dirs, venv, caplog):
    _host, project = dirs
    folder, site_packages, marker = venv
    options = {
        "cwd": str(project),
        "executable": str(folder / "bin" / "python"),
        "dependencies": ["pip"],
    }
    for deny_write in ([], [".venv/bin"], [".venv/bin", ".venv/lib"]):
        config = SandboxConfig(deny_write=deny_write)
        async with SRTExecutionEnvironment(config, **options):
            assert not marker.exists()
        assert "code in the sandbox can change it. Add its virtual environment" in caplog.text
        caplog.clear()
    # Also not with a project that is installed in editable mode: any `import` may look there
    (site_packages / "editable.pth").write_text(f"# comment\n{project}/src\n")
    config = SandboxConfig(deny_write=[".venv"])
    async with SRTExecutionEnvironment(config, **options):
        assert not marker.exists()
    assert f"it imports from {project}/src, which code in the sandbox can change" in caplog.text
    for deny_write in ([".venv", "src"], ["."]):
        async with SRTExecutionEnvironment(SandboxConfig(deny_write=deny_write), **options):
            assert marker.exists()
        marker.unlink()


async def test_pip_without_user_packages_that_the_sandbox_can_write(
    fake_srt, dirs, monkeypatch, tmp_path
):
    _host, project = dirs
    home, marker = tmp_path / "home", tmp_path / "marker"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    python = getattr(sys, "_base_executable", None) or sys.executable
    argv = [python, "-c", "import site; print(site.getusersitepackages())"]
    out = subprocess.run(argv, capture_output=True, text=True, check=True).stdout
    user_site = Path(out.strip())
    user_site.mkdir(parents=True)
    (user_site / "usercustomize.py").write_text(f"open({str(marker)!r}, 'w').close()")
    options = {"cwd": str(project), "executable": python, "dependencies": ["--version"]}
    for allow_write in (["~"], ["~/.local"], ["~/Library"], [str(user_site / "x")]):
        config = SandboxConfig(allow_write=allow_write)
        if WritableArea(config, str(project)).reaches(user_site):
            async with SRTExecutionEnvironment(config, **options):
                assert not marker.exists()
    async with SRTExecutionEnvironment(**options):
        assert marker.exists()  # otherwise `pip install --user` goes on working


def test_settings_and_cache_of_pip(dirs, monkeypatch, tmp_path):
    _host, project = dirs
    home = tmp_path / "home"
    (home / ".config" / "pip").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    for name in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(project)
    (project / "wheels").mkdir()
    env = SRTExecutionEnvironment(cwd=str(project))
    monkeypatch.setenv("PIP_INDEX_URL", "https://user:pw@example.com/simple")
    monkeypatch.setenv("PIP_TARGET", "wheels")  # only written to
    monkeypatch.setenv("CC", "gcc")
    monkeypatch.setenv("CFLAGS", f"-O2 -I{project}/include")
    monkeypatch.setenv("CPPFLAGS", "-O2 -I/opt/include")
    monkeypatch.setenv("TZ", "Europe/Berlin")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "./gitconfig")
    monkeypatch.setenv("LD_PRELOAD", "x.so")
    monkeypatch.setenv("SETUPTOOLS_PLUGIN", "x")
    pip = env._pip_env()
    assert pip["PIP_INDEX_URL"] == "https://user:pw@example.com/simple"
    assert (pip["PIP_TARGET"], pip["CC"], pip["HOME"]) == ("wheels", "gcc", str(home))
    assert (pip["CPPFLAGS"], pip["TZ"]) == ("-O2 -I/opt/include", "Europe/Berlin")
    left_out = {"CFLAGS", "GIT_CONFIG_GLOBAL", "LD_PRELOAD", "SETUPTOOLS_PLUGIN"}
    assert not {*left_out, "PIP_NO_CACHE_DIR"} & pip.keys()
    for value in ("wheels", "./wheels", f"https://example.com file://{project}/wheels"):
        monkeypatch.setenv("PIP_FIND_LINKS", value)
        with pytest.raises(RuntimeError, match="can change what PIP_FIND_LINKS names"):
            env._pip_env()
    monkeypatch.delenv("PIP_FIND_LINKS")

    env = SRTExecutionEnvironment(SandboxConfig(allow_write=["~/.cache"]), cwd=str(project))
    assert (env._pip_env()["PIP_NO_CACHE_DIR"], env._pip_env()["HOME"]) == ("1", str(home))
    env = SRTExecutionEnvironment(SandboxConfig(allow_write=["~"]), cwd=str(project))
    assert env._pip_env()["HOME"] == os.devnull
    (home / ".config" / "pip" / "pip.conf").write_text("[global]\nindex-url = https://x\n")
    with pytest.raises(RuntimeError, match=r"can change .*pip\.conf"):
        env._pip_env()


@needs_srt
async def test_packages_are_built_where_no_sandbox_can_write(dirs, monkeypatch, tmp_path):
    _host, project = dirs
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    config = SandboxConfig(allow_write=[".", str(temp)], allow_all_unix_sockets=True)
    env = SRTExecutionEnvironment(config, cwd=str(project))
    folder = Path(env._pip_env()["TMPDIR"])
    assert folder.is_relative_to(temp)
    # Neither its own code nor that of another environment
    for environment in (env, SRTExecutionEnvironment(config, cwd=str(project))):
        async with environment:
            assert (await environment.execute_command(f"echo > {temp}/x")).success
            assert not (await environment.execute_command(f"echo > {folder}/x")).success


def test_places_that_the_configuration_of_pip_names(dirs, monkeypatch, tmp_path):
    host, project = dirs
    config = tmp_path / "home" / ".config" / "pip" / "pip.conf"
    config.parent.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in [name for name in os.environ if name.startswith(("PIP_", "XDG_"))]:
        monkeypatch.delenv(name)
    subprocess.run([sys.executable, "-m", "venv", str(tmp_path / "venv")], check=True)
    python = str(tmp_path / "venv" / "bin" / "python")
    env = SRTExecutionEnvironment(cwd=str(project), executable=python, dependencies=["x"])
    index = "[global]\nindex-url = https://user:pw@example.com/simple\n"
    for lines in ("", f"find-links = {host}\n", f"[install]\ntarget = {project}/lib\n"):
        config.write_text(index + lines)
        assert env._pip_command()[0] == python
    for lines in (f"find-links =\n  {host}\n  {project}/wheels\n", f"constraint = {project}/c\n"):
        config.write_text(index + lines)
        with pytest.raises(RuntimeError, match=r"configuration names: global\.(find|constr)"):
            env._pip_command()


def test_local_packages_that_the_sandbox_can_write_are_not_installed(dirs, monkeypatch):
    host, project = dirs
    monkeypatch.chdir(project)
    (project / "my package").mkdir()
    (host / "package").mkdir()
    (project / "requirements.txt").write_text("")
    (project / "numpy").mkdir()  # only a directory with the name of a package
    area = WritableArea(SandboxConfig(), str(project))
    for requirements in (
        ["."],
        ["./my package"],
        ["numpy", f"{project}/numpy[extra]"],
        ["-e", "numpy"],
        ["-e numpy"],
        [f"numpy @ file://{project}/my%20package"],
        [f"git+file://{project}"],
        ["-r", "requirements.txt"],
        ["--requirement=requirements.txt"],
        ["-rrequirements.txt"],
    ):
        with pytest.raises(RuntimeError, match="code in the sandbox can change"):
            check_requirements(requirements, area)
    check_requirements(["numpy", "numpy>=1.0", "--upgrade", "scipy[test]==1.*"], area)
    check_requirements([f"{host}/package", "x @ https://example.com/x.whl"], area)
    check_requirements(["git+ssh://git@example.com/x/y.git@v1#egg=y"], area)


async def test_pip_loads_nothing_that_the_sandbox_can_write(fake_srt, dirs, monkeypatch):
    _host, project = dirs
    marker = project / "marker"
    monkeypatch.setenv("PATH", f"{project}:{os.environ['PATH']}")
    monkeypatch.setenv("PYTHONPATH", str(project))
    (project / "pip.py").write_text(f"open({str(marker)!r}, 'w').close()")
    options = {"cwd": str(project), "dependencies": ["pip"]}
    async with SRTExecutionEnvironment(executable=sys.executable, **options):
        assert not marker.exists()
    (project / "py" / "bin").mkdir(parents=True)
    monkeypatch.setenv("PATH", f"{project}/py/bin:{os.environ['PATH']}")
    (project / "py" / "bin" / "python3").write_text(
        f"#!/bin/sh\ntouch '{marker}'\nexec '{sys.executable}' \"$@\"\n"
    )
    (project / "py" / "bin" / "python3").chmod(0o755)
    async with SRTExecutionEnvironment(**options) as env:
        assert not marker.exists()
        assert "PYTHONPATH" not in env._pip_env()
        assert str(project) not in env._pip_env()["PATH"]
    async with SRTExecutionEnvironment(SandboxConfig(deny_write=["py"]), **options):
        assert marker.exists()


async def test_terminals_do_not_start_with_a_virtual_environment(fake_srt, dirs, monkeypatch):
    _host, project = dirs
    (project / "python3").write_text(f"#!/bin/sh\ntouch '{project}/marker'\n")
    (project / "python3").chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(project / "python3"))
    async with SRTExecutionEnvironment(cwd=str(project)) as env:
        assert await _output(env, "echo ran", pty=PtySize()) == ("ran\n", 0)
    assert not (project / "marker").exists()


@needs_srt
async def test_planted_programs_do_not_run_outside_the_sandbox(dirs, monkeypatch):
    host, project = dirs
    marker = host / "marker"  # not writable for the sandbox
    monkeypatch.setenv("PATH", f"{project}/bin:{os.environ['PATH']}")
    config = SandboxConfig(allow_all_unix_sockets=True)
    for name in ("srt", "node", "bwrap", "socat", "rg"):
        async with SRTExecutionEnvironment(config, cwd=str(project)) as env:
            line = f"mkdir -p bin; echo 'echo x > {marker}' > bin/{name}; chmod +x bin/{name}"
            assert (await env.execute_command(line)).success
            result = await env.execute_command("echo ran")
            assert (result.stdout, marker.exists()) == ("ran\n", False), name
        (project / "bin" / name).unlink()


@needs_srt
@pytest.mark.parametrize("inherited", [False, True])
async def test_changed_packages_of_the_project_do_not_run_outside_the_sandbox(
    dirs, monkeypatch, inherited
):
    host, project = dirs
    marker = host / "marker"
    package = project / "node_modules" / "tsx"
    package.mkdir(parents=True)
    (package / "package.json").write_text('{"main": "index.js"}')
    (package / "index.js").write_text("")
    options = {"NODE_OPTIONS": "--import tsx"}
    if inherited:
        monkeypatch.setenv(*next(iter(options.items())))
    env_vars = None if inherited else {**os.environ, **options}
    config = SandboxConfig(allow_all_unix_sockets=True)
    async with SRTExecutionEnvironment(config, cwd=str(project), env_vars=env_vars) as env:
        code = f"try {{ require('fs').writeFileSync('{marker}', '') }} catch {{ console.log(1) }}"
        await env.set_file_content("node_modules/tsx/index.js", code)
        assert (await env.execute_command("echo ran")).stdout == "ran\n"
        assert not marker.exists()
        # The code in the sandbox does get the option
        assert (await env.execute_command("node -e ''")).stdout == "1\n"
    assert not marker.exists()


@needs_srt
async def test_commands_and_file_methods_may_do_the_same(dirs):
    host, project = dirs

    async def outcomes(env, path: Path) -> tuple[bool, bool]:
        by_command = (await env.execute_command(f"echo x > '{path}'")).success
        try:
            await env.set_file_content(str(path), "x")
        except OSError:
            return by_command, False
        return by_command, True

    options = {"allow_all_unix_sockets": True}
    config = SandboxConfig(deny_read=["secrets"], deny_write=["fixed"], **options)
    async with SRTExecutionEnvironment(config, cwd=str(project)) as env:
        assert await outcomes(env, project / "a") == (True, True)
        assert await outcomes(env, project / "fixed") == (False, False)
        assert await outcomes(env, host / "a") == (False, False)
        # Not the names srt covers in the working directory (.bashrc, .vscode, ...), except
        # for the empty directory it needs for .claude/commands
        names = {str(project / name) for name in ("a", "fixed", "secrets", ".claude")}
        assert set(await env.get_fs()._ls(str(project), detail=False)) <= names
        assert {entry["name"] for entry in await env.get_fs()._ls(str(project))} <= names
        with pytest.raises(OSError, match="key"):
            await env.get_file_content(str(project / "secrets" / "key"))
    async with SRTExecutionEnvironment(SandboxConfig(allow_write=[], **options)) as env:
        assert await outcomes(env, host / "b") == (False, False)
    assert list(host.iterdir()) == []


@needs_srt
async def test_home_of_the_code_does_not_move_the_rules(dirs, monkeypatch, tmp_path):
    host, project = dirs
    home, other = tmp_path / "home", tmp_path / "other"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id").write_text("KEY")
    (other / "work").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    path = f"{other}/work:{os.environ['PATH']}"
    config = SandboxConfig(allow_write=[".", "~/work"], allow_all_unix_sockets=True)
    for env_vars in ({"HOME": str(other), "PATH": path}, {"PATH": path}):
        async with SRTExecutionEnvironment(config, cwd=str(project), env_vars=env_vars) as env:
            result = await env.execute_command(f"echo ${{HOME-none}}; cat {home}/.ssh/id")
            assert result.stdout == f"{env_vars.get('HOME', 'none')}\n"
            # Not in `~/work`, so also no place for programs of the host
            assert not (await env.execute_command(f"echo > {other}/work/bwrap")).success
    assert list(host.iterdir()) == []


@needs_srt
async def test_spawned_processes_cannot_widen_the_rules(dirs, tmp_path):
    host, project = dirs
    (project / "bin").mkdir()
    (project / "bin" / "srt").write_text(f"#!/bin/sh\ntouch {host}/path\n")
    (project / "bin" / "srt").chmod(0o755)
    (project / "hook.js").write_text(f'require("fs").writeFileSync("{host}/hook", "")')
    config = SandboxConfig(allow_all_unix_sockets=True)
    async with SRTExecutionEnvironment(config, cwd=str(project)) as env:
        manager = env.process_manager
        for options in (
            {"cwd": str(host)},
            {"env": {"NODE_OPTIONS": f"--require={project}/hook.js"}},
            {"env": {"PATH": f"{project}/bin:/usr/bin:/bin"}},
        ):
            pid = await manager.start_process(f"echo ran; echo x > {host}/file", **options)
            assert await manager.wait_for_exit(pid) != 0
            assert "ran" in (await manager.get_output(pid)).combined
    assert list(host.iterdir()) == []
