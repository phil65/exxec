"""SSH command/code paths against the in-process asyncssh test server."""

import asyncio
import shutil
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest


pytest.importorskip("asyncssh")

from exxec.events import OutputEvent, ProcessCompletedEvent, ProcessErrorEvent
from tests.test_spawn_ssh import ssh_server  # noqa: F401


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from exxec.ssh_provider import SshExecutionEnvironment


pytestmark = [
    pytest.mark.skipif(sys.platform == "win32", reason="test server requires POSIX"),
    pytest.mark.skipif(shutil.which("uv") is None, reason="ssh env verifies uv on the remote"),
]


@pytest.fixture
async def env(ssh_server: int, tmp_path: Path) -> AsyncIterator[SshExecutionEnvironment]:  # noqa: F811
    from exxec.ssh_provider import SshExecutionEnvironment

    work_dir = tmp_path / "work dir"
    work_dir.mkdir()
    ssh_env = SshExecutionEnvironment(
        host="127.0.0.1",
        port=ssh_server,
        username="tester",
        password="secret",
        cwd=str(work_dir),
        env_vars={"VAL": "it's $(echo expanded)"},
        known_hosts=None,
        default_command_timeout=None,
    )
    async with ssh_env:
        yield ssh_env


async def test_write_file_content_with_eof_line(env: SshExecutionEnvironment, tmp_path: Path):
    target = tmp_path / "out.txt"
    marker = tmp_path / "injected"
    content = f"before\nEOF\ntouch {marker}\nafter"
    await env.write_file(str(target), content)
    assert target.read_text() == content
    assert not marker.exists()


async def test_env_values_are_not_expanded(env: SshExecutionEnvironment):
    result = await env.execute_command('printf %s "$VAL"')
    assert result.stdout == "it's $(echo expanded)"


async def test_cwd_with_spaces(env: SshExecutionEnvironment, tmp_path: Path):
    result = await env.execute_command("pwd")
    assert result.success, result.error
    assert result.stdout == f"{tmp_path / 'work dir'}\n"


async def test_execute_command_builtins_with_timeout(env: SshExecutionEnvironment):
    result = await env.execute_command("cd / && pwd", timeout=5)
    assert result.success, result.error
    assert result.stdout == "/\n"


@pytest.mark.parametrize("method", ["execute_command", "stream_command"])
async def test_command_that_reads_stdin_gets_eof(env: SshExecutionEnvironment, method: str):
    async with asyncio.timeout(10):
        if method == "execute_command":
            result = await env.execute_command("cat; echo done")
            assert result.stdout == "done\n"
        else:
            events = [e async for e in env.stream_command("cat; echo done")]
            assert "".join(e.data for e in events if isinstance(e, OutputEvent)) == "done\n"


async def test_write_empty_file(env: SshExecutionEnvironment, tmp_path: Path):
    target = tmp_path / "empty.txt"
    async with asyncio.timeout(10):
        await env.write_file(str(target), "")
    assert target.read_text() == ""


async def test_stream_command_exit_code_and_order(env: SshExecutionEnvironment):
    cmd = "echo one; echo two >&2; echo three; exit 3"
    events = [e async for e in env.stream_command(cmd)]
    assert "".join(e.data for e in events if isinstance(e, OutputEvent)) == "one\ntwo\nthree\n"
    assert isinstance(events[-1], ProcessErrorEvent)
    assert events[-1].exit_code == 3  # noqa: PLR2004


async def test_stream_command_builtins(env: SshExecutionEnvironment):
    events = [e async for e in env.stream_command("cd / && pwd")]
    assert "".join(e.data for e in events if isinstance(e, OutputEvent)) == "/\n"
    assert isinstance(events[-1], ProcessCompletedEvent)


async def test_execute_python_with_eof_line(env: SshExecutionEnvironment):
    code = 'doc = """\nEOF\necho INJECTED\n"""\nprint(doc.split()[0])'
    result = await env.execute(code)
    assert result.success, result.error
    assert result.stdout == "EOF\n"


async def test_execute_command_non_utf8_output(env: SshExecutionEnvironment):
    result = await env.execute_command(r"printf 'ok\377\n'; echo more")
    assert result.success, result.error
    assert result.exit_code == 0
    assert result.stdout == "ok�\nmore\n"


async def test_concurrent_execute_keeps_scripts_apart(env: SshExecutionEnvironment):
    first, second = await asyncio.gather(
        env.execute("import time\ntime.sleep(0.5)\nprint('first')"),
        env.execute("print('second')"),
    )
    assert first.success, first.error
    assert second.success, second.error
    assert first.stdout == "first\n"
    assert second.stdout == "second\n"


async def test_execute_leaves_no_scripts(env: SshExecutionEnvironment, tmp_path: Path):
    result = await env.execute("print('hi')")
    assert result.success, result.error
    assert list((tmp_path / "work dir").iterdir()) == []


RUNS_UNTIL_TERM = """\
trap 'echo x > ended; exit' TERM
echo x > running
while :; do sleep 0.05; done
"""


async def _wait_for(file: Path) -> None:
    async with asyncio.timeout(20):
        while not file.exists():
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("script", [RUNS_UNTIL_TERM, f"({RUNS_UNTIL_TERM}) &"])
async def test_time_limit_ends_what_keeps_the_output_open(
    env: SshExecutionEnvironment, tmp_path: Path, script: str
):
    """Also something in the background, when the command itself has ended."""
    async with asyncio.timeout(20):
        result = await env.execute_command(f"echo out; {script}", timeout=1)
    assert (result.error_type, result.exit_code) == ("TimeoutError", 124)
    assert result.error == "Command timed out after 1 seconds"
    assert result.stdout is not None
    assert result.stdout.startswith("out\n")
    assert (tmp_path / "work dir" / "ended").exists()


@pytest.mark.parametrize("method", ["execute_command", "execute"])
@pytest.mark.parametrize("limit", [None, 60])
async def test_cancelled_calls_end_the_command(
    env: SshExecutionEnvironment, tmp_path: Path, method: str, limit: float | None
):
    env.default_command_timeout = limit
    code = f"import subprocess\nsubprocess.run(['sh', '-c', {RUNS_UNTIL_TERM!r}])"
    call = (
        env.execute_command(RUNS_UNTIL_TERM) if method == "execute_command" else env.execute(code)
    )
    task = asyncio.ensure_future(call)
    await _wait_for(tmp_path / "work dir" / "running")
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await _wait_for(tmp_path / "work dir" / "ended")


async def test_time_limit_of_code(env: SshExecutionEnvironment):
    env.default_command_timeout = 2
    code = "import time\nprint('before', flush=True)\ntime.sleep(60)"
    result = await env.execute(code)
    assert (result.error_type, result.exit_code) == ("TimeoutError", 124)
    assert result.error == "Execution timed out after 2 seconds"
    last = [event async for event in env.stream_code(code)][-1]
    assert isinstance(last, ProcessErrorEvent)
    assert (last.error_type, last.exit_code) == ("TimeoutError", 124)


@pytest.mark.parametrize("method", ["execute_command", "execute", "stream_code"])
async def test_lost_connection_is_an_error(
    env: SshExecutionEnvironment, tmp_path: Path, method: str
):
    code = (
        "import os, time\nprint('before', flush=True)\nopen('running', 'w').close()\n"
        "time.sleep(5)\nos._exit(0)"
    )
    script = "echo before; echo x > running; sleep 5"
    if method == "stream_code":

        async def last_event() -> ProcessCompletedEvent | ProcessErrorEvent:
            events = [event async for event in env.stream_code(code)]
            assert isinstance(events[-1], ProcessCompletedEvent | ProcessErrorEvent)
            return events[-1]

        call = last_event()
    else:
        call = env.execute(code) if method == "execute" else env.execute_command(script)
    task = asyncio.ensure_future(call)
    await _wait_for(tmp_path / "work dir" / "running")
    assert env.connection is not None
    env.connection.abort()
    outcome = await task
    assert not isinstance(outcome, ProcessCompletedEvent)
    assert (outcome.error, outcome.error_type) == ("SSH connection lost", "ConnectionError")
    assert outcome.exit_code == 255  # noqa: PLR2004


async def test_hosts_without_the_timeout_program(env: SshExecutionEnvironment, tmp_path: Path):
    """MacOS, for example."""
    (tmp_path / "bin").mkdir()
    for name in ("sh", "sleep"):
        (tmp_path / "bin" / name).symlink_to(shutil.which(name) or name)
    env.env_vars = {"PATH": str(tmp_path / "bin")}
    result = await env.execute_command("echo out; exit 124", timeout=30)
    assert (result.stdout, result.error_type) == ("out\n", "RemoteCommandError")
    assert result.exit_code == 124  # noqa: PLR2004
    result = await env.execute_command(RUNS_UNTIL_TERM, timeout=0.5)
    assert (result.error_type, result.exit_code) == ("TimeoutError", 124)
    assert (tmp_path / "work dir" / "ended").exists()


async def test_more_processes_than_sessions_on_a_connection(
    env: SshExecutionEnvironment, monkeypatch: pytest.MonkeyPatch
):
    """OpenSSH allows 10 on each (`MaxSessions`)."""
    import asyncssh

    limit = 3
    counting: list[asyncio.Future[None]] = []
    running: dict[asyncssh.SSHClientConnection, int] = {}
    create_process = asyncssh.SSHClientConnection.create_process

    async def limited(connection: asyncssh.SSHClientConnection, *args: Any, **kwargs: Any) -> Any:
        if running.setdefault(connection, 0) >= limit:
            raise asyncssh.ChannelOpenError(asyncssh.OPEN_CONNECT_FAILED, "open failed")
        running[connection] += 1
        process = await create_process(connection, *args, **kwargs)

        async def count_until_closed() -> None:
            await process.wait_closed()
            running[connection] -= 1

        counting.append(asyncio.ensure_future(count_until_closed()))
        return process

    monkeypatch.setattr(asyncssh.SSHClientConnection, "create_process", limited)
    manager = env.process_manager
    started = [manager.start_process("echo started; exec sleep 60") for _ in range(limit)]
    ids = list(await asyncio.gather(*started))
    ids += [await manager.start_process("echo started; exec sleep 60") for _ in range(4)]
    assert len(set(ids)) == limit + 4
    assert (await env.execute_command("echo hi")).stdout == "hi\n"
    assert (await env.execute("_result = 1")).result == 1
    for process_id in ids:
        await manager.kill_process(process_id)
    assert len(running) == 3  # noqa: PLR2004
    connections = [connection for connection in running if connection is not env.connection]
    await env.__aexit__(None, None, None)
    assert all(connection.is_closed() for connection in connections)
    await asyncio.gather(*counting)


async def test_sftp_filesystem_copy_and_batch_read(env: SshExecutionEnvironment, tmp_path: Path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("A")
    b.write_text("B")
    fs = env.get_fs()
    await fs._cp_file(str(a), str(tmp_path / "copy.txt"))
    assert (tmp_path / "copy.txt").read_text() == "A"
    contents = await fs._cat([str(a), str(b)])
    assert contents == {str(a): b"A", str(b): b"B"}


async def test_relative_file_paths_refer_to_the_working_directory(
    env: SshExecutionEnvironment, tmp_path: Path
):
    await env.set_file_content("data.txt", "x")
    assert (tmp_path / "work dir" / "data.txt").read_text() == "x"
    assert (await env.execute_command("cat data.txt")).stdout == "x"
    assert await env.get_file_content("data.txt") == b"x"
    await env.set_file_content(str(tmp_path / "absolute.txt"), "y")
    assert (tmp_path / "absolute.txt").read_text() == "y"


@pytest.mark.parametrize(
    ("cwd", "expected"),
    [("my proj", "my proj"), ("~/my proj", "my proj"), ("~", ""), ("-p/$x", "-p/$x")],
)
async def test_working_directory_relative_to_the_home_directory(
    ssh_server: int,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cwd: str,
    expected: str,
):
    from exxec.ssh_provider import SshExecutionEnvironment

    monkeypatch.chdir(tmp_path)  # where the server of these tests starts commands
    if cwd.startswith("~"):
        monkeypatch.setenv("HOME", str(tmp_path))
    env = SshExecutionEnvironment(
        host="127.0.0.1",
        port=ssh_server,
        username="tester",
        password="secret",
        cwd=cwd,
        known_hosts=None,
    )
    async with env:
        result = await env.execute("import os\n_result = os.getcwd()")
        assert (result.result, result.error) == (str(tmp_path / expected).rstrip("/"), None)
        await env.set_file_content("data.txt", "x")
        assert (await env.execute_command("cat data.txt")).stdout == "x"
        async with await env.spawn("cat", ["data.txt"]) as handle:
            assert b"".join([chunk async for chunk in handle.output()]) == b"x"
    assert (tmp_path / expected / "data.txt").read_text() == "x"
    assert not (tmp_path / "~").exists()


async def test_working_directory_that_cannot_be_created(
    ssh_server: int,  # noqa: F811
    tmp_path: Path,
):
    from exxec.ssh_provider import SshExecutionEnvironment

    (tmp_path / "file").write_text("")
    env = SshExecutionEnvironment(
        host="127.0.0.1",
        port=ssh_server,
        username="tester",
        password="secret",
        cwd=str(tmp_path / "file" / "proj"),
        known_hosts=None,
    )
    with pytest.raises(RuntimeError, match="Failed to use the remote directory"):
        async with env:
            pass


async def test_execute_calls_main_reads_result_and_reports_errors(env: SshExecutionEnvironment):
    main_res = await env.execute("async def main():\n    print('hi')\n    return 42\n")
    assert main_res.success, main_res.error
    assert main_res.result == 42  # noqa: PLR2004
    assert main_res.stdout == "hi\n"

    var_res = await env.execute("_result = 1 + 1")
    assert var_res.success, var_res.error
    assert var_res.result == 2  # noqa: PLR2004

    err_res = await env.execute("def main():\n    raise ValueError('boom')")
    assert err_res.success is False
    assert err_res.result is None
    assert err_res.error_type == "ValueError"
    assert err_res.error is not None
    assert "boom" in err_res.error


async def test_execute_reports_errors_outside_of_main(
    env: SshExecutionEnvironment, monkeypatch: pytest.MonkeyPatch
):
    async def run(_cmd: str, timeout: float | None = None) -> SimpleNamespace:
        return SimpleNamespace(returncode=1, stdout="", stderr="SyntaxError: '(' was never closed")

    # The server of these tests has no stderr of its own
    monkeypatch.setattr(env, "run_in_working_dir", run)
    result = await env.execute("x = (")
    assert result.success is False
    assert result.exit_code == 1
    assert result.error == "SyntaxError: '(' was never closed"


async def test_stream_code_hides_result_line_and_reports_main_error(env: SshExecutionEnvironment):
    events = [e async for e in env.stream_code("def main():\n    print('ok')\n    return 7\n")]
    output = "".join(e.data for e in events if isinstance(e, OutputEvent))
    assert output == "ok\n"
    assert isinstance(events[-1], ProcessCompletedEvent)

    err_code = "def main():\n    print('before')\n    raise ValueError('x')"
    err_events = [e async for e in env.stream_code(err_code)]
    err_output = "".join(e.data for e in err_events if isinstance(e, OutputEvent))
    assert err_output == "before\n"
    assert isinstance(err_events[-1], ProcessErrorEvent)
    assert err_events[-1].error_type == "ValueError"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
async def test_execute_javascript_calls_main(ssh_server: int, tmp_path: Path):  # noqa: F811
    from exxec.ssh_provider import SshExecutionEnvironment

    async with SshExecutionEnvironment(
        host="127.0.0.1",
        port=ssh_server,
        username="tester",
        password="secret",
        cwd=str(tmp_path),
        language="javascript",
        known_hosts=None,
    ) as js_env:
        res = await js_env.execute("async function main() { return 42; }")
        assert res.success, res.error
        assert res.result == 42  # noqa: PLR2004
