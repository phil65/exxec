"""Tests verifying user code is never passed as a command-line argument.

Linux caps a single argv string at 128 KiB (MAX_ARG_STRLEN), and manual shell
quoting breaks on quotes/backslashes/newlines. These tests use local fakes that
run real Python on temp files written through each provider's file API.
"""

import os
import subprocess
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from exxec.daytona_provider import DaytonaExecutionEnvironment
from exxec.microsandbox_provider import MicrosandboxExecutionEnvironment


if TYPE_CHECKING:
    from pathlib import Path


TRICKY_VALUE = "single'quote \"double\" back\\slash\nsecond\\nline 'end'"
LARGE_SIZE = 200 * 1024
MAX_ARGV_LEN = 256


def _echo_payload(value: str, *, suffix: str = "") -> str:
    """Helper callable for create_remote_callable tests."""
    return value + suffix


def _map_tmp_path(tmp_path: Path, guest_path: str) -> Path:
    assert guest_path.startswith("/tmp/")
    return tmp_path / guest_path.removeprefix("/tmp/")


class _FakeMicrosandboxFs:
    def __init__(self, tmp_path: Path, *, fail_remove: bool = False) -> None:
        self._tmp_path = tmp_path
        self._fail_remove = fail_remove
        self.written_paths: list[str] = []
        self.removed_paths: list[str] = []

    async def write(self, path: str, data: bytes) -> None:
        self.written_paths.append(path)
        local = _map_tmp_path(self._tmp_path, path)
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)

    async def remove(self, path: str) -> None:
        self.removed_paths.append(path)
        if self._fail_remove:
            msg = "simulated cleanup error"
            raise RuntimeError(msg)
        _map_tmp_path(self._tmp_path, path).unlink(missing_ok=True)


class _FakeMicrosandbox:
    def __init__(self, tmp_path: Path, *, fail_remove: bool = False) -> None:
        self._tmp_path = tmp_path
        self.fs = _FakeMicrosandboxFs(tmp_path, fail_remove=fail_remove)
        self.exec_calls: list[tuple[str, list[str]]] = []

    async def exec(self, cmd: str, args: list[str] | None = None, **_: Any) -> Any:
        argv_args = list(args or [])
        self.exec_calls.append((cmd, argv_args))
        real_cmd = sys.executable if cmd == "python" else cmd
        mapped_args = [
            str(_map_tmp_path(self._tmp_path, a)) if a.startswith("/tmp/") else a for a in argv_args
        ]
        proc = subprocess.run(
            [real_cmd, *mapped_args],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return SimpleNamespace(
            stdout_text=proc.stdout,
            stderr_text=proc.stderr,
            exit_code=proc.returncode,
            success=proc.returncode == 0,
        )


class _FakeDaytonaFs:
    """Follows daytona 2.x `AsyncFileSystemService.write_bytes` / `remove`."""

    def __init__(self, tmp_path: Path, *, fail_delete: bool = False) -> None:
        self._tmp_path = tmp_path
        self._fail_delete = fail_delete
        self.uploaded_paths: list[str] = []
        self.deleted_paths: list[str] = []

    async def write_bytes(self, path: str, content: bytes, /, *, atomic: bool = False) -> None:
        assert isinstance(content, bytes)
        self.uploaded_paths.append(path)
        local = _map_tmp_path(self._tmp_path, path)
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(content)

    async def remove(self, path: str, /, *, recursive: bool = False, timeout: Any = None) -> None:
        self.deleted_paths.append(path)
        if self._fail_delete:
            msg = "simulated delete failure"
            raise RuntimeError(msg)
        _map_tmp_path(self._tmp_path, path).unlink(missing_ok=True)


class _FakeDaytonaProcess:
    """Follows daytona 2.x `AsyncProcessService.run` (keyword-only `argv`)."""

    def __init__(self, tmp_path: Path) -> None:
        self._tmp_path = tmp_path
        self.argvs: list[list[str]] = []

    async def run(
        self,
        command: str | None = None,
        *,
        argv: list[str] | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        execution_timeout: float | None = None,
        **_: Any,
    ) -> Any:
        assert command is None
        assert argv is not None
        self.argvs.append(argv)
        real_cmd = sys.executable if argv[0] == "python3" else argv[0]
        mapped_args = [
            str(_map_tmp_path(self._tmp_path, p)) if p.startswith("/tmp/") else p for p in argv[1:]
        ]
        proc = subprocess.run(
            [real_cmd, *mapped_args],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            env={**os.environ, **(env or {})},
        )
        return SimpleNamespace(
            exit_code=proc.returncode,
            reason="exited",
            signal=None,
            raw_reason=None,
            stdout=proc.stdout,
            stderr=proc.stderr,
            output=proc.stdout + proc.stderr,
        )


class _FakeDaytonaSandbox:
    def __init__(self, tmp_path: Path, *, fail_delete: bool = False) -> None:
        self.id = "fake-daytona-sandbox"
        self.fs = _FakeDaytonaFs(tmp_path, fail_delete=fail_delete)
        self.process = _FakeDaytonaProcess(tmp_path)


def _make_daytona_env(sandbox: _FakeDaytonaSandbox) -> DaytonaExecutionEnvironment:
    """Create a DaytonaExecutionEnvironment wired to a fake sandbox (no SDK calls)."""
    env = DaytonaExecutionEnvironment(timeout=30.0)
    env._sandbox = sandbox  # type: ignore[assignment]
    return env


def _build_tricky_and_large_code(expected: str) -> str:
    # Include literal single quotes, double quotes, backslashes, newlines, and >200 KiB body.
    padding = "x" * LARGE_SIZE
    return (
        f"val = {expected!r}\n"
        f"# quotes: 'single' \"double\" back\\slash\n"
        f"blob = {padding!r}\n"
        f"assert len(blob) == {LARGE_SIZE}\n"
        f"_result = (val, len(blob))\n"
        f"print(repr(_result))\n"
    )


async def test_microsandbox_execute_passes_code_via_file(tmp_path: Path) -> None:
    fake = _FakeMicrosandbox(tmp_path)
    env = MicrosandboxExecutionEnvironment(env_vars={"EXXEC_TEST_VAR": "it's ok"})
    env.sandbox = fake  # type: ignore[assignment]

    code = (
        _build_tricky_and_large_code(TRICKY_VALUE)
        + 'import os\nprint(os.environ["EXXEC_TEST_VAR"])\n'
    )
    assert len(code) > LARGE_SIZE

    result = await env.execute(code)
    assert result.success, result.error
    assert result.stdout is not None
    lines = result.stdout.splitlines()
    assert lines[0] == repr((TRICKY_VALUE, LARGE_SIZE))
    assert lines[1] == "it's ok"

    assert len(fake.exec_calls) == 1
    cmd, args = fake.exec_calls[0]
    assert cmd == "python"
    assert "-c" not in args
    assert all(len(part) < MAX_ARGV_LEN for part in [cmd, *args])

    assert len(fake.fs.written_paths) == 1
    assert fake.fs.removed_paths == fake.fs.written_paths
    assert not _map_tmp_path(tmp_path, fake.fs.written_paths[0]).exists()


async def test_microsandbox_execute_uses_unique_paths_and_ignores_cleanup_error(
    tmp_path: Path,
) -> None:
    fake = _FakeMicrosandbox(tmp_path, fail_remove=True)
    env = MicrosandboxExecutionEnvironment()
    env.sandbox = fake  # type: ignore[assignment]

    first = await env.execute("print('one')")
    second = await env.execute("print('two')")
    assert first.success
    assert second.success
    assert len(fake.fs.written_paths) == 2  # noqa: PLR2004
    assert fake.fs.written_paths[0] != fake.fs.written_paths[1]
    assert fake.fs.removed_paths == fake.fs.written_paths


async def test_microsandbox_execute_calls_main_reads_result_and_handles_languages(
    tmp_path: Path,
) -> None:
    from exxec.events import OutputEvent, ProcessCompletedEvent, ProcessErrorEvent

    fake = _FakeMicrosandbox(tmp_path)
    env = MicrosandboxExecutionEnvironment()
    env.sandbox = fake  # type: ignore[assignment]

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

    events = [e async for e in env.stream_code("def main():\n    print('out')\n    return 5\n")]
    assert "".join(e.data for e in events if isinstance(e, OutputEvent)) == "out\n"
    assert isinstance(events[-1], ProcessCompletedEvent)

    err_events = [e async for e in env.stream_code("def main():\n    raise ValueError('bad')")]
    assert isinstance(err_events[-1], ProcessErrorEvent)
    assert err_events[-1].error_type == "ValueError"

    # Non-Python languages select matching interpreter and file extension
    recording_calls: list[tuple[str, list[str]]] = []

    class _RecordingSandbox:
        def __init__(self) -> None:
            self.fs = _FakeMicrosandboxFs(tmp_path)

        async def exec(self, cmd: str, args: list[str] | None = None, **_: Any) -> Any:
            recording_calls.append((cmd, list(args or [])))
            return SimpleNamespace(
                stdout_text='\n__RESULT__ {"result": 9, "success": true}\n',
                stderr_text="",
                exit_code=0,
                success=True,
            )

    for language, expected_cmd, expected_ext in (
        ("javascript", "node", ".js"),
        ("typescript", "npx", ".ts"),
    ):
        recording_calls.clear()
        lang_env = MicrosandboxExecutionEnvironment(language=language)  # type: ignore[arg-type]
        lang_env.sandbox = _RecordingSandbox()  # type: ignore[assignment]
        res = await lang_env.execute("const _result = 9;")
        assert res.success, res.error
        assert res.result == 9  # noqa: PLR2004
        cmd, args = recording_calls[0]
        assert cmd == expected_cmd
        assert args[-1].endswith(expected_ext)


async def test_microsandbox_reports_errors_outside_of_main(tmp_path: Path) -> None:
    env = MicrosandboxExecutionEnvironment()
    env.sandbox = _FakeMicrosandbox(tmp_path)  # type: ignore[assignment]
    result = await env.execute("x = (")
    assert result.success is False
    assert result.error is not None
    assert "SyntaxError" in result.error


async def test_daytona_execute_passes_code_via_file(tmp_path: Path) -> None:
    fake = _FakeDaytonaSandbox(tmp_path)
    env = _make_daytona_env(fake)

    code = _build_tricky_and_large_code(TRICKY_VALUE)
    assert len(code) > LARGE_SIZE

    result = await env.execute(code)
    assert result.success, result.error
    assert result.result == [TRICKY_VALUE, LARGE_SIZE]

    assert len(fake.process.argvs) == 1
    argv = fake.process.argvs[0]
    assert argv[0] == "python3"
    assert "-c" not in argv
    assert all(len(part) < MAX_ARGV_LEN for part in argv)

    assert len(fake.fs.uploaded_paths) == 1
    assert fake.fs.deleted_paths == fake.fs.uploaded_paths
    assert not _map_tmp_path(tmp_path, fake.fs.uploaded_paths[0]).exists()


async def test_daytona_execute_uses_unique_paths_and_ignores_cleanup_error(
    tmp_path: Path,
) -> None:
    fake = _FakeDaytonaSandbox(tmp_path, fail_delete=True)
    env = _make_daytona_env(fake)

    first = await env.execute("_result = \"it's a 'test'\"")
    second = await env.execute('_result = "second \\\\ line\\n"')
    assert first.success, first.error
    assert second.success, second.error
    assert first.result == "it's a 'test'"
    assert second.result == "second \\ line\n"
    assert len(fake.fs.uploaded_paths) == 2  # noqa: PLR2004
    assert fake.fs.uploaded_paths[0] != fake.fs.uploaded_paths[1]
    assert fake.fs.deleted_paths == fake.fs.uploaded_paths
