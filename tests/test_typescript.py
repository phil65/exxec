"""TypeScript code: the commands that run it, and the wrapper with the real runner."""

import shutil
from typing import TYPE_CHECKING, Any

import pytest

from exxec import DockerExecutionEnvironment, LocalExecutionEnvironment
from exxec.docker_provider.provider import get_execution_argv
from exxec.e2b_provider.provider import _get_execution_command as e2b_command
from exxec.hopx_provider.provider import _get_execution_command as hopx_command
from exxec.modal_provider.provider import _get_execution_command as modal_command
from exxec.sprites_provider.provider import _get_execution_command as sprites_command
from exxec.vercel_provider import VercelExecutionEnvironment


if TYPE_CHECKING:
    from pathlib import Path


def test_sandboxes_run_typescript_without_a_type_check(tmp_path: Path) -> None:
    argv = ["npx", "--yes", "tsx", "/tmp/x.ts"]
    assert get_execution_argv("typescript", "/tmp/x.ts") == argv
    assert modal_command("typescript", "/tmp/x.ts") == argv
    assert sprites_command("typescript", "/tmp/x.ts") == argv
    assert e2b_command("typescript", "/tmp/x.ts") == " ".join(argv)
    assert hopx_command("typescript", "/tmp/x.ts") == " ".join(argv)
    program, args = VercelExecutionEnvironment(language="typescript")._get_execution_command(
        "/tmp/x.ts"
    )
    assert [program, *args] == argv
    local = LocalExecutionEnvironment(isolated=True, language="typescript", executable="node")
    assert local._get_subprocess_args()[-1] == "tsx"
    env = DockerExecutionEnvironment(language="typescript")
    env.host_workdir = str(tmp_path)
    name = env._write_script("function main(): number { return 1 }").rpartition("/")[2]
    assert "Promise<{" in (tmp_path / name).read_text(encoding="utf-8")  # the wrapper for TS


@pytest.mark.skipif(shutil.which("tsx") is None, reason="tsx not installed")
@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("function main(): number { return 1 }", 1),
        ("async function main(): Promise<string> { return 'async' }", "async"),
        ("const _result: number = 5;", 5),
        ("const _result = 5; function main(): number { return 7 }", 7),
        ("console.log('no result')", None),
    ],
)
async def test_typescript_results(code: str, expected: Any) -> None:
    async with LocalExecutionEnvironment(isolated=True, language="typescript") as env:
        result = await env.execute(code)
        assert (result.success, result.result) == (True, expected), result.error
        result = await env.execute("function main(): void { throw new TypeError('boom') }")
        assert (result.error_type, result.error) == ("TypeError", "boom")
