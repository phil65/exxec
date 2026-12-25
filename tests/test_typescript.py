"""TypeScript code: the commands that run it, and the wrapper with the real runner."""

import json
import shutil
import sys
from typing import TYPE_CHECKING, Any

import pytest

from exxec import DockerExecutionEnvironment, LocalExecutionEnvironment
from exxec.docker_provider.provider import get_execution_argv
from exxec.e2b_provider.provider import _get_execution_command as e2b_command
from exxec.events import OutputEvent
from exxec.hopx_provider.provider import _get_execution_command as hopx_command
from exxec.modal_provider.provider import _get_execution_command as modal_command
from exxec.parse_output import has_top_level_await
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
        ("enum Size { small = 2 }\nfunction main() { return Size.small }", 2),
        ("namespace N { export const v = 3 }\nfunction main() { return N.v }", 3),
        (
            "class P { constructor(private n: number) {} }\nconst _result = Object.keys(new P(4))",
            ["n"],
        ),
        ("import { v } from './lib.ts'\nfunction main() { return v }", 6),
        ("const { v } = require('./lib')\nfunction main() { return v }", 6),
        ("import os from 'os'\nconst w = await 7\nfunction main() { return os ? w : 0 }", 7),
        ("function main() { return typeof import.meta.url }", "string"),
    ],
)
async def test_typescript_results(code: str, expected: Any, tmp_path: Path) -> None:
    (tmp_path / "lib.ts").write_text("enum Size { large = 6 }\nexport const v = Size.large\n")
    async with LocalExecutionEnvironment(
        isolated=True, language="typescript", cwd=str(tmp_path)
    ) as env:
        result = await env.execute(code)
        assert (result.success, result.result) == (True, expected), result.error
        events = [event async for event in env.stream_code(code)]
        assert events[-1].event_type == "completed", events
        result = await env.execute("function main(): void { throw new TypeError('boom') }")
        assert (result.error_type, result.error) == ("TypeError", "boom")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell script")
async def test_local_code_reaches_tsx_as_an_argument(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tsx doesn't translate code from stdin."""
    tsx = tmp_path / "tsx"
    tsx.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "print(json.dumps([sys.argv[1:], sys.stdin.read()]))\n"
    )
    tsx.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    env = LocalExecutionEnvironment(isolated=True, language="typescript", executable="node")

    async def sent(code: str) -> tuple[list[str], str]:
        output = (await env.execute(code)).stdout
        events = [event async for event in env.stream_code(code)]
        assert "".join(e.data for e in events if isinstance(e, OutputEvent)) == output
        arguments, stdin = json.loads(output or "")
        return arguments, stdin

    async with env:
        (option, script), stdin = await sent("const a: string = 'é'")
        assert (option, stdin) == ("--eval", "")
        assert "const a: string = 'é'" in script
        (*options, script), stdin = await sent("const a: string = await b()")
        assert (options, stdin) == (["--input-type=module", "--eval"], "")
        # More than fits into an argument
        arguments, stdin = await sent(f"const a: string = '{'x' * 150_000}'")
        assert arguments == []
        assert "xxx'" in stdin


@pytest.mark.parametrize(
    "code",
    [
        "const x = await f()",
        "function main() { return 1 }\nconst v = await main()",
        "import x from 'y'\nconst z = await Promise.all(x.map(async a => await a()))",
        "class A { m() { return 1 } }\nawait new A().m()",
        "for await (const x of y) {}",
        "for (let i = 0; i < 3; i++) {\n  if (f(i)) { await g(i) }\n}",
        "if (a) {\n} else {\n  await b()\n}",
        "try { await a() } catch (e) { await b(e) }",
        "const o = { a: await f() }",
        "console.log(`x ${await f()}`)",
        "const s = '{', r = /['\"`{]/g\nawait f()",
    ],
)
def test_top_level_await(code: str) -> None:
    assert has_top_level_await(code)


@pytest.mark.parametrize(
    "code",
    [
        "async function main() { await f() }",
        "const main = async () => { await f() }",
        "const main = async () => await f()",
        "const main = async () =>\n  await f()",
        "(async () => {\n  await f()\n})()",
        "xs.forEach(async x => {\n  await x()\n})",
        "class A { async m(): Promise<void> { await f() } }",
        "const o = { async m() { await f() } }",
        "async function main(): Promise<{ a: number }> { await f() }",
        "async function f(): { a: number } { await g() }",
        "async function f({ a, b }: { a: number, b: string }) { await g() }",
        "async function main() {\n  for (const a of b) { if (a) { await c() } }\n}",
        "async function main() { const r = /[{}]/; if (r) {} await f() }",
        "// await f()\nconst s = 'await x'; /* { */ const t = `await`",
        "const o = { await: 1 }; o.await",
    ],
)
def test_await_in_functions_only(code: str) -> None:
    assert not has_top_level_await(code)
