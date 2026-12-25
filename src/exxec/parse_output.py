"""Output parsing utilities."""

import functools
import json
import re
import shlex
from typing import TYPE_CHECKING, Any, Literal
import uuid

from exxec.events import OutputEvent, ProcessCompletedEvent, ProcessErrorEvent


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from exxec.events import ExecutionEvent


RESULT_MARKER = "__RESULT__"
"""Starts the line the code wrappers print after the code's output."""


def _parse_result_line(line: str) -> dict[str, Any]:
    """Load the JSON of a result line (raises `ValueError`).

    With Python's parser, which knows the `NaN` and `Infinity` that `json.dumps()` writes.
    """
    data = json.loads(line[len(RESULT_MARKER) :])
    if not isinstance(data, dict):
        msg = f"Expected an object, got {type(data).__name__}"
        raise ValueError(msg)  # noqa: TRY004
    return data


def parse_output(output: str, exit_code: int | None = None) -> tuple[Any, dict[str, Any] | None]:
    """Parse result from sandbox output.

    Args:
        output: The output of wrapped code
        exit_code: How the program ended. A failure without a result line has its reason
            in stderr (syntax error, exception outside of `main()`), so then there is no
            error of ours to report.

    Returns:
        The result, and `error` and `type` if the code failed or there is no result
    """
    try:
        lines = output.strip().split("\n")
        # The wrapper prints its result line last: a marker in the user's output must not win
        for line in reversed(lines):
            if line.startswith(RESULT_MARKER):
                result_data = _parse_result_line(line)

                if result_data.get("success", False):
                    return result_data.get("result"), None
                return None, {
                    "error": result_data.get("error", "Unknown error"),
                    "type": result_data.get("type", "Unknown"),
                }
    except ValueError as e:
        return None, {
            "error": f"Failed to parse result: {e}",
            "type": "JSONDecodeError",
        }
    except Exception as e:  # noqa: BLE001
        return None, {"error": str(e), "type": type(e).__name__}
    else:
        if exit_code:
            return None, None
        return None, {"error": "No execution result found", "type": "ParseError"}


_RESULT_SEGMENT = re.compile(r"(\r?\n)(__RESULT__[^\n]*?)(\r?\n)?")


class ResultLineFilter:
    r"""Removes the wrapper's result line from streamed output, keeping the raw chunks.

    The code wrappers below end the program's output with `"\n__RESULT__ {json}\n"`
    (`"\r\n"` where print() translates line breaks, e.g. Python on Windows). Fed the
    output chunks in order, the filter passes everything else on unchanged and drops
    exactly that segment: its leading line break and the result line with its line break.
    It holds back only a tail that could still become the segment: a last line break,
    plus the line after it while that line is a prefix of the marker or starts with it.
    A result line counts only as the final output: one followed by more output came
    from the code itself and is passed on (`parse_output()` takes the last marker line).

    After `finish()`, `found` tells whether the result line was there, and `result` /
    `error` hold what it reported (`error` has `error`, `type` and, if the wrapper
    caught an exception, `traceback`).
    """

    def __init__(self) -> None:
        self._held = ""
        self.found = False
        self.result: Any = None
        self.error: dict[str, Any] | None = None

    def feed(self, chunk: str) -> str:
        """Take the next output chunk; return the text that can be passed on now."""
        text = self._held + chunk
        cut = self._hold_from(text)
        self._held = text[cut:]
        return text[:cut]

    def finish(self) -> str:
        """End of output: return the held tail unless it is the wrapper's result line."""
        held, self._held = self._held, ""
        match = _RESULT_SEGMENT.fullmatch(held)
        if match is None:
            return held
        leading, line, trailing = match.groups()
        self.found = True
        try:
            data = _parse_result_line(line)
        except Exception as e:  # noqa: BLE001
            self.error = {"error": f"Failed to parse result: {e}", "type": "JSONDecodeError"}
        else:
            if data.get("success", False):
                self.result = data.get("result")
            else:
                self.error = {
                    "error": data.get("error", "Unknown error"),
                    "type": data.get("type", "Unknown"),
                }
                if data.get("traceback"):
                    self.error["traceback"] = data["traceback"]
        # print() writes both of its line breaks the same way: a "\r" before a plain
        # "\n" belongs to the code's output
        return "\r" if leading == "\r\n" and trailing == "\n" else ""

    @staticmethod
    def _hold_from(text: str) -> int:
        """Index from which `text` could still be (part of) the result segment."""
        end = len(text)
        newline = text.rfind("\n")
        if newline == -1:
            # A "\r" may become the wrapper's "\r\n"
            return end - 1 if text.endswith("\r") else end
        start = newline - 1 if newline > 0 and text[newline - 1] == "\r" else newline
        rest = text[newline + 1 :]
        if not rest:
            # A finished line: the line break may be the wrapper's leading one, or end
            # its result line
            previous = text.rfind("\n", 0, start)
            if previous != -1 and text[previous + 1 : start].startswith(RESULT_MARKER):
                return previous - 1 if previous > 0 and text[previous - 1] == "\r" else previous
            return start
        if RESULT_MARKER.startswith(rest) or rest.startswith(RESULT_MARKER):
            return start
        return end - 1 if rest.endswith("\r") else end


def strip_result_line(output: str) -> str:
    """Return the complete output of wrapped code without the wrapper's result line."""
    line_filter = ResultLineFilter()
    return line_filter.feed(output) + line_filter.finish()


async def without_result_line(
    events: AsyncIterator[ExecutionEvent],
) -> AsyncIterator[ExecutionEvent]:
    """Pass on the events of wrapped code without the wrapper's result line.

    stdout / combined output goes through a `ResultLineFilter` (stderr is passed on as
    it is); a held tail is flushed before the completion or error event. When the result
    line reports an exception raised by the code, a `ProcessErrorEvent` (with the
    traceback as `error` if there is one) replaces the `ProcessCompletedEvent`.
    """
    line_filter = ResultLineFilter()
    process_id: str | None = None
    stream: Literal["stdout", "combined"] = "stdout"

    def flush() -> OutputEvent | None:
        rest = line_filter.finish()
        if rest and process_id is not None:
            return OutputEvent(process_id=process_id, data=rest, stream=stream)
        return None

    try:
        async for event in events:
            match event:
                case OutputEvent(stream="stdout" | "combined" as out_stream):
                    process_id, stream = event.process_id, out_stream
                    if data := line_filter.feed(event.data):
                        yield OutputEvent(process_id=process_id, data=data, stream=stream)
                case ProcessCompletedEvent() | ProcessErrorEvent():
                    if flushed := flush():
                        yield flushed
                    error = line_filter.error
                    if isinstance(event, ProcessCompletedEvent) and error is not None:
                        yield ProcessErrorEvent(
                            process_id=event.process_id,
                            error=error.get("traceback") or error["error"],
                            error_type=error["type"],
                            exit_code=event.exit_code,
                        )
                    else:
                        yield event
                case _:
                    yield event
        if flushed := flush():
            yield flushed
    finally:
        # Closing this stream closes the provider's, which stops the process
        if (aclose := getattr(events, "aclose", None)) is not None:
            await aclose()


def hides_result_line[**P](
    stream: Callable[P, AsyncIterator[ExecutionEvent]],
) -> Callable[P, AsyncIterator[ExecutionEvent]]:
    """Decorate a `stream_code` that runs wrapped code: see `without_result_line()`."""

    @functools.wraps(stream)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> AsyncIterator[ExecutionEvent]:
        return without_result_line(stream(*args, **kwargs))

    return wrapper


# The wrappers print their result line after a line break: output of the user's code
# that doesn't end its line would otherwise prefix the marker, and parse_output only
# takes a line that starts with it.


PYTHON_RUNNER = """\
import ast, asyncio, contextlib, functools, inspect, json, linecache, traceback

TRACK = "_exxec_track_main"

class Run:
    # The code's module body and its main() in a namespace, without names of the runner

    def __init__(self, namespace):
        self.namespace = namespace
        self.main_call = {}
        self.exited = False  # the body ended with sys.exit(0)

    def compiled(self, source, filename, flags=0):
        tree = ast.parse(source, filename)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "main":
                start = node.decorator_list[0] if node.decorator_list else node
                decorator = ast.copy_location(ast.Name(TRACK, ast.Load()), start)
                node.decorator_list.insert(0, decorator)
        return compile(tree, filename, "exec", flags, dont_inherit=True)

    def body(self, source, filename):
        code = self.compiled(source, filename)
        self.namespace[TRACK] = self.track
        try:
            exec(code, self.namespace)
        except SystemExit as e:
            if exit_status(e) != 0:
                raise
            self.exited = True
        finally:
            self.namespace.pop(TRACK, None)

    def track(self, function):
        call, names = self.main_call, self.namespace
        if not inspect.isfunction(function):
            return function

        @contextlib.contextmanager
        def running():
            # A main() that calls itself takes one frame per level, not two
            direct = names.get("main") is main
            if direct:
                names["main"] = function
            try:
                yield
            finally:
                if direct and names.get("main") is function:
                    names["main"] = main

        if inspect.iscoroutinefunction(function):
            async def main(*args, **kwargs):
                call["result"] = None
                with running():
                    call["result"] = result = await function(*args, **kwargs)
                return result
        else:
            def main(*args, **kwargs):
                call["result"] = None
                with running():
                    call["result"] = result = function(*args, **kwargs)
                return result
        return functools.wraps(function)(main)

    async def result(self):
        if self.main_call:
            return self.main_call["result"]
        main = self.namespace.get("main")
        if self.exited or not callable(main):
            return self.namespace.get("_result")
        return await main() if inspect.iscoroutinefunction(main) else main()

    async def report(self):
        try:
            return {"result": await self.result(), "success": True}
        except SystemExit as e:
            if exit_status(e) != 0:
                raise
            return {"result": None, "success": True}
        except Exception as e:
            return failure(e)

def exit_status(e):
    # Like the interpreter: no code is a success, a text a message for a failure
    if e.code is None:
        return 0
    return int(e.code) if isinstance(e.code, int) else 1

def failure(e):
    return {
        "success": False,
        "error": str(e),
        "type": type(e).__name__,
        "traceback": traceback.format_exc(),
    }

def to_json(report):
    try:
        return json.dumps(report, default=str)
    except (TypeError, ValueError):  # keys that aren't text, circular references
        return json.dumps({**report, "result": repr(report["result"])})

def run_script(source, namespace):
    # Lets tracebacks show the source lines
    linecache.cache["<code>"] = (len(source), None, source.splitlines(True), "<code>")
    run = Run(namespace)
    run.body(source, "<code>")
    if namespace.get("__name__") == "__main__":
        try:
            line = to_json(asyncio.run(run.report()))
        except Exception as e:
            line = to_json(failure(e))
        print("\\n__RESULT__", line)
"""
"""Runs Python code and reports its result; part of every wrapped script.

It has a namespace of its own, so that the code can use any name for its variables. It has
to work with every Python version a sandbox may have.
"""


def wrap_python_code(code: str) -> str:
    """Wrap Python code for execution.

    The code is compiled on its own (so it can start with `__future__` imports, and
    tracebacks show its own line numbers) and runs in the script's namespace, as
    `__main__`. The wrapper calls `main()` afterwards, unless the code has already done
    that, usually in an `if __name__ == "__main__":` block. Then the result is what that
    call returned. `sys.exit()` with status 0 counts as a normal end, any other status is
    the script's exit code. A result that JSON can't represent is reported as its `repr()`.
    """
    return f"""
import asyncio
import json
import traceback
import inspect

exec({PYTHON_RUNNER + "run_script(source, namespace)"!r}, {{
    "__name__": "exxec_runner", "source": {code!r}, "namespace": globals()
}})
"""


def wrap_javascript_code(code: str) -> str:
    """Wrap JavaScript code for execution."""
    return f"""
// User code
{code}

// Execution wrapper
async function executeMain() {{
try {{
    let result;
    if (typeof main === 'function') {{
        result = await main();
    }} else if (typeof _result !== 'undefined') {{
        result = _result;
    }}
    return {{ result: result, success: true }};
}} catch (error) {{
    return {{
        success: false,
        error: error.message,
        type: error.name,
        traceback: error.stack
    }};
}}
}}

// Run and output result
(async () => {{
try {{
    const executionResult = await executeMain();
    console.log("\\n__RESULT__", JSON.stringify(executionResult));
}} catch (error) {{
    const errorResult = {{
        success: false,
        error: error.message,
        type: error.name,
        traceback: error.stack
    }};
    console.log("\\n__RESULT__", JSON.stringify(errorResult));
}}
}})();
"""


TYPESCRIPT_COMMAND = ("npx", "--yes", "tsx")
"""Runs a TypeScript file without checking its types.

A type check (ts-node) would fail for the wrapper, which looks for names that the code may
not have. ts-node also crashes with TypeScript 7, which `npm i ts-node` brings along.
"""


_JS_TEXT = re.compile(
    r"""//[^\n]*|/\*.*?\*/|`(?:\\.|[^`\\])*`|'(?:\\.|[^'\\\n])*'|"(?:\\.|[^"\\\n])*"
    |(?<=[(=,:!&|?;\[{}\n])\ ?/(?![*/])(?:\\.|\[(?:\\.|[^\]\\\n])*\]|[^/\\\n\[])+/""",
    re.DOTALL | re.VERBOSE,
)
_JS_BLOCK = re.compile(r"\b(?:if|for|while|switch|catch)\b[^()]*\(")
_JS_FUNCTION = re.compile(r"(?:=>|\)\s*(?::[^=;]*)?|\bclass\b[^;]*)\s*$")


def has_top_level_await(code: str) -> bool:
    """Whether JavaScript or TypeScript code waits outside of functions.

    That makes it a module. This is a guess by the braces, not a parser.
    """

    def without_text(match: re.Match[str]) -> str:
        is_template = match[0].startswith("`") and re.search(r"\$\{[^}]*\bawait\b", match[0])
        return " await " if is_template else " "

    code = _JS_TEXT.sub(without_text, code)
    code = re.sub(r"<\s*\{[^{}]*\}[^<>;{}]*>", " ", code)  # types: `Promise<{ name: string }>`
    in_function = [False]  # for each open brace
    previous, start = "", 0
    for token in re.finditer(r"[{}]|(?<![.\w$])await\b(?!\s*:)", code):
        before = code[start : token.start()]
        match token[0]:
            case "await":
                if not in_function[-1] and not re.search(r"=>\s*[^;\n]*$", before):
                    return True
                continue
            case "}":
                in_function = in_function[:-1] or [False]
            case _:
                in_function.append(in_function[-1] or _opens_function(before, previous))
        previous, start = token[0], token.end()
    return False


def _opens_function(before: str, previous_brace: str) -> bool:
    """Whether a brace starts a function or class, judging by the text since the last one."""
    # `if (...) {`: only the one parenthesis is closed
    blocks = [before[match.end() :] for match in _JS_BLOCK.finditer(before)]
    if blocks and blocks[-1].count(")") == blocks[-1].count("(") + 1:
        return False
    # After an object as return type: `(): { name: string } {`
    if previous_brace == "}" and not before.strip(" "):
        return True
    return _JS_FUNCTION.search(before) is not None


def wrap_typescript_code(code: str) -> str:
    """Wrap TypeScript code for execution (see `TYPESCRIPT_COMMAND`)."""
    return f"""
// User code
{code}

// Execution wrapper
async function executeMain(): Promise<{{
    result: any;
    success: boolean;
    error?: string;
    type?: string;
    traceback?: string;
}}> {{
    try {{
        let result: any;
        if (typeof main === 'function') {{
            result = await main();
        }} else if (typeof _result !== 'undefined') {{
            result = _result;
        }}
        return {{ result: result, success: true }};
    }} catch (error: any) {{
        return {{
            success: false,
            error: error.message,
            type: error.name,
            traceback: error.stack
        }};
    }}
}}

// Run and output result
executeMain().then(result => {{
    console.log('\\n__RESULT__', JSON.stringify(result));
}}).catch(error => {{
    const errorResult = {{
        success: false,
        error: error.message,
        type: error.name,
        traceback: error.stack
    }};
    console.log('\\n__RESULT__', JSON.stringify(errorResult));
}});
"""


Language = Literal["python", "javascript", "typescript"]


def wrap_code(code: str, language: Language) -> str:
    """Wrap user code for Modal execution with result capture."""
    match language:
        case "python":
            return wrap_python_code(code)
        case "javascript":
            return wrap_javascript_code(code)
        case "typescript":
            return wrap_typescript_code(code)
        case _:
            return wrap_python_code(code)


SCRIPT_DIR = "/tmp"
"""Where the sandbox providers put the scripts they run."""


def get_script_path(language: Language) -> str:
    """Get a new script path for the language.

    Unique per call, so concurrent executions in one sandbox don't overwrite each
    other's script.
    """
    match language:
        case "javascript":
            ext = "js"
        case "typescript":
            ext = "ts"
        case _:
            ext = "py"
    return f"{SCRIPT_DIR}/execution_script_{uuid.uuid4().hex}.{ext}"


def npm_install_command(dependencies: list[str], script_dir: str = SCRIPT_DIR) -> str:
    """Build the shell command line that installs npm packages for scripts and commands.

    Node looks for packages from the directory of the script upwards. They are installed
    in the current directory, where commands find them, and a link makes them visible to
    the scripts of `get_script_path()`. If packages of the image are in the link's place,
    these ones are installed there as well.

    Args:
        dependencies: Packages to install
        script_dir: Directory of the scripts
    """
    install = shlex.join(["npm", "install", *dependencies])
    directory, target = shlex.quote(script_dir), shlex.quote(f"{script_dir}/node_modules")
    return (
        f'{install} && if [ "$(npm root)" -ef {target} ]; then :; '
        f"elif [ -d {target} ] && [ ! -L {target} ]; then (cd {directory} && {install}); "
        f'else ln -sfn "$(npm root)" {target}; fi'
    )


def wrap_command(command: str) -> str:
    """Wrap command to run in login shell for proper PATH setup."""
    # Escape single quotes in the command
    escaped_command = command.replace("'", "'\"'\"'")
    return f"bash -l -c '{escaped_command}'"


def parse_command(command: str) -> tuple[str, list[str]]:
    """Parse a command string into parts.

    Args:
        command: Command string to parse.

    Returns:
        List of command parts.

    Raises:
        ValueError: If command is empty or whitespace-only.
    """
    parts = shlex.split(command)
    if not parts:
        msg = "Empty command provided"
        raise ValueError(msg)
    cmd = parts[0]
    args = parts[1:] if len(parts) > 1 else []
    return cmd, args
