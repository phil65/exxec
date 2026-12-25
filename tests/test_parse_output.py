"""Result parsing, script paths and PEP 723 metadata (pure helpers)."""

import pytest

from exxec.parse_output import get_script_path, parse_command, parse_output, wrap_command
from exxec.pep723 import (
    DependencyError,
    ScriptError,
    check_python_version,
    missing_dependencies,
    parse_script_metadata,
)


def test_parse_output_success():
    assert parse_output('hello\n__RESULT__ {"success": true, "result": 42}\n') == (42, None)


def test_parse_output_error():
    output = '__RESULT__ {"success": false, "error": "boom", "type": "ValueError"}'
    assert parse_output(output) == (None, {"error": "boom", "type": "ValueError"})


def test_parse_output_without_marker():
    result, error = parse_output("just output\n")
    assert result is None
    assert error is not None
    assert error["type"] == "ParseError"


def test_parse_output_leaves_a_failed_exit_to_the_caller():
    """The reason is in stderr then, "No execution result found" would hide it."""
    assert parse_output("just output\n", 1) == (None, None)
    reported = '__RESULT__ {"success": false, "error": "boom", "type": "ValueError"}'
    assert parse_output(reported, 1) == (None, {"error": "boom", "type": "ValueError"})


def test_parse_output_invalid_json():
    result, error = parse_output("__RESULT__ {not json")
    assert result is None
    assert error is not None
    assert error["type"] == "JSONDecodeError"


def test_parse_output_uses_the_wrappers_marker_not_user_output():
    # User code printing the marker must not shadow the wrapper's own (last) result line
    output = '__RESULT__ from user code\n__RESULT__ {"success": true, "result": "ok"}\n'
    assert parse_output(output) == ("ok", None)


def test_parse_output_crlf_line_endings():
    assert parse_output('x\r\n__RESULT__ {"success": true, "result": 1}\r\n') == (1, None)


@pytest.mark.parametrize(
    ("language", "suffix"), [("python", ".py"), ("javascript", ".js"), ("typescript", ".ts")]
)
def test_script_paths_are_unique_per_call(language, suffix):
    first, second = get_script_path(language), get_script_path(language)
    assert first.startswith("/tmp/")
    assert first.endswith(suffix)
    assert first != second


def test_wrap_command_quotes_single_quotes():
    assert wrap_command("echo 'a b'") == "bash -l -c 'echo '\"'\"'a b'\"'\"''"


def test_parse_command():
    assert parse_command("ls -la 'my dir'") == ("ls", ["-la", "my dir"])
    with pytest.raises(ValueError, match="Empty command"):
        parse_command("   ")


SCRIPT = """\
# /// script
# dependencies = [
#   "requests<3",
#   "rich",
# ]
# requires-python = ">=3.11"
# ///
print("hi")
"""


def test_parse_script_metadata():
    metadata = parse_script_metadata(SCRIPT)
    assert metadata.dependencies == ["requests<3", "rich"]
    assert metadata.python_version == ">=3.11"


def test_parse_script_metadata_without_block():
    metadata = parse_script_metadata("print('hi')\n")
    assert metadata.dependencies == []
    assert metadata.python_version is None


def test_parse_script_metadata_rejects_two_blocks():
    with pytest.raises(ScriptError, match="Multiple"):
        parse_script_metadata(SCRIPT + SCRIPT)


def test_parse_script_metadata_rejects_invalid_toml():
    with pytest.raises(ScriptError, match="Invalid TOML"):
        parse_script_metadata("# /// script\n# dependencies = [\n# ///\n")


def test_parse_script_metadata_rejects_non_list_dependencies():
    with pytest.raises(ScriptError, match="must be a list"):
        parse_script_metadata('# /// script\n# dependencies = "rich"\n# ///\n')


def test_check_python_version():
    check_python_version(">=3.0", "script.py")
    with pytest.raises(DependencyError, match="requires Python"):
        check_python_version("<3.0", "script.py")
    with pytest.raises(DependencyError, match="Invalid Python version specifier"):
        check_python_version("not a spec", "script.py")


@pytest.mark.parametrize(
    ("spec", "version", "matches"),
    [
        (">=3.14", "3.14.0+", True),
        (">=3.15", "3.15.0b4", True),  # like uv: a pre-release counts as its release
        (">=3.11", "3.15.0b4", True),
        ("<3.15", "3.15.0b4", False),
        (">=3.13", "3.12.9", False),
    ],
)
def test_check_python_version_of_another_interpreter(spec: str, version: str, matches: bool):
    if matches:
        check_python_version(spec, "script.py", version)
        return
    with pytest.raises(DependencyError, match=f"requires Python {spec}.* {version}"):
        check_python_version(spec, "script.py", version)


def test_parse_script_metadata_with_windows_line_ends():
    script = SCRIPT.replace("\n", "\r\n")
    assert parse_script_metadata(script) == parse_script_metadata(SCRIPT)


def test_missing_dependencies():
    dependencies = [
        "pytest",
        "Pytest>=1",
        "no-such-package-exxec; python_version < '3'",
        "no-such-package-exxec",
        "pytest<1",
        "--index-url=https://example.com",
    ]
    assert missing_dependencies(dependencies) == dependencies[3:]
