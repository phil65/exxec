"""Helpers for building POSIX shell command lines for remote environments."""

import re
import shlex
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterable


TIMEOUT_EXIT_CODE = 124
"""What coreutils `timeout` exits with when the limit was hit."""

KILL_AFTER = 2
"""Seconds a command gets to end after TERM."""

_ENV_VAR_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def check_env_names(env: Iterable[str]) -> None:
    """Check that variables can be exported by a POSIX shell.

    Args:
        env: Environment variable names (or a mapping with them as keys)

    Raises:
        ValueError: If a name is not a valid identifier
    """
    if invalid := [name for name in env if not _ENV_VAR_NAME.fullmatch(name)]:
        msg = f"Invalid environment variable names: {', '.join(invalid)}"
        raise ValueError(msg)


def build_command_line(command: str, args: list[str] | None) -> str:
    """Build a POSIX shell command line from a command and optional arguments.

    Args:
        command: Program name, or a full shell command string when no args are given
        args: Arguments, shell-quoted when joined

    Returns:
        A command line suitable for execution by a POSIX shell
    """
    return shlex.join([command, *args]) if args else command


def build_remote_command_line(
    command_line: str,
    cwd: str | None,
    env: dict[str, str] | None,
) -> str:
    """Prefix a command line with directory change and environment exports.

    Used for environments where cwd and env can only be passed as part of the
    shell command itself. If the directory change fails, the shell exits with its
    status and nothing of the command line runs.

    Args:
        command_line: Shell command line to run
        cwd: Working directory to change into first
        env: Environment variables to export first

    Returns:
        Combined POSIX shell command line

    Raises:
        ValueError: If an environment variable name is not a valid identifier
    """
    # `|| exit`, not `&&`: that would guard only the first part of a line like `a; b`.
    parts: list[str] = []
    if cwd:
        parts.append(f"cd {shlex.quote(cwd)} || exit")
    if env:
        check_env_names(env)
        assignments = " ".join(f"{name}={shlex.quote(value)}" for name, value in env.items())
        parts.append(f"export {assignments} || exit")
    parts.append(command_line)
    return "; ".join(parts)


def build_spawn_command_line(
    command: str,
    args: list[str] | None,
    cwd: str | None,
    env: dict[str, str] | None,
) -> str:
    """Build the full command line for spawning a process in a POSIX environment.

    With `args`, the program replaces the shell via `exec`, so signals sent to
    the spawned process reach the program itself rather than a wrapping shell.

    Args:
        command: Program (with `args`) or shell command line (without)
        args: Program arguments
        cwd: Working directory to change into first
        env: Environment variables to export first

    Returns:
        POSIX shell command line

    Raises:
        ValueError: If an environment variable name is not a valid identifier
    """
    line = f"exec {shlex.join([command, *args])}" if args else command
    return build_remote_command_line(line, cwd, env)


def with_timeout(command_line: str, timeout: float | None) -> str:
    """Limit a shell command line's run time with coreutils `timeout`.

    The line runs in its own `sh -c`, so builtins (`cd`, `export`) and compound
    commands (`a && b`) work and are limited as a whole. At the limit it gets TERM, and
    KILL if it goes on. `hit_timeout()` tells from the exit code whether that happened.

    Args:
        command_line: Shell command line
        timeout: Limit in seconds, None for no limit (the line is returned unchanged)

    Returns:
        POSIX shell command line
    """
    if timeout is None:
        return command_line
    return f"timeout -k {KILL_AFTER} {timeout:g} sh -c {shlex.quote(command_line)}"


def hit_timeout(exit_code: int | None, timeout: float | None, duration: float) -> bool:
    """Whether a `with_timeout()` command line ended because of its limit.

    Args:
        exit_code: Exit code of the command line
        timeout: The limit it was given
        duration: Seconds from before its start until after its end
    """
    if timeout is None:
        return False
    if exit_code == TIMEOUT_EXIT_CODE:
        return True
    # `timeout` kills itself along with the command: 137 from a shell, -9 otherwise. The
    # same code can come from the command or the system (out of memory), but earlier.
    return exit_code in (128 + 9, -9) and duration >= timeout
