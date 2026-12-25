"""Sandboxed execution environment using Anthropic's sandbox-runtime."""

import atexit
import errno
import os
from pathlib import Path
import shlex
from typing import TYPE_CHECKING

from exxec.command_line import build_command_line, check_env_names
from exxec.local_provider import LocalExecutionEnvironment
from exxec_config import SandboxConfig


if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager

    from upathtools.filesystems.sandbox_filesystems import SRTFS

    from exxec.models import Language, ServerInfo
    from exxec.process_handle import ProcessHandle
    from exxec.pty_manager import PtySize


_ENV_PREFIX = "_EXXEC_ENV_"
"""Names under which `spawn()` hands a caller's variables through srt."""


class SRTExecutionEnvironment(LocalExecutionEnvironment):
    """Sandboxed local execution using Anthropic's sandbox-runtime (srt).

    This provider wraps commands with `srt` to enforce:
    - Network restrictions (domain allowlist/denylist)
    - Filesystem read restrictions (deny specific paths)
    - Filesystem write restrictions (allow specific paths only)

    Requires `srt` CLI to be installed: `npm install -g @anthropic-ai/sandbox-runtime`

    Commands, code, spawned processes and the file methods (`get_fs()`,
    `set_file_content()`, ...) follow the same rules: srt always starts in the
    environment's `cwd`, which relative paths in the rules refer to. The `cwd` and `env`
    of a single process (`spawn()`, process manager, PTY sessions) take effect inside
    the sandbox and don't change its rules.

    `dependencies` are installed with `pip install` when the environment is entered,
    outside the sandbox (with the host's network and file access): the list comes from
    the environment's own configuration, not from the sandboxed code. Code run in the
    sandbox can't install packages itself unless the sandbox config allows the index's
    domains and the target directory.
    """

    def __init__(
        self,
        sandbox_config: SandboxConfig | None = None,
        *,
        lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
        dependencies: list[str] | None = None,
        default_command_timeout: float | None = None,
        executable: str | None = None,
        language: Language = "python",
        cwd: str | None = None,
        env_vars: dict[str, str] | None = None,
        inherit_env: bool = False,
    ) -> None:
        """Initialize sandboxed execution environment.

        Args:
            sandbox_config: Sandbox restrictions configuration
            lifespan_handler: Async context manager for tool server
            dependencies: Packages to `pip install` on entering (runs outside the sandbox)
            default_command_timeout: Execution timeout in seconds
            executable: Executable to use (auto-detect if None)
            language: Programming language
            cwd: Working directory for the sandbox
            env_vars: Environment variables to set for all executions
            inherit_env: If True, inherit environment variables from os.environ
        """
        # Force isolated mode - sandbox only works with subprocess
        super().__init__(
            lifespan_handler=lifespan_handler,
            dependencies=dependencies,
            default_command_timeout=default_command_timeout,
            isolated=True,
            executable=executable,
            language=language,
            cwd=cwd,
            env_vars=env_vars,
            inherit_env=inherit_env,
        )
        self.sandbox_config = sandbox_config or SandboxConfig()
        self._settings_file = self._create_settings_file()
        atexit.register(self._cleanup_settings_file)

    async def spawn(
        self,
        command: str,
        args: list[str] | None = None,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        pty: PtySize | None = None,
    ) -> ProcessHandle:
        """Start a process in the sandbox and return a handle to it.

        `cwd` and `env` are set inside the sandbox. srt itself always starts in the
        environment's `cwd` (its relative rules refer to that) and with the
        environment's variables: as a Node program looked up in `PATH`, it would
        otherwise run what the caller's variables name, before there is a sandbox.

        Args:
            command: Program (with `args`) or shell command line (without)
            args: Program arguments
            cwd: Working directory, relative to the environment's
            env: Additional environment variables
            pty: Attach to a pseudo-terminal of this size (POSIX only)

        Returns:
            Handle to the running process

        Raises:
            FileNotFoundError: If `cwd` doesn't exist
            NotADirectoryError: If `cwd` is a file
            ValueError: If an environment variable name is not a valid identifier
        """
        if not cwd and not env:
            return await super().spawn(command, args, pty=pty)
        lines: list[str] = []
        if cwd:
            directory = Path(self.cwd or ".").absolute() / cwd
            if not directory.is_dir():
                code = errno.ENOTDIR if directory.exists() else errno.ENOENT
                raise OSError(code, os.strerror(code), cwd)
            lines.append(f"cd {shlex.quote(str(directory))} || exit")
        # The values go through srt's environment under neutral names, not in the
        # command line, which other users of the machine can see.
        check_env_names(env or {})
        values = {}
        for index, (name, value) in enumerate((env or {}).items()):
            values[f"{_ENV_PREFIX}{index}"] = value
            lines.append(f'export {name}="${_ENV_PREFIX}{index}"')
        if values:
            lines.append(f"unset {' '.join(values)}")
        lines.append(build_command_line(command, args))
        return await super().spawn("\n".join(lines), env=values, pty=pty)

    def get_fs(self) -> SRTFS:
        """Get a filesystem whose operations run as commands of this environment.

        So they follow the same sandbox rules, and relative paths refer to `cwd`.
        """
        from exxec.srt_provider.filesystem import EnvironmentSRTFS

        return EnvironmentSRTFS(self)

    def _create_settings_file(self) -> Path:
        """Create the srt settings file, where no sandbox can write to it."""
        from upathtools.filesystems.sandbox_filesystems.srt_fs import write_srt_settings

        return write_srt_settings(self.sandbox_config.to_srt_settings())

    def _cleanup_settings_file(self) -> None:
        """Remove temporary settings file."""
        if self._settings_file.exists():
            self._settings_file.unlink()

    def wrap_command(self, command: str) -> str:
        """Wrap command with srt sandbox."""
        # `-c`: srt takes a positional argument as a program name, not as a shell line
        return shlex.join(["srt", "--settings", str(self._settings_file), "-c", command])

    def wrap_argv(self, argv: list[str]) -> list[str]:
        """Wrap a program invocation with srt sandbox."""
        return ["srt", "--settings", str(self._settings_file), "-c", shlex.join(argv)]
