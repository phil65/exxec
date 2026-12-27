"""Sandboxed execution environment using Anthropic's sandbox-runtime."""

import asyncio
import errno
import os
from pathlib import Path
import shlex
import shutil
import sys
from typing import TYPE_CHECKING, Any, Self
import weakref

from exxec.command_line import build_command_line, check_env_names
from exxec.local_provider import LocalExecutionEnvironment
from exxec.log import get_logger
from exxec.pep723 import ScriptError
from exxec.srt_provider import host_programs
from exxec.srt_provider.writable_area import WritableArea
from exxec_config import SandboxConfig


if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager
    from types import TracebackType

    from upathtools.filesystems.sandbox_filesystems import SRTFS

    from exxec.models import Language, ServerInfo
    from exxec.pep723 import ScriptMetadata
    from exxec.process_handle import ProcessHandle
    from exxec.pty_manager import PtySize


logger = get_logger(__name__)

_ENV_PREFIX = "_EXXEC_ENV_"
"""Names under which `spawn()` hands a caller's variables through srt."""

_INNER_PREFIX = "_EXXEC_INNER_"
"""Names under which the variables that srt itself must not get go through it."""

_RESTORE = "_EXXEC_RESTORE"
"""Variable with the shell code that gives them their names back in the sandbox."""

_PIP_CODE = """\
import sys
sys.path[:] = [path for path in sys.path if path]
import runpy
runpy.run_module("pip", run_name="__main__", alter_sys=True)
"""
"""`python -m pip` without the working directory on the import path."""


def _unlink_settings_file(path: Path) -> None:
    """Remove a temporary srt settings file if it still exists."""
    path.unlink(missing_ok=True)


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
    domains and the target directory. For the same reason `execute_script()` doesn't
    install what a script declares, unless the caller passes the list:
    `execute_script(script, dependencies=[...])`, where an empty list installs nothing.

    What sandboxed code can write must not be run outside the sandbox. srt, the programs it
    uses and pip are therefore looked up without directories of `PATH` that are writable
    in the sandbox, only get the environment variables they are known to need, and are
    refused if a folder they load modules from is writable (`node_modules`, site-packages,
    a project installed in editable mode) or shares files with one, as pnpm, bun and uv make
    them (hard links to one store). The code itself gets all variables. This doesn't
    protect programs that others run later: keep a virtual environment inside the project
    out of reach, e.g. with `deny_write=[".venv"]`.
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
        self._programs_checked = False
        self._user_site = True
        self._settings_file = self._create_settings_file()
        self._settings_finalizer = weakref.finalize(
            self, _unlink_settings_file, self._settings_file
        )

    async def __aenter__(self) -> Self:
        """Enter the environment.

        Raises:
            RuntimeError: If a program for the sandbox is only found where the sandbox may write
        """
        await asyncio.to_thread(self._check_host_programs)
        return await super().__aenter__()

    async def _close_sandbox(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """End running processes, remove temp packages and delete the settings file."""
        try:
            await super()._close_sandbox(exc_type, exc_val, exc_tb)
        finally:
            self._cleanup_settings_file()

    @property
    def _writable_area(self) -> WritableArea:
        return WritableArea(self.sandbox_config, self.cwd)

    def _check_host_programs(self) -> None:
        """Check srt before its first start (the environment may be used without entering it)."""
        if not self._programs_checked:
            host_programs.check_programs(self._inner_env(), self._writable_area)
            self._programs_checked = True

    @classmethod
    def _for_script(cls, metadata: ScriptMetadata, **kwargs: Any) -> Self:
        """Create the environment that runs a PEP 723 script.

        Packages are installed outside the sandbox, and installing one can run its code.
        So the list a script declares is only used if the caller confirms it.

        Args:
            metadata: Metadata of the script
            **kwargs: Keyword arguments for the execution environment. `dependencies` are
                installed in place of the declared ones, and needed if there are any (an
                empty list installs nothing).

        Raises:
            ScriptError: If the script declares dependencies and `dependencies` is not given
        """
        if metadata.dependencies and kwargs.get("dependencies") is None:
            msg = (
                f"The script declares dependencies ({', '.join(map(str, metadata.dependencies))}). "
                "They would be installed outside the sandbox: pass the packages to install as "
                "`dependencies`"
            )
            raise ScriptError(msg)
        return cls(**kwargs)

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
            handle = await super().spawn(command, args, pty=pty)
            handle._environment = self  # srt has yet to read the settings file
            return handle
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
        handle = await super().spawn("\n".join(lines), env=values, pty=pty)
        handle._environment = self
        return handle

    def get_fs(self) -> SRTFS:
        """Get a filesystem whose operations run as commands of this environment.

        So they follow the same sandbox rules, and relative paths refer to `cwd`.
        """
        from exxec.srt_provider.filesystem import EnvironmentSRTFS

        return EnvironmentSRTFS(self)

    def _pip_command(self) -> list[str]:
        """Pip runs outside the sandbox: from nothing that sandboxed code can write.

        Except in the host program's own virtual environment, which runs outside anyway.
        """
        assert self.executable
        area = self._writable_area
        host_programs.check_requirements(self.dependencies, area)
        python = shutil.which(self.executable) or self.executable
        is_own = Path(python).absolute().is_relative_to(sys.prefix)
        self._user_site = host_programs.check_python(python, area, self._pip_env(), trusted=is_own)
        pip = [python, "-c", _PIP_CODE]
        host_programs.check_pip_config(pip, self._pip_env(), area)
        return pip

    def _pip_env(self) -> dict[str, str]:
        env, left_out = host_programs.pip_env(os.environ, self._writable_area)
        logger.debug("Not passed to pip: %s", ", ".join(left_out))
        # pip builds packages in the temp directory, where other sandboxes may be able to
        # write at the same time (`allow_write=[".", "/tmp"]`), but none in this folder.
        env["TMPDIR"] = str(self._settings_file.parent)
        return env if self._user_site else {**env, "PYTHONNOUSERSITE": "1"}

    def _create_settings_file(self) -> Path:
        """Create the srt settings file, where no sandbox can write to it."""
        from upathtools.filesystems.sandbox_filesystems.srt_fs import write_srt_settings

        return write_srt_settings(self.sandbox_config.to_srt_settings())

    def _ensure_settings_file(self) -> None:
        """Create the settings file again if it is gone, for use after leaving the environment."""
        if not self._settings_file.exists():
            self._settings_file = self._create_settings_file()
            self._settings_finalizer = weakref.finalize(
                self, _unlink_settings_file, self._settings_file
            )

    def _cleanup_settings_file(self) -> None:
        """Remove temporary settings file."""
        self._settings_finalizer()
        self._settings_file.unlink(missing_ok=True)

    def _inner_env(self) -> dict[str, str]:
        """Environment variables for the code in the sandbox."""
        env = super().get_env()
        return dict(os.environ if env is None else env)

    def get_env(self) -> dict[str, str]:
        """Environment variables that srt itself starts with, outside the sandbox.

        The others, which can make programs load code, go through it under other names, and
        `wrap_command()` puts them back.
        """
        inner = self._inner_env()
        env, others = host_programs.split_env(inner, self._writable_area)
        lines = [] if "HOME" in inner else ["unset HOME"]
        for name in others:
            line = f'export {name}="${_INNER_PREFIX}{name}"'
            # Not what srt has set for the sandbox
            if name not in {"HOME", *host_programs.SEARCH_PATHS}:
                line = f'[ -n "${{{name}+x}}" ] || {line}'
            lines.append(f"{line}; unset {_INNER_PREFIX}{name}")
        if "BASH_ENV" in others:  # srt runs commands with bash, which has started already
            lines.append('[ ! -r "$BASH_ENV" ] || . "$BASH_ENV"')
        restore = "\n".join([*lines, f"unset {_RESTORE}"])
        return {**env, **{f"{_INNER_PREFIX}{k}": v for k, v in others.items()}, _RESTORE: restore}

    def wrap_command(self, command: str) -> str:
        """Wrap command with srt sandbox.

        The result names the settings file, which is deleted when the environment is left or
        garbage collected: keep the environment while the command runs.
        """
        # `-c`: srt takes a positional argument as a program name, not as a shell line
        return shlex.join(self._srt_argv(command))

    def wrap_argv(self, argv: list[str]) -> list[str]:
        """Wrap a program invocation with srt sandbox.

        As with `wrap_command()`, keep the environment while the program runs.
        """
        return self._srt_argv(f"exec {shlex.join(argv)}")

    def _srt_argv(self, line: str) -> list[str]:
        self._check_host_programs()
        self._ensure_settings_file()
        line = f'eval "${_RESTORE}"\n{line}'
        return ["srt", "--settings", str(self._settings_file), "-c", line]
