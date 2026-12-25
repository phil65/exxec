"""Sandboxed execution environment using Anthropic's sandbox-runtime."""

import atexit
import errno
import os
from pathlib import Path
import shlex
import shutil
import sys
from typing import TYPE_CHECKING, Any, Self

from exxec.command_line import build_command_line, check_env_names
from exxec.local_provider import LocalExecutionEnvironment
from exxec.pep723 import ScriptError
from exxec.srt_provider.writable_area import WritableArea
from exxec_config import SandboxConfig


if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager

    from upathtools.filesystems.sandbox_filesystems import SRTFS

    from exxec.models import Language, ServerInfo
    from exxec.pep723 import ScriptMetadata
    from exxec.process_handle import ProcessHandle
    from exxec.pty_manager import PtySize


_ENV_PREFIX = "_EXXEC_ENV_"
"""Names under which `spawn()` hands a caller's variables through srt."""

_INNER_PREFIX = "_EXXEC_INNER_"
"""Names under which the variables that srt itself must not use go through it."""

_HOST_PROGRAMS = ("srt", "node", "bwrap", "socat", "rg")
"""What runs outside the sandbox to set it up (bwrap and socat on Linux)."""

_PIP_CODE = """\
import sys
sys.path[:] = [path for path in sys.path if path]
import runpy
runpy.run_module("pip", run_name="__main__", alter_sys=True)
"""
"""`python -m pip` without the working directory on the import path."""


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
    in the sandbox; the code itself gets the whole `PATH`. This doesn't protect programs
    that others run later: keep a virtual environment inside the project out of reach, e.g.
    with `deny_write=[".venv"]`.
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

    async def __aenter__(self) -> Self:
        """Enter the environment.

        Raises:
            RuntimeError: If a program for the sandbox is only found where the sandbox may write
        """
        self._check_host_programs()
        return await super().__aenter__()

    @property
    def _writable_area(self) -> WritableArea:
        return WritableArea(self.sandbox_config, self.cwd)

    def _check_host_programs(self) -> None:
        inner = self._inner_env()
        area = self._writable_area
        path, safe_path = (
            env.get("PATH", os.defpath) for env in (inner, area.without_writable(inner))
        )
        for program in _HOST_PROGRAMS:
            if (found := shutil.which(program, path=path)) is None:
                continue
            safe = shutil.which(program, path=safe_path)
            if safe is None or area.contains(safe):
                msg = (
                    f"{program!r} runs outside the sandbox, but code in the sandbox can change it: "
                    f"{safe or found}. Install it elsewhere, or add its directory to `deny_write`"
                )
                raise RuntimeError(msg)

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

    def _pip_command(self) -> list[str]:
        """Pip runs outside the sandbox: not from a file that sandboxed code can write.

        Except in the host program's own virtual environment, which runs outside anyway.
        """
        assert self.executable
        python = shutil.which(self.executable) or self.executable
        is_own = Path(python).absolute().is_relative_to(sys.prefix)
        if self._writable_area.contains(python) and not is_own:
            msg = (
                f"{python} would run outside the sandbox, but code in the sandbox can change it. "
                "Add its virtual environment to `deny_write`, or install the packages yourself"
            )
            raise RuntimeError(msg)
        return [python, "-c", _PIP_CODE]

    def _pip_env(self) -> dict[str, str]:
        env = self._writable_area.without_writable(os.environ)
        # PYTHONPATH and others that make pip load files from elsewhere
        return {name: value for name, value in env.items() if not name.startswith("PYTHON")}

    def _create_settings_file(self) -> Path:
        """Create the srt settings file, where no sandbox can write to it."""
        from upathtools.filesystems.sandbox_filesystems.srt_fs import write_srt_settings

        return write_srt_settings(self.sandbox_config.to_srt_settings())

    def _cleanup_settings_file(self) -> None:
        """Remove temporary settings file."""
        if self._settings_file.exists():
            self._settings_file.unlink()

    def _inner_env(self) -> dict[str, str]:
        """Environment variables for the code in the sandbox."""
        env = super().get_env()
        return dict(os.environ if env is None else env)

    def get_env(self) -> dict[str, str]:
        """Environment variables that srt itself starts with, outside the sandbox.

        What differs from the ones for the code goes through srt under another name, and
        `wrap_command()` puts it back.
        """
        inner = self._inner_env()
        env = self._writable_area.without_writable(inner)
        changed = [name for name, value in inner.items() if env.get(name) != value]
        return env | {f"{_INNER_PREFIX}{name}": inner[name] for name in changed}

    def _restore_env(self) -> list[str]:
        """Shell lines that give the code in the sandbox its own variables."""
        names = [name for name in self.get_env() if name.startswith(_INNER_PREFIX)]
        return [
            f'export {name.removeprefix(_INNER_PREFIX)}="${name}"; unset {name}' for name in names
        ]

    def wrap_command(self, command: str) -> str:
        """Wrap command with srt sandbox."""
        # `-c`: srt takes a positional argument as a program name, not as a shell line
        line = "\n".join([*self._restore_env(), command])
        return shlex.join(["srt", "--settings", str(self._settings_file), "-c", line])

    def wrap_argv(self, argv: list[str]) -> list[str]:
        """Wrap a program invocation with srt sandbox."""
        restore = self._restore_env()
        line = "\n".join([*restore, f"exec {shlex.join(argv)}" if restore else shlex.join(argv)])
        return ["srt", "--settings", str(self._settings_file), "-c", line]
