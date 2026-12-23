"""Sandboxed execution environment using Anthropic's sandbox-runtime."""

import atexit
import json
import os
from pathlib import Path
import shlex
import tempfile
from typing import TYPE_CHECKING

from exxec.local_provider import LocalExecutionEnvironment
from exxec_config import SandboxConfig


if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager

    from upathtools.filesystems.sandbox_filesystems import SRTFS

    from exxec.models import Language, ServerInfo


class SRTExecutionEnvironment(LocalExecutionEnvironment):
    """Sandboxed local execution using Anthropic's sandbox-runtime (srt).

    This provider wraps commands with `srt` to enforce:
    - Network restrictions (domain allowlist/denylist)
    - Filesystem read restrictions (deny specific paths)
    - Filesystem write restrictions (allow specific paths only)

    Requires `srt` CLI to be installed: `npm install -g @anthropic-ai/sandbox-runtime`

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

    def get_fs(self) -> SRTFS:
        """Get sandboxed filesystem."""
        from upathtools.filesystems.sandbox_filesystems import SRTFS

        return SRTFS(
            allowed_domains=self.sandbox_config.allowed_domains,
            denied_domains=self.sandbox_config.denied_domains,
            allow_unix_sockets=self.sandbox_config.allow_unix_sockets,
            allow_all_unix_sockets=self.sandbox_config.allow_all_unix_sockets,
            allow_local_binding=self.sandbox_config.allow_local_binding,
            deny_read=self.sandbox_config.deny_read,
            allow_write=self.sandbox_config.allow_write,
            deny_write=self.sandbox_config.deny_write,
            timeout=self.default_command_timeout,
        )

    def _create_settings_file(self) -> Path:
        """Create temporary srt settings file.

        The file itself is in its own `denyWrite`: srt reads it again for every
        command, and with the temp directory writable (`allow_write=[".", "/tmp"]`)
        sandboxed code could otherwise rewrite it and run every later command with a
        policy of its choosing.
        """
        settings = self.sandbox_config.to_srt_settings()
        fd, path_str = tempfile.mkstemp(suffix=".json", prefix="srt-settings-")
        os.close(fd)
        # Resolved: a symlink on the way (TMPDIR) could be swapped from inside the sandbox
        path = Path(path_str).resolve()
        filesystem = settings["filesystem"]
        filesystem["denyWrite"] = [*filesystem["denyWrite"], str(path)]
        path.write_text(json.dumps(settings, indent=2))
        return path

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
