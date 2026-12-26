"""Filesystem of the sandbox-runtime environment."""

from typing import TYPE_CHECKING, Any, Literal, overload

from upathtools.async_helpers import sync_wrapper
from upathtools.filesystems.sandbox_filesystems import SRTFS


if TYPE_CHECKING:
    from upathtools.filesystems.sandbox_filesystems.srt_fs import SRTInfo

    from exxec.srt_provider.provider import SRTExecutionEnvironment


class EnvironmentSRTFS(SRTFS):
    """Runs every operation as a command of an `SRTExecutionEnvironment`.

    `SRTFS` alone starts srt with settings of its own in the directory of the host
    program. Relative paths in the rules would then mean something else for file
    operations than for commands (and it turns an empty `allow_write` into `["."]`).
    """

    def __init__(self, env: SRTExecutionEnvironment) -> None:
        """Initialize for an environment.

        Args:
            env: Environment whose commands the operations run as
        """
        config = env.sandbox_config
        super().__init__(
            allowed_domains=config.allowed_domains,
            denied_domains=config.denied_domains,
            allow_unix_sockets=config.allow_unix_sockets,
            allow_all_unix_sockets=config.allow_all_unix_sockets,
            allow_local_binding=config.allow_local_binding,
            deny_read=config.deny_read,
            allow_write=config.allow_write,
            deny_write=config.deny_write,
            timeout=env.default_command_timeout,
        )
        self._env = env

    async def _run_command(self, command: str) -> tuple[str, str, int]:
        """Run a command in the sandbox and return (stdout, stderr, exit_code)."""
        result = await self._env.execute_command(command)
        if result.exit_code is None:  # not started, or stopped by the time limit
            error = result.error or "Command failed"
            raise TimeoutError(error) if result.error_type == "TimeoutError" else OSError(error)
        return result.stdout or "", result.stderr or "", result.exit_code

    @overload
    async def _ls(self, path: str, detail: Literal[True] = ..., **kwargs: Any) -> list[SRTInfo]: ...

    @overload
    async def _ls(self, path: str, detail: bool, **kwargs: Any) -> list[str]: ...

    async def _ls(self, path: str, detail: bool = True, **kwargs: Any) -> list[SRTInfo] | list[str]:
        """List directory contents, without the files srt only pretends are there.

        On Linux it covers names in the working directory that must not be created
        (`.bashrc`, `.vscode`, ...) with `/dev/null` while a command runs.
        """
        entries = await super()._ls(path, detail=True, **kwargs)
        if path.strip("/") != "dev":
            entries = [e for e in entries if not (e.get("permissions") or "").startswith("c")]
        return entries if detail else [entry["name"] for entry in entries]

    ls = sync_wrapper(_ls)
