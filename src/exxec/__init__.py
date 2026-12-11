"""Exxec: Sandboxes & Code execution environments for remote code execution."""

from importlib.metadata import version


__version__ = version("exxec")
__title__ = "Exxec"
__author__ = "Philipp Temminghoff"
__author_email__ = "philipptemminghoff@googlemail.com"
__copyright__ = "Copyright (c) 2025 Philipp Temminghoff"
__license__ = "MIT"
__url__ = "https://github.com/phil65/exxec"

from typing import Any, Literal, overload, TYPE_CHECKING, assert_never

# PEP 810 (effective on Python 3.15+, ignored before): the providers, their pydantic events,
# `exxec_config` and the SDK-free but import-heavy helpers load on first use, so
# `import exxec` stays cheap for code that needs one environment.
__lazy_modules__ = [
    "exxec.base",
    "exxec.beam_provider",
    "exxec.cloudflare_provider",
    "exxec.daytona_provider",
    "exxec.docker_provider",
    "exxec.e2b_provider",
    "exxec.hopx_provider",
    "exxec.local_provider",
    "exxec.microsandbox_provider",
    "exxec.mock_provider",
    "exxec.modal_provider",
    "exxec.models",
    "exxec.pty_manager",
    "exxec.pyodide_provider",
    "exxec.remote_callable",
    "exxec.sprites_provider",
    "exxec.srt_provider",
    "exxec.ssh_provider",
    "exxec.vercel_provider",
    "exxec_config",
]

from exxec.base import ExecutionEnvironment, OSType

from exxec.beam_provider import BeamExecutionEnvironment
from exxec.cloudflare_provider import CloudflareExecutionEnvironment
from exxec.mock_provider import MockExecutionEnvironment, MockProcessManager, MockPtyManager
from exxec.daytona_provider import DaytonaExecutionEnvironment
from exxec.docker_provider import DockerExecutionEnvironment
from exxec.local_provider import LocalExecutionEnvironment
from exxec.pyodide_provider import PyodideExecutionEnvironment
from exxec.e2b_provider import E2bExecutionEnvironment
from exxec.hopx_provider import HopxExecutionEnvironment, HopxPtyManager
from exxec.sprites_provider import SpritesExecutionEnvironment, SpritesPtyManager
from exxec.srt_provider import SRTExecutionEnvironment
from exxec.microsandbox_provider import MicrosandboxExecutionEnvironment
from exxec.modal_provider import ModalExecutionEnvironment
from exxec.vercel_provider import (
    DEFAULT_TIMEOUT_SECONDS as DEFAULT_TIMEOUT_SECONDS,  # still importable from exxec
    VercelExecutionEnvironment,
)
from exxec.models import ExecutionResult, ServerInfo
from exxec.remote_callable import create_remote_callable, infer_package_dependencies

# from exxec.server import fastapi_tool_server
from exxec_config import ExecutionEnvironmentConfig
from exxec.ssh_provider import SshExecutionEnvironment
from exxec.pty_manager import BasePtyManager, PtyInfo, PtyManagerProtocol, PtySize

if TYPE_CHECKING:
    from exxec_config.srt_sandbox_config import SandboxConfig
    from exxec_config import ExecutionEnvironmentStr
    from contextlib import AbstractAsyncContextManager

    from vercel.sandbox import SandboxResources

    from exxec.models import Language


# ExecutionEnvironmentStr is now imported from exxec_config


@overload
def get_environment(
    provider: Literal["local"],
    *,
    lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
    default_command_timeout: float | None = 30.0,
    isolated: bool = False,
    executable: str | None = None,
    language: Language = "python",
) -> LocalExecutionEnvironment: ...


@overload
def get_environment(
    provider: Literal["docker"],
    *,
    lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
    image: str = "python:3.13-slim",
    default_command_timeout: float | None = 60.0,
    language: Language = "python",
) -> DockerExecutionEnvironment: ...


@overload
def get_environment(
    provider: Literal["ssh"],
    *,
    host: str,
    username: str,
    lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
    dependencies: list[str] | None = None,
    password: str | None = None,
    private_key_path: str | None = None,
    port: int = 22,
    default_command_timeout: float | None = 60.0,
    language: Language = "python",
    cwd: str | None = None,
    **ssh_kwargs: Any,
) -> SshExecutionEnvironment: ...


@overload
def get_environment(
    provider: Literal["daytona"],
    *,
    lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
    api_key: str | None = None,
    region: str | None = None,
    image: str | None = None,
    registry_image: str | None = None,
    timeout: float = 300.0,
    keep_alive: bool = False,
) -> DaytonaExecutionEnvironment: ...


@overload
def get_environment(
    provider: Literal["cloudflare"],
    *,
    lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
    base_url: str = "",
    api_token: str | None = None,
    account_id: str | None = None,
    session_id: str | None = None,
    timeout: float = 30.0,
    language: Language = "python",
) -> CloudflareExecutionEnvironment: ...


@overload
def get_environment(
    provider: Literal["e2b"],
    *,
    lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
    template: str | None = None,
    timeout: float = 300.0,
    keep_alive: bool = False,
    language: Language = "python",
) -> E2bExecutionEnvironment: ...


@overload
def get_environment(
    provider: Literal["beam"],
    *,
    lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
    cpu: float | str = 1.0,
    memory: int | str = 128,
    keep_warm_seconds: int = 600,
    timeout: float = 300.0,
    language: Language = "python",
) -> BeamExecutionEnvironment: ...


@overload
def get_environment(
    provider: Literal["vercel"],
    *,
    lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
    image: str | None = None,
    timeout: int = 60,
    resources: SandboxResources | None = None,
    ports: list[int] | None = None,
    language: Language = "python",
    token: str | None = None,
    project_id: str | None = None,
    team_id: str | None = None,
) -> VercelExecutionEnvironment: ...


@overload
def get_environment(
    provider: Literal["microsandbox"],
    *,
    lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
    namespace: str = "exxec",
    api_key: str | None = None,
    memory: int = 512,
    cpus: int = 1,
    timeout: float = 180.0,
    language: Language = "python",
    image: str | None = None,
) -> MicrosandboxExecutionEnvironment: ...


@overload
def get_environment(
    provider: Literal["modal"],
    *,
    lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
    app_name: str | None = None,
    image: Any | None = None,
    volumes: dict[str, Any] | None = None,
    secrets: list[Any] | None = None,
    cpu: float | None = None,
    memory: int | None = None,
    gpu: str | None = None,
    timeout: int = 300,
    idle_timeout: int | None = None,
    workdir: str = "/tmp",
    language: Language = "python",
) -> ModalExecutionEnvironment: ...


@overload
def get_environment(
    provider: Literal["srt"],
    *,
    lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
    sandbox_config: SandboxConfig | None = None,
    dependencies: list[str] | None = None,
    default_command_timeout: float | None = None,
    executable: str | None = None,
    language: Language = "python",
) -> SRTExecutionEnvironment: ...


@overload
def get_environment(
    provider: Literal["hopx"],
    *,
    lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
    template: str | None = None,
    template_id: str | None = None,
    timeout: float = 300.0,
    keep_alive: bool = False,
    language: Language = "python",
    api_key: str | None = None,
    base_url: str = "https://api.hopx.dev",
    region: str | None = None,
    internet_access: bool | None = None,
) -> HopxExecutionEnvironment: ...


@overload
def get_environment(
    provider: Literal["sprites"],
    *,
    lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
    name: str | None = None,
    timeout: float = 300.0,
    keep_alive: bool = False,
    language: Language = "python",
    token: str | None = None,
    base_url: str = "https://api.sprites.dev",
    region: str | None = None,
    ram_mb: int | None = None,
    cpus: int | None = None,
    storage_gb: int | None = None,
) -> SpritesExecutionEnvironment: ...


@overload
def get_environment(
    provider: Literal["pyodide"],
    *,
    lifespan_handler: AbstractAsyncContextManager[ServerInfo] | None = None,
    dependencies: list[str] | None = None,
    timeout: float = 30.0,
    startup_timeout: float = 60.0,
    allow_net: bool | list[str] = True,
    allow_read: bool | list[str] = False,
    allow_write: bool | list[str] = False,
    allow_env: bool | list[str] = False,
    allow_run: bool | list[str] = False,
    allow_ffi: bool | list[str] = False,
    deno_executable: str | None = None,
) -> PyodideExecutionEnvironment: ...


@overload
def get_environment(
    provider: ExecutionEnvironmentStr,
    **kwargs: Any,
) -> ExecutionEnvironment: ...


def get_environment(  # noqa: PLR0911
    provider: ExecutionEnvironmentStr,
    **kwargs: Any,
) -> ExecutionEnvironment:
    """Get an execution environment based on provider name.

    Args:
        provider: The execution environment provider to use
        **kwargs: Keyword arguments to pass to the provider constructor

    Returns:
        An instance of the specified execution environment

    Example:
        ```python
        # Local execution with a default command timeout
        env = get_environment("local", default_command_timeout=60.0)

        # Docker with custom image
        env = get_environment("docker", image="python:3.13-slim")

        # SSH with password auth
        env = get_environment("ssh", host="remote.server.com", username="user", password="pass")

        # SSH with key auth
        env = get_environment("ssh", host="remote.server.com", username="user",
                            private_key_path="~/.ssh/id_rsa", default_command_timeout=120.0)

        # Daytona with specific config
        env = get_environment("daytona", registry_image="python:3.13-slim", timeout=600.0)

        # E2B with template and language
        env = get_environment("e2b", template="python", timeout=600.0, language="javascript")

        # Beam with custom resources
        env = get_environment("beam", cpu=2.0, memory=512, timeout=600.0)

        # Vercel with custom timeout
        env = get_environment("vercel", timeout=600)

        # Microsandbox with custom resources
        env = get_environment("microsandbox", memory=1024, cpus=2, language="javascript")

        # Modal with GPU and volumes
        env = get_environment("modal", gpu="T4", memory=2048, app_name="my-app")
        ```
    """
    match provider:
        case "local":
            return LocalExecutionEnvironment(**kwargs)
        case "cloudflare":
            return CloudflareExecutionEnvironment(**kwargs)
        case "docker":
            return DockerExecutionEnvironment(**kwargs)
        case "ssh":
            return SshExecutionEnvironment(**kwargs)
        case "daytona":
            return DaytonaExecutionEnvironment(**kwargs)
        case "e2b":
            return E2bExecutionEnvironment(**kwargs)
        case "beam":
            return BeamExecutionEnvironment(**kwargs)
        case "vercel":
            return VercelExecutionEnvironment(**kwargs)
        case "microsandbox":
            return MicrosandboxExecutionEnvironment(**kwargs)
        case "modal":
            return ModalExecutionEnvironment(**kwargs)
        case "srt":
            return SRTExecutionEnvironment(**kwargs)
        case "hopx":
            from exxec.hopx_provider import HopxExecutionEnvironment

            return HopxExecutionEnvironment(**kwargs)
        case "sprites":
            return SpritesExecutionEnvironment(**kwargs)
        case "pyodide":
            return PyodideExecutionEnvironment(**kwargs)
        case _ as unreachable:
            assert_never(unreachable)


__all__ = [
    # Base classes and protocols
    "BasePtyManager",
    # Execution environments
    "BeamExecutionEnvironment",
    "CloudflareExecutionEnvironment",
    "DaytonaExecutionEnvironment",
    # PTY managers
    "DockerExecutionEnvironment",
    "E2bExecutionEnvironment",
    "ExecutionEnvironment",
    "ExecutionEnvironmentConfig",
    "ExecutionResult",
    "HopxExecutionEnvironment",
    "HopxPtyManager",
    "LocalExecutionEnvironment",
    "MicrosandboxExecutionEnvironment",
    "MockExecutionEnvironment",
    "MockProcessManager",
    "MockPtyManager",
    "ModalExecutionEnvironment",
    "OSType",
    "PtyInfo",
    "PtyManagerProtocol",
    "PtySize",
    "PyodideExecutionEnvironment",
    "SRTExecutionEnvironment",
    "ServerInfo",
    "SpritesExecutionEnvironment",
    "SpritesPtyManager",
    "SshExecutionEnvironment",
    "VercelExecutionEnvironment",
    # Utilities
    "create_remote_callable",
    "get_environment",
    "infer_package_dependencies",
    # "fastapi_tool_server",
]
