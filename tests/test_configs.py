"""Provider configs: what they accept, and that the environments they build work."""

import pytest


pytest.importorskip("asyncssh")

from exxec_config import SshExecutionEnvironmentConfig


async def test_ssh_config_builds_options_that_asyncssh_accepts() -> None:
    import asyncssh

    config = SshExecutionEnvironmentConfig(host="127.0.0.1", username="me", sandbox_timeout=7)
    env = config.get_provider()
    options = asyncssh.SSHClientConnectionOptions(**env.ssh_kwargs, config=None)
    assert options.connect_timeout == 7  # noqa: PLR2004
