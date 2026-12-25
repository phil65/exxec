"""Provider configs: what they accept, and that the environments they build work."""

import pytest


pytest.importorskip("asyncssh")

from pydantic import TypeAdapter, ValidationError

from exxec_config import ExecutionEnvironmentConfig, SshExecutionEnvironmentConfig


async def test_ssh_config_builds_options_that_asyncssh_accepts() -> None:
    import asyncssh

    config = SshExecutionEnvironmentConfig(host="127.0.0.1", username="me", sandbox_timeout=7)
    env = config.get_provider()
    options = asyncssh.SSHClientConnectionOptions(**env.ssh_kwargs, config=None)
    assert options.connect_timeout == 7  # noqa: PLR2004


@pytest.mark.parametrize("cpu", [2, 0.5, "2", "1500m"])
def test_beam_cpu_can_be_a_number_or_a_text(cpu: float | str) -> None:
    config = TypeAdapter(ExecutionEnvironmentConfig).validate_python({"type": "beam", "cpu": cpu})
    assert config.cpu == cpu


@pytest.mark.parametrize("cpu", [100, 0])
def test_beam_cpu_numbers_are_limited(cpu: float) -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(ExecutionEnvironmentConfig).validate_python({"type": "beam", "cpu": cpu})
