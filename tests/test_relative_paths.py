"""Relative paths of `set_file_content()` / `get_file_content()` in the local environment."""

from typing import TYPE_CHECKING

from exxec import LocalExecutionEnvironment


if TYPE_CHECKING:
    from pathlib import Path

    import pytest


async def test_relative_file_paths_refer_to_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "project").mkdir()
    monkeypatch.chdir(tmp_path)
    for cwd in (str(tmp_path / "project"), "project"):
        async with LocalExecutionEnvironment(cwd=cwd) as env:
            await env.set_file_content("data.txt", cwd)
            assert (tmp_path / "project" / "data.txt").read_text() == cwd
            assert await env.get_file_content("data.txt") == cwd.encode()
            await env.set_file_content(str(tmp_path / "other.txt"), "absolute")
            assert (tmp_path / "other.txt").read_text() == "absolute"
    async with LocalExecutionEnvironment() as env:
        assert await env.get_file_content("other.txt") == b"absolute"
    # A filesystem root of its own: paths are inside of it
    async with LocalExecutionEnvironment(cwd=str(tmp_path), root_path="project") as env:
        assert await env.get_file_content("data.txt") == b"project"
