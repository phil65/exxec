"""Operations on many files stay within the directory shared with the container."""

import inspect
import os
from typing import TYPE_CHECKING, Any

import pytest
from upathtools.filesystems import AsyncLocalFileSystem

from exxec.docker_provider.shared_dir_fs import SharedDirFileSystem


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = [
    pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks"),
    pytest.mark.parametrize("prefix", ["_", ""], ids=["async", "sync"]),
]

# Paths that stand for several files, and whether to pass `recursive`
MANY_FILES = [("out", True), ("out/*.txt", False)]


@pytest.fixture
def fs(tmp_path: Path) -> SharedDirFileSystem:
    """A shared directory with links to the host in `out` and `conf`, next to normal files."""
    host = tmp_path / "host"
    out = tmp_path / "shared" / "out"
    conf = tmp_path / "shared" / "conf"
    for directory in (host, out / "sub", conf):
        directory.mkdir(parents=True)
    (host / "secret.txt").write_text("HOST-ONLY")
    (out / "ok.txt").write_text("inside")
    (out / "sub" / "deep.txt").write_text("deep")
    (out / "leak.txt").symlink_to(host / "secret.txt")
    (conf / "settings.txt").symlink_to(host / "secret.txt")
    (conf / "nested").symlink_to(host)
    return SharedDirFileSystem(path=str(tmp_path / "shared"), fs=AsyncLocalFileSystem())


async def call(fs: SharedDirFileSystem, name: str, *args: Any, **kwargs: Any) -> Any:
    result = getattr(fs, name)(*args, **kwargs)
    return await result if inspect.isawaitable(result) else result


def contents(directory: Path) -> list[str]:
    return [path.read_text() for path in directory.rglob("*") if path.is_file()]


@pytest.mark.parametrize(("source", "recursive"), MANY_FILES)
async def test_get(
    fs: SharedDirFileSystem, tmp_path: Path, prefix: str, source: str, recursive: bool
) -> None:
    target = tmp_path / "target"
    target.mkdir()
    with pytest.raises(PermissionError):
        await call(fs, f"{prefix}get", source, str(target), recursive=recursive)
    assert "HOST-ONLY" not in contents(target)


@pytest.mark.parametrize(("path", "recursive"), MANY_FILES)
async def test_cat(fs: SharedDirFileSystem, prefix: str, path: str, recursive: bool) -> None:
    found = await call(fs, f"{prefix}cat", path, recursive=recursive, on_error="return")
    assert found["out/ok.txt"] == b"inside"
    assert isinstance(found["out/leak.txt"], PermissionError)


@pytest.mark.parametrize(("source", "recursive"), MANY_FILES)
async def test_copy(
    fs: SharedDirFileSystem, tmp_path: Path, prefix: str, source: str, recursive: bool
) -> None:
    (tmp_path / "shared" / "copied").mkdir()
    with pytest.raises(PermissionError):
        await call(fs, f"{prefix}copy", source, "copied/", recursive=recursive)
    assert "HOST-ONLY" not in contents(tmp_path / "shared" / "copied")


@pytest.mark.parametrize("name", ["settings.txt", "nested/new.txt"])
async def test_put(fs: SharedDirFileSystem, tmp_path: Path, prefix: str, name: str) -> None:
    source = tmp_path / "source" / name
    source.parent.mkdir(parents=True)
    source.write_text("uploaded")
    with pytest.raises(PermissionError):
        await call(fs, f"{prefix}put", f"{tmp_path / 'source'}/", "conf", recursive=True)
    assert (tmp_path / "host" / "secret.txt").read_text() == "HOST-ONLY"
    assert not (tmp_path / "host" / "new.txt").exists()


async def test_links_within_the_directory_work(
    fs: SharedDirFileSystem, tmp_path: Path, prefix: str
) -> None:
    shared, local = tmp_path / "shared", tmp_path / "local"
    (shared / "copied").mkdir()
    (shared / "out" / "leak.txt").unlink()
    (shared / "out" / "inner.txt").symlink_to(shared / "out" / "ok.txt")
    expected = {"out/inner.txt": b"inside", "out/ok.txt": b"inside"}
    assert await call(fs, f"{prefix}cat", "out/*.txt") == expected
    await call(fs, f"{prefix}get", "out", str(local), recursive=True)
    await call(fs, f"{prefix}put", str(local), "back", recursive=True)
    await call(fs, f"{prefix}copy", "out/*.txt", "copied/")
    for directory, files in (("back", 3), ("copied", 2)):
        assert (shared / directory / "inner.txt").read_text() == "inside"
        assert len(contents(shared / directory)) == files


def test_extended_windows_paths(
    fs: SharedDirFileSystem, monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    """What `realpath()` returns for a path that is created meanwhile."""
    root = fs._real_root
    monkeypatch.setattr("os.path.realpath", lambda path: f"\\\\?\\{path}")
    fs._check(root)
    fs._check(f"{root}{os.sep}new")
    with pytest.raises(PermissionError):
        fs._check(f"{root}-other")
    fs._real_root = r"\\server\share"
    fs._check(r"UNC\server\share")
