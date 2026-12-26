"""The host side of a directory shared with a container."""

import os
from typing import TYPE_CHECKING, Any

from fsspec import AbstractFileSystem
from fsspec.asyn import AsyncFileSystem
from fsspec.implementations.dirfs import DirFileSystem
from fsspec.implementations.local import LocalFileSystem


if TYPE_CHECKING:
    from collections.abc import Callable


def _real(path: str) -> str:
    r"""Return the path with symlinks followed, without the `\\?\` of extended Windows paths.

    `realpath()` leaves it out on Windows, but not if the path is created at the same moment.
    """
    real = os.path.realpath(path)
    if real.startswith("\\\\?\\UNC\\"):
        return "\\\\" + real[8:]
    return real.removeprefix("\\\\?\\")


class _CheckedFileSystem(DirFileSystem):
    """Runs operations on many files with a check of every single path.

    A filesystem expands directories and globs itself, so the paths it finds are never
    seen by whoever called it. Here fsspec's generic versions do that and call the
    per-file methods for each path, which `DirFileSystem` sends through `_join()`.
    Takes the paths of the wrapped (local) filesystem as they are.
    """

    mirror_sync_methods = False
    _strip_protocol = LocalFileSystem._strip_protocol

    _cat = AsyncFileSystem._cat
    _copy = AsyncFileSystem._copy
    _get = AsyncFileSystem._get
    _put = AsyncFileSystem._put
    cat = AbstractFileSystem.cat
    copy = AbstractFileSystem.copy
    get = AbstractFileSystem.get
    put = AbstractFileSystem.put

    def __init__(self, fs: Any, check: Callable[[str], None]) -> None:
        super().__init__(path="/", fs=fs, skip_instance_cache=True)
        self.path = ""
        self._check = check

    def _join(self, path: Any) -> Any:
        if not isinstance(path, str):
            return [self._join(item) for item in path]
        self._check(path)
        return path


class SharedDirFileSystem(DirFileSystem):
    """A `DirFileSystem` over a local directory that a container can write to.

    Code in the container can put symlinks there, pointing anywhere: the link's
    target is resolved on the host, where this filesystem runs, so following it
    would read or overwrite host files the container itself can't reach. A path
    that resolves (symlinks followed) outside the directory raises
    `PermissionError`; links within it work. An operation on many files (recursive or
    with a glob) raises it as well when it comes across such a link.

    `/` is the directory itself. The path the container has it at (`mount`) works too.

    The check happens before each operation: a link swapped in between the check and
    the operation is not caught.
    """

    def __init__(self, path: str, fs: Any, mount: str | None = None, **kwargs: Any) -> None:
        super().__init__(path=path, fs=fs, **kwargs)
        self._mount = mount
        self._real_root = _real(self.path)
        self._checked = _CheckedFileSystem(fs, self._check)

    def _check(self, path: str) -> None:
        real = _real(path)
        if real != self._real_root and not real.startswith(self._real_root + os.sep):
            msg = f"{path!r} leads outside the shared directory (symlink to {real!r})"
            raise PermissionError(msg)

    def _join(self, path: Any) -> Any:
        if self._mount and isinstance(path, str) and f"{path}/".startswith(f"{self._mount}/"):
            path = path.removeprefix(self._mount)
        joined = super()._join(path)
        if isinstance(path, str):  # (lists and dicts come back here per item)
            self._check(joined)
        return joined

    async def _cat(self, path: Any, *args: Any, **kwargs: Any) -> Any:
        return self._relative_keys(await self._checked._cat(self._join(path), *args, **kwargs))

    def cat(self, path: Any, *args: Any, **kwargs: Any) -> Any:
        return self._relative_keys(self._checked.cat(self._join(path), *args, **kwargs))

    def _relative_keys(self, contents: Any) -> Any:
        if isinstance(contents, dict):
            return {self._relpath(path): content for path, content in contents.items()}
        return contents

    async def _copy(self, path1: Any, path2: Any, *args: Any, **kwargs: Any) -> Any:
        return await self._checked._copy(self._join(path1), self._join(path2), *args, **kwargs)

    def copy(self, path1: Any, path2: Any, *args: Any, **kwargs: Any) -> Any:
        return self._checked.copy(self._join(path1), self._join(path2), *args, **kwargs)

    async def _get(self, rpath: Any, *args: Any, **kwargs: Any) -> Any:
        return await self._checked._get(self._join(rpath), *args, **kwargs)

    def get(self, rpath: Any, *args: Any, **kwargs: Any) -> Any:
        return self._checked.get(self._join(rpath), *args, **kwargs)

    async def _put(self, lpath: Any, rpath: Any, *args: Any, **kwargs: Any) -> Any:
        return await self._checked._put(lpath, self._join(rpath), *args, **kwargs)

    def put(self, lpath: Any, rpath: Any, *args: Any, **kwargs: Any) -> Any:
        return self._checked.put(lpath, self._join(rpath), *args, **kwargs)
