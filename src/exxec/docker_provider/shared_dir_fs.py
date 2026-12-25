"""The host side of a directory shared with a container."""

import os
from typing import Any

from fsspec.implementations.dirfs import DirFileSystem


class SharedDirFileSystem(DirFileSystem):
    """A `DirFileSystem` over a local directory that a container can write to.

    Code in the container can put symlinks there, pointing anywhere: the link's
    target is resolved on the host, where this filesystem runs, so following it
    would read or overwrite host files the container itself can't reach. A path
    that resolves (symlinks followed) outside the directory raises
    `PermissionError`; links within it work.

    `/` is the directory itself. The path the container has it at (`mount`) works too.

    The check happens before each operation: a link swapped in between the check and
    the operation is not caught.
    """

    def __init__(self, path: str, fs: Any, mount: str | None = None, **kwargs: Any) -> None:
        super().__init__(path=path, fs=fs, **kwargs)
        self._mount = mount
        self._real_root = os.path.realpath(self.path)

    def _join(self, path: Any) -> Any:
        if self._mount and isinstance(path, str) and f"{path}/".startswith(f"{self._mount}/"):
            path = path.removeprefix(self._mount)
        joined = super()._join(path)
        if isinstance(path, str):  # (lists and dicts come back here per item)
            real = os.path.realpath(joined)
            if real != self._real_root and not real.startswith(self._real_root + os.sep):
                msg = f"{path!r} leads outside the shared directory (symlink to {real!r})"
                raise PermissionError(msg)
        return joined
