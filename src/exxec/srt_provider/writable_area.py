"""What sandboxed code may change, and what the host must therefore not run."""

from pathlib import Path
import re
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterator

    from exxec_config import SandboxConfig


ALWAYS_WRITABLE = ("/tmp/claude", "/private/tmp/claude", "~/.npm/_logs", "~/.claude/debug")
"""Directories srt lets the sandbox write to without being asked."""


class WritableArea:
    """The part of the filesystem that code in an srt sandbox may write to."""

    def __init__(self, config: SandboxConfig, cwd: str | None) -> None:
        """Initialize from the sandbox rules.

        Args:
            config: Sandbox restrictions
            cwd: Directory that relative paths in the rules refer to
        """
        self._cwd = Path(cwd or ".").absolute()
        # With a pattern: everything below its fixed part may be writable, but not
        # everything is protected
        allowed = [_fixed_part(entry) for entry in config.allow_write]
        denied = [entry for entry in config.deny_write if not re.search(r"[*?\[]", entry)]
        self._allowed = [self._resolve(entry) for entry in (*allowed, *ALWAYS_WRITABLE)]
        self._denied = [self._resolve(entry) for entry in denied]

    def _resolve(self, entry: str) -> Path:
        return (self._cwd / Path(entry).expanduser()).resolve()

    def _is_denied(self, place: Path) -> bool:
        return any(place.is_relative_to(denied) for denied in self._denied)

    def contains(self, path: str | Path) -> bool:
        """Whether sandboxed code may change what is found under a path.

        That is also the case for a link it may replace, wherever that leads now.
        """
        return any(
            any(place.is_relative_to(allowed) for allowed in self._allowed)
            and not self._is_denied(place)
            for place in places(self._cwd / path)
        )

    def reaches(self, folder: str | Path) -> bool:
        """Whether sandboxed code may change a folder or anything in it."""
        if self.contains(folder):
            return True
        real = (self._cwd / folder).resolve()
        return any(
            allowed.is_relative_to(real) and not self._is_denied(allowed)
            for allowed in self._allowed
        )


def places(path: Path) -> Iterator[Path]:
    """The path itself and each link on the way, by the real place of its directory."""
    for part in (*reversed(path.parents), path):
        if part.is_symlink():
            link = part.parent.resolve() / part.name
            yield link
            target = link.parent / link.readlink()
            if target != link and not _is_loop(link):
                yield from places(target)
    yield path.resolve()


def _fixed_part(entry: str) -> str:
    """The directory below which everything that fits a pattern is."""
    if not (match := re.search(r"[*?\[]", entry)):
        return entry
    return entry[: match.start()].rpartition("/")[0] or ("/" if entry.startswith("/") else ".")


def _is_loop(link: Path) -> bool:
    try:
        link.stat()
    except OSError as error:
        return not isinstance(error, FileNotFoundError)
    return False
