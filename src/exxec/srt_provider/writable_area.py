"""What sandboxed code may change, and what the host must therefore not run."""

import os
from pathlib import Path
import re
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from exxec_config import SandboxConfig


ALWAYS_WRITABLE = ("/tmp/claude", "/private/tmp/claude", "~/.npm/_logs", "~/.claude/debug")
"""Directories srt lets the sandbox write to without being asked."""

SEARCH_PATHS = ("PATH", "LD_LIBRARY_PATH")
"""Variables naming the directories that programs and libraries are loaded from."""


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

    def contains(self, path: str | Path) -> bool:
        """Whether sandboxed code may change what is found under a path.

        That is also the case for a link it may replace, wherever that leads now.
        """
        return any(
            any(place.is_relative_to(allowed) for allowed in self._allowed)
            and not any(place.is_relative_to(denied) for denied in self._denied)
            for place in self._places(self._cwd / path)
        )

    def _places(self, path: Path) -> Iterator[Path]:
        """The path itself and each link on the way, by the real place of its directory."""
        for part in (*reversed(path.parents), path):
            if part.is_symlink():
                link = part.parent.resolve() / part.name
                yield link
                target = link.parent / link.readlink()
                if target != link and not _is_loop(link):
                    yield from self._places(target)
        yield path.resolve()

    def without_writable(self, env: Mapping[str, str]) -> dict[str, str]:
        """Return variables for a program outside the sandbox.

        Args:
            env: Variables for the code in the sandbox

        Returns:
            The same variables, but with search paths that have neither relative entries nor
            directories of this area, and without Node options that name a file in it
        """
        result = dict(env)
        for name in SEARCH_PATHS:
            entries = result.pop(name, "").split(os.pathsep)
            safe = [e for e in entries if Path(e).is_absolute() and not self.contains(e)]
            if safe:
                result[name] = os.pathsep.join(safe)
            elif name == "PATH" and name in env:  # an empty one is the current directory
                result[name] = os.defpath
        words = re.split(r"[\s=\"]+", env.get("NODE_OPTIONS", ""))
        files = [word for word in words if re.search(r"[/\\]|\.[cm]?js$", word)]
        if any(self.contains(file.removeprefix("file://")) for file in files):
            del result["NODE_OPTIONS"]
        return result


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
