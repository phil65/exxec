"""What runs outside the sandbox (srt and its helpers, pip), and what it may load.

Nothing of that may come from a place that sandboxed code can write to: neither the
programs, nor the folders they load modules from, nor files that variables name.
"""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import TYPE_CHECKING
from urllib.parse import unquote

from exxec.srt_provider.writable_area import places


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from exxec.srt_provider.writable_area import WritableArea


SRT_PROGRAMS = ("srt", "node", "npm", "bwrap", "socat", "rg", "which", "bash", "env")
"""What sets up the sandbox (bwrap and socat on Linux, npm if srt misses a part of its own)."""

SEARCH_PATHS = ("PATH", "LD_LIBRARY_PATH")
"""Variables naming the directories that programs and libraries are loaded from."""

_COMMON_VARIABLES = (
    *("HOME", "USER", "LOGNAME", "SHELL", "TERM", "LANG", "LANGUAGE", "LC_*", "TZ"),
    *("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"),
    *("http_proxy", "https_proxy", "all_proxy", "no_proxy"),
    *("TMPDIR", "TEMP", "TMP", "SSL_CERT_FILE", "SSL_CERT_DIR"),
)
_SRT_VARIABLES = (
    *_COMMON_VARIABLES,
    *("NODE_EXTRA_CA_CERTS", "SRT_*", "SANDBOX_RUNTIME"),
    # Not used outside: srt puts its own settings together with them, or passes them on
    *("CLAUDE_CODE_TMPDIR", "CLAUDE_TMPDIR", "GIT_CONFIG_*", "JAVA_TOOL_OPTIONS"),
    # Bash has these itself, and doesn't show whether they were in its environment
    *("PWD", "OLDPWD", "SHLVL", "HOSTNAME", "HOSTTYPE", "MACHTYPE", "OSTYPE", "COLUMNS", "LINES"),
)
_PIP_VARIABLES = (
    *_COMMON_VARIABLES,
    *("PIP_*", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"),
    *("GIT_*", "SSH_AUTH_SOCK", "NETRC"),
    # For packages that have to be built
    *("CC", "CXX", "AR", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "MAKEFLAGS", "ARCHFLAGS"),
    *("PKG_CONFIG", "PKG_CONFIG_PATH", "MACOSX_DEPLOYMENT_TARGET", "SDKROOT", "DEVELOPER_DIR"),
    *("CARGO_*", "RUSTUP_*", "CUDA_HOME", "CUDA_PATH"),
)
_FILE_VARIABLES = ("TMPDIR", "TEMP", "TMP", "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS")
_PIP_TARGETS = ("PIP_TARGET", "PIP_PREFIX", "PIP_ROOT", "PIP_LOG")
"""Settings with places that pip only writes to."""

_PROBE = """\
import json, os, site, sys
bin_dir = os.path.dirname(os.path.abspath(sys.executable))
prefixes, user = [sys.prefix, sys.exec_prefix], [site.getusersitepackages()]
for venv in (bin_dir, os.path.dirname(bin_dir)):
    config = os.path.join(venv, "pyvenv.cfg")
    if os.path.isfile(config):
        with open(config, encoding="utf-8") as file:
            values = dict(map(str.strip, line.split("=", 1)) for line in file if "=" in line)
        if values.get("include-system-site-packages", "").lower() == "true":
            prefixes.append(venv)
        else:
            prefixes, user = [venv], []
        break
def expand(directories):
    for directory in directories:
        yield directory
        try:
            names = [name for name in os.listdir(directory) if name.endswith(".pth")]
        except OSError:
            continue
        for name in names:
            with open(os.path.join(directory, name), encoding="utf-8", errors="replace") as file:
                for line in map(str.strip, file):
                    if line and not line.startswith(("#", "import ", "import\\t")):
                        yield os.path.join(directory, line)
base = [path for path in sys.path if path]
print(json.dumps([[*base, *expand(site.getsitepackages(prefixes))], [*expand(user)]]))
"""
"""Lists where an interpreter imports from, started without looking there (`-I -S`).

Everything after the standard library comes from `site`: the site-packages of the
interpreter and the user, and the directories that `.pth` files in them add (packages
installed in editable mode).
"""


def split_env(env: Mapping[str, str], area: WritableArea) -> tuple[dict[str, str], dict[str, str]]:
    """Split the variables for the code in the sandbox into what srt gets, and the rest.

    srt is a Node program, and many variables make it or its helpers run other code
    (`NODE_OPTIONS`, `LD_PRELOAD`, `BASH_ENV`, `RIPGREP_CONFIG_PATH`, ...). So it only gets
    the ones known here.

    Args:
        env: Variables for the code in the sandbox
        area: What the sandbox may write to

    Returns:
        The variables for srt, and those that the code has to get in another way
    """
    # A shell can't set names like `BASH_FUNC_which%%` in the sandbox, so they stay
    passed = _known(env, _SRT_VARIABLES) | {
        name: value for name, value in env.items() if not re.fullmatch(r"[A-Za-z_]\w*", name)
    }
    for name in _FILE_VARIABLES:
        if name in passed and names_writable(passed[name], area):
            del passed[name]
    passed |= _search_paths(env, area)
    # srt looks up `~` in the rules here. With a home directory made up for the code, it
    # would protect (`~/.ssh`) and allow other places than the rules mean.
    passed["HOME"] = str(Path.home())
    return passed, {name: value for name, value in env.items() if passed.get(name) != value}


def pip_env(env: Mapping[str, str], area: WritableArea) -> tuple[dict[str, str], list[str]]:
    """Return the variables for pip, and the names of those that were left out.

    Left out are the ones that name something in the sandbox's reach, and all that pip
    and the usual build tools don't know.

    Raises:
        RuntimeError: If a setting of pip names something that the sandbox may write to
    """
    result = _known(env, _PIP_VARIABLES)
    for name, value in list(result.items()):
        is_setting = name.startswith("PIP_")
        if name in {"HOME", *_PIP_TARGETS}:
            continue
        if not names_writable(value, area, any_name=is_setting):
            continue
        if is_setting:
            msg = f"pip runs outside the sandbox, but code in the sandbox can change {name}={value}"
            raise RuntimeError(msg)
        del result[name]
    result |= _search_paths(env, area)
    home = Path(env.get("HOME") or Path.home())
    config_home = Path(result.get("XDG_CONFIG_HOME") or home / ".config")
    for directory in (config_home, home / ".pip", home / "Library/Application Support/pip"):
        file = directory / ("pip/pip.conf" if directory == config_home else "pip.conf")
        if file.exists() and area.contains(file):
            msg = f"pip runs outside the sandbox, but code in the sandbox can change {file}"
            raise RuntimeError(msg)
    cache_home = Path(result.get("XDG_CACHE_HOME") or home / ".cache")
    if any(area.reaches(cache) for cache in (cache_home / "pip", home / "Library/Caches/pip")):
        result["PIP_NO_CACHE_DIR"] = "1"
    if area.contains(home):  # with settings of other tools: git, cargo, distutils, ...
        result["HOME"] = os.devnull
    return result, sorted(name for name in env if name not in result)


def _known(env: Mapping[str, str], known: Sequence[str]) -> dict[str, str]:
    prefixes = tuple(name[:-1] for name in known if name.endswith("*"))
    return {k: value for k, value in env.items() if k in known or k.startswith(prefixes)}


def _search_paths(env: Mapping[str, str], area: WritableArea) -> dict[str, str]:
    """The search paths without relative entries, and without directories that aren't safe."""
    result = {}
    for name in SEARCH_PATHS:
        entries = env.get(name, "").split(os.pathsep)
        safe = [e for e in entries if Path(e).is_absolute() and not area.contains(e)]
        if name == "PATH":
            safe = [entry for entry in safe if not _is_shim(Path(entry, "x"))]
        if safe:
            result[name] = os.pathsep.join(safe)
        elif name == "PATH" and name in env:  # an empty one is the current directory
            result[name] = os.defpath
    return result


def _is_shim(program: Path) -> bool:
    """Whether a version manager starts another program, chosen by files where it runs.

    asdf and mise take a version `path:...` from `.tool-versions`, and Volta prefers the
    programs in the project's `node_modules`. pyenv and nodenv only know names of
    installed versions.
    """
    folder = program.parent
    return (folder.name == "shims" and not folder.parent.name.endswith("env")) or (
        program.resolve().name == "volta-shim" or folder.parts[-2:] == (".volta", "bin")
    )


def _refuse_shim(program: Path) -> None:
    if _is_shim(program):
        msg = (
            f"{program.name!r} runs outside the sandbox, but {program} looks in the working "
            "directory for what to start, which code in the sandbox can change. Add the directory "
            f"of the program itself to PATH (`asdf which {program.name}` or the like shows it)"
        )
        raise RuntimeError(msg)


def check_programs(env: Mapping[str, str], area: WritableArea) -> None:
    """Check the programs that srt consists of, with the folders they belong to.

    Raises:
        RuntimeError: If code in the sandbox can change one
    """
    path = env.get("PATH", os.defpath)
    safe_path = _search_paths(env, area).get("PATH", os.defpath)
    for program in SRT_PROGRAMS:
        if (found := shutil.which(program, path=path)) is None:
            continue
        safe = shutil.which(program, path=safe_path)
        _refuse_shim(Path(safe or found))
        file = Path(safe or found)
        folder = _node_package_folder(file)
        if safe and not area.contains(file) and not (folder and area.reaches(folder)):
            continue
        protect = [str(path) for path in (file.parent, folder) if path and area.reaches(path)]
        if folder and file.parent.is_relative_to(folder):
            protect = [str(folder)]
        msg = (
            f"{program!r} runs outside the sandbox, but code in the sandbox can change it or what "
            f"it loads: {file}. Install it elsewhere, or add to `deny_write`: {', '.join(protect)}"
        )
        raise RuntimeError(msg)


def _node_package_folder(program: Path) -> Path | None:
    """The folder that a Node program loads its modules from: its own and its dependencies."""
    file = program.resolve()
    if "node_modules" in file.parts:
        return Path(*file.parts[: file.parts.index("node_modules") + 1])
    try:
        with file.open("rb") as stream:
            is_script = re.match(rb"#!.*\bnode\b", stream.readline(200))
    except OSError:  # may only be executed, like some setuid programs
        return None
    if not is_script and file.suffix not in {".js", ".cjs", ".mjs"}:
        return None
    return next((parent for parent in file.parents if (parent / "package.json").is_file()), None)


def check_python(python: str, area: WritableArea, env: Mapping[str, str], *, trusted: bool) -> bool:
    """Check an interpreter, and what it imports when it starts pip.

    Args:
        python: Path of the interpreter
        area: What the sandbox may write to
        env: Variables that pip gets
        trusted: Don't check the interpreter itself and its site-packages

    Returns:
        Whether the user's site-packages (`pip install --user`) are safe, too

    Raises:
        RuntimeError: If code in the sandbox can change something of it
    """
    hint = "Add its virtual environment to `deny_write`, or install the packages yourself"
    if not trusted:
        _refuse_shim(Path(python))
        # Next to the program or one level up: `pyvenv.cfg` says where the rest is
        files = {p for place in places(Path(python).absolute()) for p in (place, place.parent)}
        if any(area.contains(file) or area.contains(file.parent) for file in files):
            msg = (
                f"{python} would run outside the sandbox, but code in the sandbox can change it. "
                f"{hint}"
            )
            raise RuntimeError(msg)
    argv = [python, "-I", "-S", "-c", _PROBE]
    probe = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=30, check=False)
    try:
        directories, user = json.loads(probe.stdout)
    except ValueError:
        msg = f"{python} doesn't work: {probe.stderr.strip() or probe.returncode}"
        raise RuntimeError(msg) from None
    if not trusted and (changeable := next(filter(area.reaches, directories), None)):
        msg = (
            f"{python} would run outside the sandbox, but it imports from {changeable}, which code "
            "in the sandbox can change. Add this directory to `deny_write`, or install the "
            "packages yourself"
        )
        raise RuntimeError(msg)
    return not any(area.reaches(directory) for directory in user)


def check_requirements(requirements: Sequence[str], area: WritableArea) -> None:
    """Check that pip installs no local project and reads no file that the sandbox may write.

    Raises:
        RuntimeError: If it would
    """
    is_option = False
    for requirement in requirements:
        # The value of an option can be the name of a directory without a slash
        is_value, is_option = is_option, requirement.startswith("-")
        if names_writable(requirement, area, any_name=is_value or is_option):
            msg = (
                f"pip runs outside the sandbox, but code in the sandbox can change {requirement!r}"
            )
            raise RuntimeError(msg)


def names_writable(text: str, area: WritableArea, *, any_name: bool = True) -> bool:
    """Whether a text names something that the sandbox may write to.

    Args:
        text: Variable value or program argument: a path, or several with other words
        area: What the sandbox may write to
        any_name: Take a word without a slash as a path if it's a directory, too
    """
    for path in _paths(text):
        file = Path(path).expanduser().absolute()
        is_relative = not path.startswith((".", "~")) and not Path(path).is_absolute()
        if is_relative and not (file.exists() if any_name or "/" in path else file.is_file()):
            continue  # `Europe/Berlin`, `numpy`
        if area.contains(file):
            return True
    return False


def _paths(text: str) -> Iterator[str]:
    if "://" not in text:
        yield text  # may contain spaces
    for word in re.split(r"[\s=,;'\"]+", text):
        scheme, separator, rest = re.sub(r"^-[A-Za-z](?=.)", "", word).rpartition("://")
        if separator and not scheme.endswith("file"):
            continue
        rest = re.sub(r"\[[^]]*\]$", "", unquote(rest) if separator else rest)
        yield from filter(None, rest.split(os.pathsep))
