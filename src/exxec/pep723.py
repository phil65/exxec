"""PEP 723 dependency parsing utilities."""

from dataclasses import dataclass
import logging
import re
import sys
import tomllib


class ScriptError(Exception):
    """Exception raised when script metadata is invalid or malformed."""


class DependencyError(Exception):
    """Exception raised when script dependencies are invalid or malformed."""


# PEP 723 regex pattern
SCRIPT_REGEX = (
    r"(?m)^# /// (?P<type>[a-zA-Z0-9-]+)$\s"
    r"(?P<content>(^#(| .*)$\s)+)^# ///$"
)


logger = logging.getLogger(__name__)


@dataclass
class ScriptMetadata:
    """Metadata extracted from a script."""

    dependencies: list[str]
    python_version: str | None = None


def parse_script_metadata(content: str) -> ScriptMetadata:
    """Parse PEP 723 metadata from Python content.

    Format:
        # /// script
        # dependencies = [
        #   "requests<3",
        #   "rich",
        # ]
        # requires-python = ">=3.11"
        # ///

    Args:
        content: Python source code content

    Returns:
        ScriptMetadata containing dependencies and Python version requirement

    Raises:
        ScriptError: If the script metadata is invalid or malformed
    """

    def extract_toml(match: re.Match[str]) -> str:
        """Extract TOML content from comment block."""
        lines = match.group("content").splitlines(keepends=True)
        return "".join(line[2:] if line.startswith("# ") else line[1:] for line in lines)

    content = content.replace("\r\n", "\n")
    # Find script metadata blocks
    matches = list(
        filter(lambda m: m.group("type") == "script", re.finditer(SCRIPT_REGEX, content))
    )

    if len(matches) > 1:
        msg = "Multiple script metadata blocks found"
        raise ScriptError(msg)

    if not matches:
        # No metadata block found
        return ScriptMetadata(dependencies=[])

    try:
        # Parse TOML content
        toml_content = extract_toml(matches[0])
        metadata = tomllib.loads(toml_content)

        # Handle dependencies
        deps = metadata.get("dependencies", [])
        if not isinstance(deps, list):
            msg = "dependencies must be a list"
            raise ScriptError(msg)  # noqa: TRY301

        # Handle Python version
        python_req = metadata.get("requires-python")
        if python_req is not None and not isinstance(python_req, str):
            msg = "requires-python must be a string"
            raise ScriptError(msg)  # noqa: TRY301

        return ScriptMetadata(dependencies=deps, python_version=python_req)

    except tomllib.TOMLDecodeError as exc:
        msg = f"Invalid TOML in script metadata: {exc}"
        raise ScriptError(msg) from exc
    except Exception as exc:
        msg = f"Error parsing script metadata: {exc}"
        raise ScriptError(msg) from exc


def missing_dependencies(dependencies: list[str], *, any_version: bool = False) -> list[str]:
    """Return the dependencies that aren't installed in this process's interpreter.

    Args:
        dependencies: PEP 508 requirements; what can't be parsed counts as missing
        any_version: Only look for the packages, not for their version and extras
    """
    from importlib import metadata

    from packaging.requirements import InvalidRequirement, Requirement

    checked: set[str] = set()  # extras can refer to each other

    def is_installed(dependency: str, extra: str = "") -> bool:
        try:
            requirement = Requirement(dependency)
            marker = requirement.marker
            if marker is not None and not marker.evaluate({"extra": extra}):
                return True  # not needed here
            distribution = metadata.distribution(requirement.name)
        except InvalidRequirement, metadata.PackageNotFoundError:
            return False
        if any_version:
            return True
        if not requirement.specifier.contains(distribution.version, prereleases=True):
            return False
        for name in requirement.extras:
            if (key := f"{requirement.name}[{name}]".lower()) in checked:
                continue
            checked.add(key)
            # What the package needs without the extra is there with the package
            needed = [line for line in distribution.requires or [] if "extra" in line]
            if not all(is_installed(line, name) for line in needed):
                return False
        return True

    missing = []
    for dependency in dependencies:
        checked.clear()
        if not is_installed(dependency):
            missing.append(dependency)
    return missing


def check_python_version(
    version_spec: str, script_path: str, python_version: str | None = None
) -> None:
    """Check if a Python version matches the requirement.

    Args:
        version_spec: PEP 440 version specifier (e.g., ">=3.12")
        script_path: Path to script (for error messages)
        python_version: Version of the interpreter that runs the script (default: this one).
            A pre-release counts as its release.

    Raises:
        DependencyError: If Python version doesn't match requirement
    """
    from packaging import specifiers, version

    current = python_version or sys.version.split(maxsplit=1)[0]
    try:
        spec = specifiers.SpecifierSet(version_spec)
        # Interpreters built from a checkout report "3.14.0+"
        if version.Version(current.rstrip("+")).base_version not in spec:
            msg = (
                f"Script {script_path} requires Python {version_spec}, "
                f"but current version is {current}"
            )
            raise DependencyError(msg)  # noqa: TRY301

    except Exception as exc:
        if isinstance(exc, DependencyError):
            raise
        msg = f"Invalid Python version specifier {version_spec!r}: {exc}"
        raise DependencyError(msg) from exc
