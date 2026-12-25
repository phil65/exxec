"""Remote callable wrapper utilities."""

import annotationlib
import base64
import inspect
import json
import shlex
import sys
import textwrap
from typing import TYPE_CHECKING, Any, ForwardRef, get_type_hints

import anyenv
import epregistry

from exxec.docker_provider.provider import DockerExecutionEnvironment


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from exxec.base import ExecutionEnvironment
    from exxec.models import ExecutionResult

MODULE_TO_PACKAGE = {
    "cv2": "opencv-python",
    "PIL": "Pillow",
    "yaml": "PyYAML",
    "sklearn": "scikit-learn",
    "bs4": "beautifulsoup4",
}

RESULT_MARKER = "__EXXEC_RESULT__"
"""Starts the line with the result; the function may print, too."""

MAX_COMMAND_LENGTH = 30_000
"""Longer command lines go through a file. Linux allows 128 KiB for one argument, and the
line is one for the shell that runs it, possibly quoted once or twice more on the way."""

_CHUNK_LENGTH = 60_000

IMPORT_CODE = """
import importlib

def resolve(path, attributes):
    # `attributes` empty: `path` names both, the module is its longest part that is one
    if attributes:
        found = importlib.import_module(path)
        for name in attributes.split("."):
            found = getattr(found, name)
        return found
    module, _, attributes = path.rpartition(".")
    while True:
        try:
            return resolve(module, attributes)
        except ModuleNotFoundError as e:
            missing = e.name is not None and f"{{module}}.".startswith(f"{{e.name}}.")
            if not missing or "." not in module:
                raise
        module, _, name = module.rpartition(".")
        attributes = f"{{name}}.{{attributes}}"

function = resolve({module!r}, {attributes!r})
"""

MAIN_MODULE_CODE = """
import json
import sys

{imports}

{source_code}

function = {func_name}
"""

CALL_CODE = """
import asyncio
import inspect
import json

async def wait_for(awaitable):
    return await awaitable

args, kwargs = json.loads({arguments!r})
result = function(*args, **kwargs)
if inspect.isawaitable(result):
    result = asyncio.run(wait_for(result))
# Pydantic models: serialize to dict first
result_data = result.model_dump() if hasattr(result, "model_dump") else result
print("\\n{marker}" + json.dumps(result_data, default=str))
"""


async def _run_script(env: ExecutionEnvironment, script: str) -> ExecutionResult:
    """Run a Python script with the environment's `python`.

    Only through commands: where the filesystem's files are for a command, and whether
    there is a filesystem, depends on the provider.
    """
    command = shlex.join(["python", "-c", script])
    if len(command.encode()) <= MAX_COMMAND_LENGTH:
        return await env.execute_command(command)
    created = await env.execute_command("mktemp")
    if not created.success:
        return created
    path = shlex.quote((created.stdout or "").strip())
    try:
        data = base64.b64encode(script.encode()).decode()
        for start in range(0, len(data), _CHUNK_LENGTH):
            chunk = data[start : start + _CHUNK_LENGTH]
            written = await env.execute_command(f"printf %s {chunk} >> {path}")
            if not written.success:
                return written
        loader = "import base64, sys; exec(base64.b64decode(open(sys.argv[1], 'rb').read()))"
        return await env.execute_command(f"python -c {shlex.quote(loader)} {path}")
    finally:
        await env.execute_command(f"rm -f {path}")


def _find_result(output: str) -> str:
    """Return the JSON of the result line, ignoring what the function printed.

    Raises:
        RuntimeError: If the function ended the interpreter before there was a result
    """
    for line in reversed(output.split("\n")):
        if line.startswith(RESULT_MARKER):
            return line.removeprefix(RESULT_MARKER)
    msg = "Remote execution failed: the function reported no result"
    raise RuntimeError(msg)


def infer_package_dependencies(import_path: str) -> list[str]:
    """Infer package dependencies from import path.

    Args:
        import_path: Import path like 'requests.get' or 'pandas.DataFrame'

    Returns:
        List of package names to install
    """
    if not import_path:
        return []
    root_module = import_path.split(".", maxsplit=1)[0]
    if root_module in sys.stdlib_module_names:
        return []
    if dists := epregistry.package_to_distributions(root_module):
        return list(dict.fromkeys(dists))
    if dist := epregistry.package_to_distribution(root_module):
        return [dist]
    return [MODULE_TO_PACKAGE.get(root_module, root_module)]


def create_remote_callable[R, **CallableP, **EnvP](
    callable_obj: Callable[CallableP, R] | str,
    env_class: Callable[EnvP, ExecutionEnvironment],
    *args: EnvP.args,
    **kwargs: EnvP.kwargs,
) -> Callable[CallableP, Awaitable[R]]:
    """Create a remote-executing version of a callable.

    Analyzes the callable to infer dependencies, then returns a wrapped
    version that executes in an isolated environment. An async function is awaited there.

    Args:
        callable_obj: Function (also a static method or an async function) or import path
            to wrap
        env_class: ExecutionEnvironment class to use
        *args: Constructor arguments for the environment
        **kwargs: Constructor keyword arguments for the environment

    Returns:
        Wrapped callable that executes remotely
    """
    # Get import path and capture return type
    return_type = None
    module, attributes = "", ""
    if isinstance(callable_obj, str):
        import_path = module = callable_obj
        is_main_module = False
    else:
        try:  # Capture return type annotation for type-safe deserialization
            # FORWARDREF: names imported only under TYPE_CHECKING become ForwardRefs
            # instead of raising NameError (annotations are evaluated lazily, PEP 649)
            type_hints = get_type_hints(callable_obj, format=annotationlib.Format.FORWARDREF)
            return_type = type_hints.get("return")
        except NameError, AttributeError, TypeError:
            return_type = None
        if isinstance(return_type, str | ForwardRef):
            return_type = None  # unresolvable: parse the result without validation

        module = callable_obj.__module__
        if hasattr(callable_obj, "__qualname__"):
            attributes = callable_obj.__qualname__
        else:
            attributes = callable_obj.__class__.__qualname__
        import_path = f"{module}.{attributes}"
        is_main_module = module == "__main__"  # Handle __main__ module case
        if is_main_module:
            # Get source and dedent it
            source_code = textwrap.dedent(inspect.getsource(callable_obj))
            func_name = getattr(callable_obj, "__name__", "unknown")
            # Extract imports and class definitions from the main module
            main_module = sys.modules["__main__"]
            imports = []
            class_defs = []
            for obj in vars(main_module).values():
                if (
                    isinstance(obj, type)
                    and hasattr(obj, "__module__")
                    and obj.__module__ == "__main__"
                ):
                    # This is a class defined in main
                    class_source = textwrap.dedent(inspect.getsource(obj))
                    class_defs.append(class_source)
                    # Add imports for the class (basic detection)
                    if hasattr(obj, "__bases__"):
                        for base in obj.__bases__:
                            if base.__module__ != "builtins":
                                imports.append(  # noqa: PERF401
                                    f"from {base.__module__} import {base.__name__}"
                                )

            # Combine imports and class definitions
            all_imports = "\n".join(set(imports))  # Remove duplicates
            all_classes = "\n".join(class_defs)
            imports_and_classes = f"{all_imports}\n\n{all_classes}".strip()
        else:
            imports_and_classes = ""
    # Infer package dependencies
    dependencies = infer_package_dependencies(import_path)
    # Filter out invalid packages like __main__
    dependencies = [dep for dep in dependencies if not dep.startswith("__")]
    # Auto-detect Pydantic dependency if BaseModel is used in __main__ module
    if (
        is_main_module
        and imports_and_classes
        and "BaseModel" in imports_and_classes
        and "pydantic" not in dependencies
    ):
        dependencies.append("pydantic")

    async def remote_wrapper(*func_args: Any, **func_kwargs: Any) -> R:
        """Wrapper that executes the callable remotely."""
        # Create execution code based on whether it's from __main__ or not
        if is_main_module:
            code = MAIN_MODULE_CODE.format(
                imports=imports_and_classes, source_code=source_code, func_name=func_name
            )
        else:
            code = IMPORT_CODE.format(module=module, attributes=attributes)
        arguments = json.dumps([func_args, func_kwargs], default=str)
        code += CALL_CODE.format(arguments=arguments, marker=RESULT_MARKER)

        # Set up environment and execute
        # Merge dependencies with user kwargs, user kwargs take precedence
        env_kwargs = {"dependencies": dependencies, **kwargs}

        async with env_class(*args, **env_kwargs) as env:  # type: ignore
            result = await _run_script(env, code)

            if not result.success:
                msg = f"Remote execution failed: {result.error}"
                raise RuntimeError(msg)

            result_str = _find_result(result.stdout or "")
            # Parse result with type validation if return type is available
            if return_type is not None:
                try:
                    return anyenv.load_json(result_str, return_type=return_type)  # type: ignore[no-any-return]
                except TypeError:
                    # Fallback: if type validation fails, try reconstructing from dict
                    data = anyenv.load_json(result_str)
                    if hasattr(return_type, "model_validate") and isinstance(data, dict):
                        return return_type.model_validate(data)  # type: ignore[no-any-return]
                    return data  # type: ignore[no-any-return]
            return anyenv.load_json(result_str)  # type: ignore[no-any-return]

    return remote_wrapper


if __name__ == "__main__":
    import asyncio

    from pydantic import BaseModel

    from exxec.docker_provider.provider import DockerExecutionEnvironment

    class Person(BaseModel):
        """A person with name, age, and optional email."""

        name: str
        age: int
        email: str | None = None

    def create_person(name: str, age: int, email: str | None = None) -> Person:
        """Create and return a Person BaseModel."""
        return Person(name=name, age=age, email=email)

    async def main() -> None:
        """Run the main program."""
        print("\n=== Testing Pydantic BaseModel round-trip ===")
        remote_create_person = create_remote_callable(
            create_person,
            DockerExecutionEnvironment,
            default_command_timeout=60.0,
        )
        person = await remote_create_person("Alice", 30, "alice@example.com")
        print(f"Result: {person!r}")
        print(f"Type: {type(person)}")
        print(f"Name: {person.name}")
        print(f"Age: {person.age}")
        print(f"Email: {person.email}")
        print(f"Is Person instance: {isinstance(person, Person)}")
        print("✅ Completed Pydantic BaseModel round-trip with full type safety!")

    asyncio.run(main())
