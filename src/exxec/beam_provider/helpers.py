"""Helper functions for the beam provider."""

import shlex
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from beam import Image  # type: ignore[import-untyped]

    from exxec.parse_output import Language


def get_image(language: Language, deps: list[str]) -> Image:
    """Get an image for the given language and dependencies."""
    from beam import Image

    match language:
        case "python":
            return Image(python_version="python3.12", python_packages=deps)
        case "javascript" | "typescript":
            # Use a Node.js base image for JS/TS
            image = Image(base_image="node:20")
            if deps:
                # A list of commands: a plain string would be one build step per character
                image.add_commands([shlex.join(["npm", "install", *deps])])
            return image
        case _:
            return Image(python_version="python3.12", python_packages=deps)
