"""Tests for remote callable package dependency inference."""

import epregistry
import pytest

from exxec.remote_callable import infer_package_dependencies


def test_infer_empty_import_path() -> None:
    assert infer_package_dependencies("") == []


@pytest.mark.parametrize("import_path", ["json.dumps", "math.sqrt", "os.path.join", "builtins.len"])
def test_infer_stdlib_modules_return_empty(import_path: str) -> None:
    assert infer_package_dependencies(import_path) == []


def test_infer_installed_module_with_different_distribution_name() -> None:
    # `upath` is provided by `universal_pathlib`, `attr` by `attrs` (transitive runtime deps).
    assert infer_package_dependencies("upath.UPath") == ["universal_pathlib"]
    assert infer_package_dependencies("attr.define") == ["attrs"]


def test_infer_installed_module_matching_distribution_name() -> None:
    assert infer_package_dependencies("pydantic.BaseModel") == ["pydantic"]


def test_infer_normalized_module_name() -> None:
    assert infer_package_dependencies("PYDANTIC.BaseModel") == ["pydantic"]


def test_infer_fallback_mapping_for_uninstalled_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(epregistry, "package_to_distributions", lambda _name: None)
    monkeypatch.setattr(epregistry, "package_to_distribution", lambda _name: None)

    assert infer_package_dependencies("cv2.imread") == ["opencv-python"]
    assert infer_package_dependencies("PIL.Image.open") == ["Pillow"]
    assert infer_package_dependencies("nonexistent_pkg_xyz.func") == ["nonexistent_pkg_xyz"]


def test_infer_deduplicates_namespace_distributions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        epregistry,
        "package_to_distributions",
        lambda name: ["pkg-a", "pkg-b", "pkg-a"] if name == "myns" else None,
    )

    assert infer_package_dependencies("myns.sub.func") == ["pkg-a", "pkg-b"]
