"""Beam image setup (no credentials needed)."""

import pytest


pytest.importorskip("beam")

from exxec.beam_provider.helpers import get_image


def test_javascript_dependencies_install_in_one_build_step():
    image = get_image("javascript", ["lodash", "left pad"])
    assert [step.command for step in image.build_steps] == ["npm install lodash 'left pad'"]


def test_javascript_without_dependencies_has_no_build_steps():
    assert get_image("typescript", []).build_steps == []
