"""The height-scanner override must be conditional: the flat variants have no scanner, the rough ones do."""

from __future__ import annotations

from types import SimpleNamespace

from common.cerberus_compat.scene_overrides import point_height_scanner


def test_points_the_scanner_when_the_variant_has_one():
    scanner = SimpleNamespace(prim_path="/World/envs/env_.*/Robot/base")
    scene = SimpleNamespace(height_scanner=scanner)
    assert point_height_scanner(scene, "Geometry/base") is True
    assert scanner.prim_path == "{ENV_REGEX_NS}/Robot/Geometry/base"


def test_skips_a_variant_without_a_scanner_instead_of_raising():
    scene = SimpleNamespace(height_scanner=None)
    assert point_height_scanner(scene, "Geometry/base") is False


def test_skips_a_scene_that_has_no_scanner_attribute():
    assert point_height_scanner(SimpleNamespace(), "Geometry/base") is False
