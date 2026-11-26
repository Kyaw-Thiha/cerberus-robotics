"""Scene overrides that must work for every go2_arx5 terrain variant, with no Isaac Lab import.

The flat variants have no ``height_scanner`` in their scene (their observation stack omits the ray-cast term) while
the rough variants do. Pointing the scanner at the fused USD's base prim is therefore conditional: doing it
unconditionally raised ``'NoneType' object has no attribute 'prim_path'`` while the task config was parsed, which is
why ``train.py --platform go2_arx5 --terrain flat`` could not even build its env.

Kept import-free so the rule is testable on a machine without Isaac Lab.
"""

from __future__ import annotations


def point_height_scanner(scene, base_prim_rel_path: str) -> bool:
    """Point ``scene.height_scanner`` at ``{ENV_REGEX_NS}/Robot/<base_prim_rel_path>`` when the scene has one.

    Returns True when a scanner was pointed, False when the variant has none. Never raises for a missing scanner.
    """
    scanner = getattr(scene, "height_scanner", None)
    if scanner is None:
        return False
    scanner.prim_path = "{ENV_REGEX_NS}/Robot/" + base_prim_rel_path
    return True
