"""Pure-function tests for the pick-and-place prop parameters.

The script itself needs a GPU and PhysX, but the numbers a prop is given — its size, mass and friction — are a plain
function and are what the report quotes, so they are pinned here. Session 17 D measured 187 graspable household meshes
with no physics at all; these are the parameters that replace that absence.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "scene_pick_place.py"


def _module():
    """Load the script by path. It must go into ``sys.modules`` first: it defines dataclasses under
    ``from __future__ import annotations``, and dataclass field resolution looks the defining module up there."""
    name = "scene_pick_place_params"
    if name in sys.modules:
        return sys.modules[name]
    sys.path[:0] = [str(REPO), str(REPO / "scripts")]
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_box_is_a_five_centimetre_sixy_gramme_prop():
    size, mass, friction = _module()._object_params("box")
    assert size == (0.05, 0.05, 0.05)
    assert mass == 0.06
    assert friction == 1.0


def test_cup_is_a_real_mug_size_not_a_box():
    size, mass, friction = _module()._object_params("cup")
    assert size == (0.06, 0.06, 0.09), "6 cm across and 9 cm tall"
    assert mass == 0.12
    assert friction == 1.0


def test_a_prop_mass_is_light_enough_for_the_arm():
    """The ARX5 payload is ~0.5 kg; both props must be comfortably under it or the grasp test measures the arm."""
    module = _module()
    for kind in ("box", "cup"):
        _size, mass, _friction = module._object_params(kind)
        assert 0.02 <= mass <= 0.3, f"{kind} mass {mass} kg is outside what the arm should be asked to lift"
