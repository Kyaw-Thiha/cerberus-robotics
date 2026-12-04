"""Pure-helper tests for the S1 harness (no Isaac import at module scope)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import s1_harness as H


def close(a, b, tol=1e-9):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def test_identity_rotation():
    assert close(H.rotate_wxyz((1.0, 0.0, 0.0, 0.0), (1.0, 2.0, 3.0)), (1.0, 2.0, 3.0))


def test_rotation_about_z_maps_x_to_y():
    q = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))  # 90 deg about z
    assert close(H.rotate_wxyz(q, (1.0, 0.0, 0.0)), (0.0, 1.0, 0.0), 1e-9)


def test_rotation_about_y_maps_x_to_minus_z():
    q = (math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0)  # 90 deg about y
    assert close(H.rotate_wxyz(q, (1.0, 0.0, 0.0)), (0.0, 0.0, -1.0), 1e-9)


def test_pad_face_offset_point():
    # The pad midpoint is 0.153354 m along link6 +x; at rest that is world x = link6 x + 0.153354.
    q = (1.0, 0.0, 0.0, 0.0)
    assert close(H.rotate_wxyz(q, (H.PAD_FACE_X_LINK6, 0.0, 0.0)),
                 (H.PAD_FACE_X_LINK6, 0.0, 0.0))


def test_constants_match_the_measured_kitchen_object():
    assert H.CUBE_EDGE_M == 0.052
    assert H.GRIPPER_OPEN == 0.044
    assert abs(H.PAD_FACE_X_LINK6 - 0.153354) < 1e-9


def test_resolve_physx_cfg_walks_the_preset_container():
    from types import SimpleNamespace as NS

    concrete = NS(solver_position_iteration_count=4, enable_ccd=False)
    # direct
    assert H.resolve_physx_cfg(NS(physics=concrete)) is concrete
    # PresetCfg.default
    assert H.resolve_physx_cfg(NS(physics=NS(default=concrete))) is concrete
    # PhysxAutoCfg.isaacsim_physx
    assert H.resolve_physx_cfg(NS(physics=NS(isaacsim_physx=concrete))) is concrete
    # named wrapper holding the concrete cfg
    assert H.resolve_physx_cfg(NS(physics=NS(physx=concrete))) is concrete
    # nothing resolvable
    assert H.resolve_physx_cfg(NS(physics=NS(other=1))) is None
    assert H.resolve_physx_cfg(NS()) is None
