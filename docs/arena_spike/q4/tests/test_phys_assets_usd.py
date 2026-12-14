"""USD-level gate: run the Q4 observation and verify code against the REAL assets in ``data/assets/go2_arx5``.

This is the CPU half of "the knob reached the asset". It proves three things that no fake can:

* the default (patched) finger colliders live inside an instanceable reference, which is why a spawner-level
  material/offset override could never have reached them before ``make_uninstanceable`` (the q10 failure mode);
* the 5 mm and 10 mm pad-box assets carry exactly one active Cube per finger, on the measured pad-face plane, with
  no active hull, and the gate accepts each for its own thickness and rejects the 5 mm for a 10 mm request;
* the existing builder reproduces the committed 5 mm asset SEMANTICALLY (byte-level md5 does not: the USD crate
  export numbers flattened prototypes differently on every run -- measured, three builds, three md5s).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
for _p in (REPO, REPO / "docs/arena_spike/q4", REPO / "docs/arena_spike/q3"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

pytest.importorskip("pxr")

import q3_readback
import q4_assets
import q4_physics as Q
import q4_readback as R
from pxr import Usd

ASSETS = REPO / "data" / "assets" / "go2_arx5"
PATCHED = ASSETS / "go2_arx5_patched.usd"
PADBOXES_5MM = ASSETS / "go2_arx5_padboxes.usd"
PADBOXES_10MM = ASSETS / "go2_arx5_padboxes10.usd"

requires_assets = pytest.mark.skipif(
    not (PATCHED.is_file() and PADBOXES_5MM.is_file()),
    reason="data/assets/go2_arx5/*.usd absent (gitignored build outputs)")


def _observe(path: Path) -> dict:
    stage = Usd.Stage.Open(str(path))
    assert stage is not None
    return R.observe_stage_physics(stage, requested_asset=str(path))


@requires_assets
def test_patched_finger_colliders_are_inside_an_instanceable_reference():
    observed = _observe(PATCHED)
    for link in ("link7", "link8"):
        colliders = observed["pads"][link]["colliders"]
        assert len(colliders) == 2, colliders
        assert any(c.get("instance_proxy") for c in colliders), (
            "the URDF converter's hull is an instance proxy; a spawner override skips it (prims.py:622-625)")
        assert all(str(c.get("approximation")) == "convexHull" for c in colliders)
        assert all(c.get("material") is None for c in colliders)
        assert all(c.get("contact_offset") is None and c.get("rest_offset") is None for c in colliders)


@requires_assets
def test_contact_offset_request_fails_against_the_unmodified_patched_asset():
    """The baseline: no authored offsets. A request must fail, not pass on a cfg that never reached the USD."""
    observed = _observe(PATCHED)
    out = Q.verify_physics({"asset": "patched", "contact_offset": 0.01, "rest_offset": 0.0}, observed)
    assert not out["ok"]
    failed = {row["name"] for row in out["checks"] if not row["ok"]}
    assert {"contact_offset", "rest_offset"} <= failed


@requires_assets
def test_friction_request_fails_against_the_unmodified_patched_asset():
    observed = _observe(PATCHED)
    out = Q.verify_physics({"pad_friction": 2.0, "combine": "max"}, observed)
    assert not out["ok"]


@requires_assets
@pytest.mark.parametrize("path,thickness", [(PADBOXES_5MM, 0.005), (PADBOXES_10MM, 0.010)])
def test_pad_box_asset_has_one_active_cube_per_finger(path, thickness):
    if not path.is_file():
        pytest.skip(f"{path.name} not built")
    observed = _observe(path)
    for link in ("link7", "link8"):
        colliders = observed["pads"][link]["colliders"]
        assert len(colliders) == 1, colliders
        box = colliders[0]
        assert str(box["type"]) == "Cube"
        assert box["active"] is True
        assert box["scale"][1] == pytest.approx(thickness, abs=1e-6)
        assert box["scale"][0] == pytest.approx(0.015, abs=1e-6)
        centre_y = (box["translate"] or box.get("parent_translate") or [0, 0, 0])[1]
        inner = centre_y - (box["scale"][1] / 2.0 if q3_readback.PAD_FACE_INNER_Y[link] > 0
                            else -box["scale"][1] / 2.0)
        assert inner == pytest.approx(q3_readback.PAD_FACE_INNER_Y[link], abs=1e-6)
        # inactive prims are not traversed, so their absence is the evidence
        assert observed["pads"][link]["hull_paths"] == [] or all(
            state["active"] is not True for state in observed["pads"][link]["hull_paths"])


@requires_assets
def test_ten_mm_asset_passes_its_own_gate():
    if not PADBOXES_10MM.is_file():
        pytest.skip("10 mm asset not built")
    observed = _observe(PADBOXES_10MM)
    out = Q.verify_physics({"asset": "padboxes", "pad_box_thickness_mm": 10.0}, observed)
    assert out["ok"], out["failures"]
    assert Path(observed["asset"]["layer"]).name == "go2_arx5_padboxes10.usd"


@requires_assets
def test_five_mm_asset_fails_a_ten_mm_request():
    observed = _observe(PADBOXES_5MM)
    out = Q.verify_physics({"asset": "padboxes", "pad_box_thickness_mm": 10.0}, observed)
    assert not out["ok"]
    failed = {row["name"] for row in out["checks"] if not row["ok"]}
    assert {"pad_box_link7_thickness", "pad_box_link8_thickness"} <= failed


@requires_assets
def test_five_mm_asset_passes_a_five_mm_request():
    observed = _observe(PADBOXES_5MM)
    out = Q.verify_physics({"asset": "padboxes", "pad_box_thickness_mm": 5.0}, observed)
    assert out["ok"], out["failures"]


@requires_assets
def test_ten_mm_asset_fails_a_five_mm_request():
    if not PADBOXES_10MM.is_file():
        pytest.skip("10 mm asset not built")
    out = Q.verify_physics({"asset": "padboxes", "pad_box_thickness_mm": 5.0}, _observe(PADBOXES_10MM))
    assert not out["ok"]


@requires_assets
def test_gate_rejects_an_observed_document_with_an_active_hull():
    if not PADBOXES_10MM.is_file():
        pytest.skip("10 mm asset not built")
    observed = _observe(PADBOXES_10MM)
    observed["pads"]["link8"]["colliders"].append(
        {"path": "synthetic/active_hull", "type": "Mesh", "scale": None, "translate": None, "active": True,
         "material": None, "contact_offset": None, "rest_offset": None})
    out = Q.verify_physics({"asset": "padboxes", "pad_box_thickness_mm": 10.0}, observed)
    assert not out["ok"]


@requires_assets
def test_gate_rejects_a_box_shifted_off_the_pad_face():
    if not PADBOXES_10MM.is_file():
        pytest.skip("10 mm asset not built")
    observed = _observe(PADBOXES_10MM)
    box = observed["pads"]["link7"]["colliders"][0]
    pose = box["translate"] if box["translate"] is not None else box["parent_translate"]
    pose[1] += 0.003
    out = Q.verify_physics({"asset": "padboxes", "pad_box_thickness_mm": 10.0}, observed)
    assert not out["ok"]


@requires_assets
def test_committed_5mm_asset_md5_matches_the_table():
    record = q4_assets.record(PADBOXES_5MM)
    assert record["md5"] == Q.ASSET_MD5["go2_arx5_padboxes.usd"]


@requires_assets
def test_builder_reproduces_the_5mm_asset_semantically(tmp_path):
    out = tmp_path / "rebuild_5mm.usd"
    report = q4_assets.build(5.0, out)
    assert [p["size_m"][1] for p in report["pads"].values()] == [pytest.approx(0.005)] * 2
    assert len(report["deactivated"]) == 4
    result = q4_assets.compare(PADBOXES_5MM, out)
    assert result["same"], "the thickness parameter's default must reproduce the committed 5 mm semantics"


@requires_assets
def test_ten_mm_asset_uses_the_split_translate_scale_authoring():
    """Isaac Sim 6 guidance: translate on a parent xform, scale on the child Cube that carries CollisionAPI."""
    if not PADBOXES_10MM.is_file():
        pytest.skip("10 mm asset not built")
    report = __import__("json").loads((REPO / "docs/arena_spike/q4/q4_artifact_padboxes10.json").read_text())
    assert report["split_translate_scale"] is True
    observed = _observe(PADBOXES_10MM)
    for link in ("link7", "link8"):
        box = observed["pads"][link]["colliders"][0]
        assert box["translate"] is None, "the collider prim must not carry a translate of its own"
        assert box["parent_translate"] is not None
        assert box["path"].endswith("/box")


@requires_assets
def test_split_scale_build_is_accepted_by_the_gate(tmp_path):
    out = tmp_path / "go2_arx5_padboxes10.usd"
    report = q4_assets.build(10.0, out, split_scale=True)
    assert report["split_translate_scale"] is True
    observed = _observe(out)
    assert Q.verify_physics({"asset": "padboxes", "pad_box_thickness_mm": 10.0}, observed)["ok"]


@requires_assets
def test_builder_makes_a_10mm_asset_with_the_face_plane_fixed(tmp_path):
    out = tmp_path / "go2_arx5_padboxes10.usd"
    report = q4_assets.build(10.0, out)
    for link, pad in report["pads"].items():
        assert pad["size_m"][1] == pytest.approx(0.010)
        assert pad["inner_face_y"] == pytest.approx(q3_readback.PAD_FACE_INNER_Y[link], abs=1e-6)
    assert len(report["deactivated"]) == 4
    observed = _observe(out)
    assert Q.verify_physics({"asset": "padboxes", "pad_box_thickness_mm": 10.0}, observed)["ok"]


# --- H1: the robot's articulation root, not the first one in traversal order -----------------------------------
def _synthetic_stage(roots: dict, robot_prim: bool = True) -> Usd.Stage:
    """A stage with articulation roots authored by attribute namespace (usd-core registers no PhysX schemas)."""
    from pxr import Sdf, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/envs/env_0")
    if robot_prim:
        UsdGeom.Xform.Define(stage, "/World/envs/env_0/Robot")
    for path, (pos, vel) in roots.items():
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        prim.CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(pos)
        prim.CreateAttribute("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(vel)
    scene = UsdGeom.Xform.Define(stage, "/physicsScene").GetPrim()
    for name, value in (("minPositionIterationCount", 64), ("maxPositionIterationCount", 64),
                        ("minVelocityIterationCount", 16), ("maxVelocityIterationCount", 16)):
        scene.CreateAttribute(f"physxScene:{name}", Sdf.ValueTypeNames.Int).Set(value)
    scene.CreateAttribute("physxScene:enableCCD", Sdf.ValueTypeNames.Bool).Set(False)
    scene.CreateAttribute("physxScene:enableGPUDynamics", Sdf.ValueTypeNames.Bool).Set(True)
    return stage


DOOR = "/World/envs/env_0/Geometry/door"
ROBOT = "/World/envs/env_0/Robot"


def test_solver_readback_selects_the_robot_root_not_the_first_articulation():
    """The kitchen door is an articulation spawned before the robot; the gate must read the robot's root."""
    stage = _synthetic_stage({DOOR: (4, 0), ROBOT: (64, 16)})
    observed = R.observe_stage_physics(stage)
    sim = observed["sim"]
    assert sim["articulation_prim_count"] == 2
    assert sim["articulation_selection"] == "robot"
    assert sim["articulation_prim"] == ROBOT
    assert sim["robot_articulation_prims"] == [ROBOT]
    assert sim["other_articulation_prims"] == [DOOR]
    assert sim["articulation_solver"] == {"solver_position_iteration_count": 64,
                                          "solver_velocity_iteration_count": 16}
    out = Q.verify_physics({"solver": True}, observed)
    assert out["ok"], out["failures"]


def test_solver_readback_fails_with_two_robot_roots():
    stage = _synthetic_stage({ROBOT: (64, 16), f"{ROBOT}/go2_arx5": (64, 16)})
    observed = R.observe_stage_physics(stage)
    assert observed["sim"]["articulation_selection"] == "multiple_robot_roots"
    out = Q.verify_physics({"solver": True}, observed)
    assert not out["ok"]
    assert not next(row for row in out["checks"] if row["name"] == "solver_articulation_root")["ok"]


def test_solver_readback_fails_when_no_root_belongs_to_the_robot():
    stage = _synthetic_stage({DOOR: (64, 16)}, robot_prim=True)
    observed = R.observe_stage_physics(stage)
    assert observed["sim"]["articulation_selection"] == "no_robot_root"
    out = Q.verify_physics({"solver": True}, observed)
    assert not out["ok"]


def test_runtime_solver_write_targets_only_the_robot_root():
    stage = _synthetic_stage({DOOR: (4, 0), ROBOT: (4, 0)})
    selection = Q._solver_roots_to_write(stage)
    assert selection["selection"] == "robot"
    assert [str(p.GetPath()) for p in selection["write"]] == [ROBOT]
    assert [str(p.GetPath()) for p in selection["skip"]] == [DOOR]


def test_runtime_solver_write_writes_nothing_when_the_robot_root_is_ambiguous():
    stage = _synthetic_stage({DOOR: (4, 0), ROBOT: (64, 16), f"{ROBOT}/go2_arx5": (64, 16)})
    selection = Q._solver_roots_to_write(stage)
    assert selection["selection"] == "multiple_robot_roots"
    assert selection["write"] == []


# --- H3: a robot-wide offset fallback must fail, a finger-scoped one must pass --------------------------------
@requires_assets
def test_real_robot_colliders_outside_the_fingers_are_observed_at_baseline():
    observed = _observe(PATCHED)
    others = observed.get("robot_other_colliders")
    assert others, "the non-finger census is what makes a robot-wide fallback detectable"
    # MEASURED: the patched asset has 30 non-finger colliders and 4 finger colliders, every offset None.
    # This is what makes the equality-based scope detector safe (rest_offset 0.0 is the PhysX default).
    assert len(others) == 30
    assert sum(len(observed["pads"][link]["colliders"]) for link in ("link7", "link8")) == 4
    assert all(c["contact_offset"] is None and c["rest_offset"] is None for c in others)
    assert not any("/link7" in c["path"] or "/link8" in c["path"] for c in others)


@requires_assets
def test_real_patched_asset_distinguishes_scoped_from_whole_robot_offsets():
    observed = _observe(PATCHED)
    for link in ("link7", "link8"):
        for collider in observed["pads"][link]["colliders"]:
            collider["contact_offset"] = 0.01
            collider["rest_offset"] = 0.0
    spec = {"contact_offset": 0.01, "rest_offset": 0.0}
    # finger-scoped: every non-finger collider stays at the PhysX default -> pass
    out = Q.verify_physics(spec, observed)
    assert out["ok"], out["failures"]
    # whole-robot fallback: the same 0.01 lands on the feet -> the pads still match, only the scope check fails
    for collider in observed["robot_other_colliders"]:
        collider["contact_offset"] = 0.01
        collider["rest_offset"] = 0.0
    out = Q.verify_physics(spec, observed)
    assert not out["ok"]
    row = next(row for row in out["checks"] if row["name"] == "collision_offsets_scope")
    assert row["ok"] is False and len(row["observed"]["offenders"]) == len(observed["robot_other_colliders"])
