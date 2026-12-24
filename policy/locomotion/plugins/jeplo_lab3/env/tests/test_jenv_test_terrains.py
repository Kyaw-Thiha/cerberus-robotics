"""CPU tests for the deterministic S24 terrain test scene (real mesh rays + height fields)."""

from __future__ import annotations

import ast
import copy
import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

_ENV = Path(__file__).resolve().parent.parent


class _StubBase:
    def copy(self):
        return copy.deepcopy(self)

    def validate(self):
        return None


_REPO = Path(__file__).resolve().parents[6]
_REF = _REPO / "data/ref/IsaacLab-v3.0.0/source/isaaclab/isaaclab/terrains"
if not _REF.is_dir():
    pytest.skip("needs the Isaac Lab 3.0.0 source in data/ref", allow_module_level=True)


def _class_annotations(path: Path, class_name: str) -> dict[str, str]:
    """Annotated field names of one class body, read with ast from the real source."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            fields = {}
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    fields[stmt.target.id] = ast.unparse(stmt.annotation)
            return fields
    raise AssertionError(f"class {class_name} not found in {path}")


_SUB_FIELDS = _class_annotations(_REF / "sub_terrain_cfg.py", "SubTerrainBaseCfg")
_HF_FIELDS = _class_annotations(_REF / "height_field/hf_terrains_cfg.py", "HfTerrainBaseCfg")
_GEN_FIELDS = _class_annotations(_REF / "terrain_generator_cfg.py", "TerrainGeneratorCfg")


def _config_init(self, **values):
    allowed: set[str] = set()
    for klass in type(self).__mro__:
        allowed.update(getattr(klass, "__annotations__", {}).keys())
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise TypeError(
            f"{type(self).__name__} got unknown config field(s) {unknown}; allowed: {sorted(allowed)}"
        )
    for klass in reversed(type(self).__mro__):
        for key, value in klass.__dict__.items():
            if key.startswith("__") or key in ("copy", "validate"):
                continue
            self.__dict__[key] = copy.deepcopy(value)
    self.__dict__.update(values)


def _configclass(cls=None, **kwargs):
    def wrap(c):
        c.__init__ = _config_init
        return c

    return wrap(cls) if cls is not None else wrap


def _install_stubs():
    """Minimal isaaclab / trimesh / scipy modules: only the pure height-field path runs."""
    for name in (
        "isaaclab",
        "isaaclab.utils",
        "isaaclab.terrains",
        "isaaclab.terrains.height_field",
        "isaaclab.terrains.terrain_generator_cfg",
        "isaaclab.terrains.terrain_generator",
        "trimesh",
        "trimesh.util",
        "scipy",
        "scipy.interpolate",
        "scipy.ndimage",
    ):
        sys.modules[name] = types.ModuleType(name)
    isaaclab = sys.modules["isaaclab"]
    util = sys.modules["isaaclab.utils"]
    util.configclass = _configclass
    base = type("SubTerrainBaseCfg", (_StubBase,), {"__annotations__": dict(_SUB_FIELDS)})
    base.__init__ = _config_init
    sys.modules["isaaclab.terrains.sub_terrain_cfg"] = types.ModuleType("isaaclab.terrains.sub_terrain_cfg")
    sys.modules["isaaclab.terrains.sub_terrain_cfg"].SubTerrainBaseCfg = base
    hf = sys.modules["isaaclab.terrains.height_field"]
    hf.SUB_BASE = base
    hf_cfg = type("HfTerrainBaseCfg", (base,), {"__annotations__": dict(_HF_FIELDS)})
    hf_cfg.__init__ = _config_init
    hf.HfTerrainBaseCfg = hf_cfg
    tgc = sys.modules["isaaclab.terrains.terrain_generator_cfg"]
    tgc_cfg = type("TerrainGeneratorCfg", (_StubBase,), {"__annotations__": dict(_GEN_FIELDS)})
    tgc_cfg.__init__ = _config_init
    tgc.TerrainGeneratorCfg = tgc_cfg
    tg = sys.modules["isaaclab.terrains.terrain_generator"]
    tg.TerrainGenerator = type("TerrainGenerator", (_StubBase,), {})
    isaaclab.terrains = sys.modules["isaaclab.terrains"]
    isaaclab.utils = util
    trimesh = sys.modules["trimesh"]
    trimesh.Trimesh = type("Trimesh", (), {})
    trimesh.util = sys.modules["trimesh.util"]
    trimesh.util.concatenate = lambda *a, **k: None
    scipy = sys.modules["scipy"]
    scipy.interpolate = sys.modules["scipy.interpolate"]
    sys.modules["scipy.interpolate"].RectBivariateSpline = lambda *a, **k: None
    scipy.ndimage = sys.modules["scipy.ndimage"]
    sys.modules["scipy.ndimage"].binary_dilation = lambda *a, **k: None


def _load_module():
    _install_stubs()
    root = types.ModuleType("jenv_terrain_test_pkg")
    root.__path__ = [str(_ENV)]
    terrain_pkg = types.ModuleType("jenv_terrain_test_pkg.terrain")
    terrain_pkg.__path__ = [str(_ENV / "terrain")]
    sys.modules["jenv_terrain_test_pkg"] = root
    sys.modules["jenv_terrain_test_pkg.terrain"] = terrain_pkg
    return importlib.import_module("jenv_terrain_test_pkg.terrain.eval_terrains_cfg")


@pytest.fixture(scope="module")
def tc():
    """The module under fake packages; the real ones come back afterwards for other test files."""
    before = dict(sys.modules)
    yield _load_module()
    fake = ("isaaclab", "trimesh", "scipy", "jenv_terrain_test_pkg")
    for name in [n for n in sys.modules if n.split(".")[0] in fake]:
        del sys.modules[name]
    sys.modules.update({n: m for n, m in before.items() if n.split(".")[0] in fake})


def _runs_pixels(profile: np.ndarray, vertical_scale: float) -> list[tuple[int, int]]:
    px = np.rint(profile / vertical_scale).astype(int)
    nz = np.flatnonzero(px > 0)
    first, last = int(nz[0]), int(nz[-1]) + 1
    runs = []
    start = first
    for i in range(first + 1, last + 1):
        if i == last or px[i] != px[start]:
            runs.append((int(px[start]), i - start))
            start = i
    return runs


def _ray_down(vertices: np.ndarray, triangles: np.ndarray, x: float, y: float) -> float:
    """Vertical ray down on the real triangle mesh; returns the highest hit z (vectorized)."""
    tri = vertices[triangles]
    a = tri[:, 0, :2]
    b = tri[:, 1, :2]
    c = tri[:, 2, :2]
    v0 = b - a
    v1 = c - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    v2 = np.array([x, y]) - a
    safe = np.abs(den) > 1e-12
    u = np.where(safe, (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / np.where(safe, den, 1.0), -1.0)
    v = np.where(safe, (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / np.where(safe, den, 1.0), -1.0)
    hit = safe & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.0 + 1e-6)
    if not bool(hit.any()):
        raise AssertionError(f"ray at ({x}, {y}) missed the mesh")
    z = tri[hit, 0, 2] + u[hit] * (tri[hit, 1, 2] - tri[hit, 0, 2]) + v[hit] * (tri[hit, 2, 2] - tri[hit, 0, 2])
    return float(np.max(z))


def test_config_stubs_take_exactly_the_real_fields(tc):
    e = tc._sub_cfg(tc.tile_spec("stairs_10"), tc._jep())
    assert e.horizontal_scale == tc.GRID_SCALE and e.platform_len == tc.PLATFORM_LEN_M
    assert "pad_width" not in e.__annotations__
    jep = tc._jep()
    with pytest.raises(TypeError, match="unknown config field"):
        jep.ParkourSubTerrainBaseCfg(pad_width=0.1)
    with pytest.raises(TypeError, match="unknown config field"):
        jep.ExtremeParkourDiscreteGridTerrainCfg(pad_width=0.1, not_a_field=1)
    rough = tc._sub_cfg(tc.tile_spec("rough_easy"), jep)
    assert rough.pad_width == 0.1 and rough.pad_height == 0.0
    with pytest.raises(TypeError, match="unknown config field"):
        jep.ParkourTerrainGeneratorCfg(size=tc.TILE_SIZE, bogus=1)
    # The real field lists were read from the reference sources.
    assert {"proportion", "size", "function"} <= set(_SUB_FIELDS)
    assert {"border_width", "horizontal_scale", "vertical_scale"} <= set(_HF_FIELDS)
    assert {"num_rows", "num_cols", "sub_terrains"} <= set(_GEN_FIELDS)


def test_scene_holds_all_tile_types_on_one_shared_grid(tc):
    cells = tc.cell_specs()
    tiles = tc.tile_specs()
    assert len(cells) == 18
    assert sum(c["kind"] == "stairs" for c in cells) == 12
    assert sum(c["kind"] == "box" for c in cells) == 4
    assert sum(c["kind"] == "rough" for c in cells) == 2
    assert len({c["tile"] for c in cells}) == 10
    assert {c["tile"] for c in cells} == {t["name"] for t in tiles}
    assert {t["horizontal_scale"] for t in tiles} == {tc.GRID_SCALE}
    assert tc.GRID_SCALE == 0.03
    cfg = tc.make_generator_cfg()
    assert cfg.num_cols == 18 and cfg.num_rows == 2 and cfg.curriculum is True
    assert cfg.horizontal_scale == tc.GRID_SCALE and cfg.slope_threshold == tc.SLOPE_THRESHOLD
    assert tc.SLOPE_THRESHOLD == 0.5
    assert list(cfg.sub_terrains) == [c["name"] for c in cells]
    assert sum(float(s.proportion) for s in cfg.sub_terrains.values()) == pytest.approx(1.0)
    for sub in cfg.sub_terrains.values():
        assert sub.horizontal_scale == tc.GRID_SCALE
        assert sub.slope_threshold == 0.5
    tri = tc.triangle_count()
    assert tri == {"rows": 2, "cols": 18, "triangles": 6_480_000}
    print(f"scene triangles: {tri}")


def test_all_tile_goals_are_far_outside_the_scene(tc):
    jep = tc._jep()
    for spec in tc.tile_specs():
        cfg = tc._sub_cfg(spec, jep)
        cfg.size = (8.97, 8.97)
        result = tc._raw_inner(spec, cfg, float(spec.get("difficulty", 0.0)), jep)
        goals, goal_heights, goal_y_shift = result[1], result[2], result[3]
        assert goals.shape == (tc.NUM_GOALS, 2)
        assert float(np.min(goals[:, 0])) >= tc.GOAL_FAR_M - 1.0
        assert np.allclose(goal_heights, 0.0)
        assert np.allclose(goal_y_shift, 0.0)


def test_stairs_heights_depths_top_and_width(tc):
    for level_cm in tc.STAIR_LEVELS_CM:
        name = f"stairs_{level_cm:02d}"
        heights = tc.height_field_m(name)
        h = tc.GRID_SCALE
        level = level_cm / 100.0
        assert heights.shape == (301, 301)
        mid = heights.shape[1] // 2
        profile = heights[:, mid]
        runs = _runs_pixels(profile, tc.VERTICAL_SCALE)
        step_px = round(tc.STEP_DEPTH_M / h)
        top_px = round(tc.TOP_LEN_M / h)
        assert step_px * h == pytest.approx(0.30)
        assert top_px * h == pytest.approx(2.4)
        expected = [(round(level * k / tc.VERTICAL_SCALE), step_px) for k in range(1, 5)]
        assert runs[:4] == expected
        assert runs[4] == (round(5 * level / tc.VERTICAL_SCALE), step_px + top_px)
        assert runs[5:] == [
            (round(level * k / tc.VERTICAL_SCALE), step_px) for k in (4, 3, 2, 1)
        ]
        nz = np.flatnonzero(profile > 0)
        # First step edge at -2.7 m, last nonzero edge (step 1) ends at 2.4 m.
        first_x = nz[0] * h - 4.5
        end_x = (nz[-1] + 1) * h - 4.5
        assert first_x == pytest.approx(tc.STAIRS_START_M, abs=1e-9)
        assert end_x == pytest.approx(tc.STAIRS_END_M - 0.30, abs=1e-9)
        assert np.max(profile) == pytest.approx(5 * level)
        row = heights.shape[0] // 2
        across = heights[row, :]
        y_nz = np.flatnonzero(across > 0)
        width = (y_nz[-1] - y_nz[0] + 1) * h
        assert width == pytest.approx(6.0, abs=1e-9)
        assert tc.ground_height_m(tc.cell_spec(f"stairs_{level_cm:02d}_up"), -0.4, 0.0) == pytest.approx(5 * level)


def test_box_is_one_single_plateau_6m_wide(tc):
    for level_cm in tc.BOX_LEVELS_CM:
        name = f"box_{level_cm:02d}"
        heights = tc.height_field_m(name)
        h = tc.GRID_SCALE
        level = level_cm / 100.0
        assert heights.shape == (301, 301)
        assert np.max(heights) == pytest.approx(level)
        along_x = np.flatnonzero(heights[:, 150] > 0)
        along_y = np.flatnonzero(heights[150, :] > 0)
        assert along_x.size * h == pytest.approx(tc.BOX_LENGTH_M, abs=1e-9)
        assert along_y.size * h == pytest.approx(tc.BOX_WIDTH_M, abs=1e-9)
        assert np.allclose(heights[along_x, 150], level)
        profile = heights[:, 150]
        transitions = int(np.sum(~np.isclose(profile[1:], profile[:-1])))
        assert transitions == 2
        for y in (-2.5, -1.25, 0.0, 1.25, 2.5):
            assert np.max(heights[:, int(round((y + 4.5) / h))]) == pytest.approx(level)


def test_rough_grids_at_training_difficulties(tc):
    easy = tc.height_field_m("rough_easy")
    hard = tc.height_field_m("rough_hard")
    assert easy.shape == hard.shape == (301, 301)
    assert np.allclose(easy, tc.height_field_m("rough_easy"))
    assert np.allclose(hard, tc.height_field_m("rough_hard"))
    assert float(np.max(easy)) == pytest.approx(0.04)
    assert float(np.max(hard)) == pytest.approx(0.16)
    assert float(np.max(hard)) > float(np.max(easy))
    assert len(np.unique(np.rint(easy / tc.VERTICAL_SCALE))) > 2
    assert len(np.unique(np.rint(hard / tc.VERTICAL_SCALE))) > 2


def test_cell_layout_matches_generated_height_field(tc):
    for cell in tc.cell_specs():
        layout = tc.cell_layout(cell, speed_mps=0.5, time_factor=1.6)
        heights = tc.height_field_m(cell["tile"])
        h = tc.GRID_SCALE
        mid = heights.shape[1] // 2
        profile = heights[:, mid]

        def world_x(idx: int) -> float:
            return idx * h - 4.5

        if cell["kind"] == "stairs":
            nz = np.flatnonzero(profile > 0)
            first_x = world_x(int(nz[0]))
            last_x = world_x(int(nz[-1]))
            if cell["mode"] == "up":
                assert layout["start_x_m"] == pytest.approx(tc.STAIRS_START_M - 1.0)
                assert layout["finish_x_m"] == pytest.approx(tc.STAIRS_TOP_START_M + 0.8)
                assert layout["path_length_m"] == pytest.approx(3.3)
                assert layout["start_z_m"] == 0.0
                assert layout["finish_x_m"] < last_x
            elif cell["mode"] == "down":
                assert layout["start_x_m"] == pytest.approx(tc.STAIRS_TOP_END_M - 1.0)
                assert layout["finish_x_m"] == pytest.approx(tc.STAIRS_END_M + 0.8)
                assert layout["start_z_m"] == pytest.approx(5 * cell["level_m"])
                assert layout["path_length_m"] == pytest.approx(3.3)
            else:
                assert layout["start_yaw_rad"] == pytest.approx(np.pi / 4)
                assert layout["start_x_m"] == pytest.approx(tc.STAIRS_START_M - 1.0)
                y_start = layout["start_y_m"]
                y_end = layout["finish_y_m"]
                assert min(y_start, y_end) >= -3.0 + 0.7
                assert max(y_start, y_end) <= 3.0 - 0.7
                assert layout["path_length_m"] == pytest.approx(3.3 / np.cos(np.pi / 4))
            if cell["mode"] != "down":
                assert layout["start_x_m"] < first_x
            else:
                assert tc.STAIRS_TOP_START_M < layout["start_x_m"] < tc.STAIRS_TOP_END_M
        elif cell["kind"] == "box":
            assert layout["start_x_m"] == pytest.approx(-0.75 - 1.0)
            assert layout["finish_x_m"] == pytest.approx(0.75 + 0.8)
            assert layout["path_length_m"] == pytest.approx(3.3)
        else:
            assert layout["start_x_m"] == -3.0 and layout["finish_x_m"] == 3.0
        assert layout["path_length_m"] > 0.5
        assert layout["steps"] >= 1
        assert layout["start_z_m"] >= 0.0


def test_real_mesh_rays_measure_stairs_box_and_rough(tc):
    # Stairs 15 cm: rise/step depth/top length measured by casting rays down on the real mesh.
    verts, tris = tc.mesh_for_tile("stairs_15")
    level = 0.15
    up_centres = [-2.55, -2.25, -1.95, -1.65, -1.35]
    up_z = [_ray_down(verts, tris, x, 0.0) for x in up_centres]
    assert up_z == pytest.approx([level * k for k in range(1, 6)], abs=1e-4)
    down_centres = [1.35, 1.65, 1.95, 2.25, 2.55]
    down_z = [_ray_down(verts, tris, x, 0.0) for x in down_centres]
    assert down_z == pytest.approx([level * k for k in (4, 3, 2, 1, 0)], abs=1e-4)
    top_z = [_ray_down(verts, tris, x, 0.0) for x in (-1.0, -0.5, 0.0, 0.5, 1.0)]
    assert top_z == pytest.approx([5 * level] * 5, abs=1e-4)
    # Step depth: riser between step 1 and step 2 sits at -2.4 m (within one 3 cm grid cell).
    z_before = _ray_down(verts, tris, -2.45, 0.0)
    z_after = _ray_down(verts, tris, -2.35, 0.0)
    assert z_after - z_before == pytest.approx(level, abs=1e-4)
    # Peak plateau (step 5 + top) spans -1.5..+1.2 = 2.7 m; top = plateau - step depth = 2.4 m.
    peak = [x for x in np.linspace(-3.0, 3.0, 121) if abs(_ray_down(verts, tris, x, 0.0) - 5 * level) < 1e-4]
    plateau_len = max(peak) - min(peak)
    assert plateau_len == pytest.approx(2.7, abs=0.06)
    top_len = plateau_len - tc.STEP_DEPTH_M
    assert top_len == pytest.approx(tc.TOP_LEN_M, abs=0.06)

    # Box 20 cm: 6 m wide, 1.5 m long, one plateau; 5 rays across the width inside and outside.
    verts, tris = tc.mesh_for_tile("box_20")
    inside = [_ray_down(verts, tris, 0.0, y) for y in (-2.5, -1.25, 0.0, 1.25, 2.5)]
    assert inside == pytest.approx([0.20] * 5, abs=1e-4)
    assert _ray_down(verts, tris, 0.0, 3.1) == pytest.approx(0.0, abs=1e-4)
    assert _ray_down(verts, tris, 0.70, 0.0) == pytest.approx(0.20, abs=1e-4)
    assert _ray_down(verts, tris, 0.85, 0.0) == pytest.approx(0.0, abs=1e-4)

    # Rough grid: 5 grid vertices return the height-field value through the mesh.
    heights = tc.height_field_m("rough_hard")
    verts, tris = tc.mesh_for_tile("rough_hard")
    pts = [(20, 20), (60, 100), (150, 150), (200, 50), (250, 250)]
    for px, py in pts:
        x = px * tc.GRID_SCALE - 4.5
        y = py * tc.GRID_SCALE - 4.5
        assert _ray_down(verts, tris, x, y) == pytest.approx(float(heights[px, py]), abs=1e-4)
