"""Pure-numpy CPU tests for observation layout + first-layer expansion (no torch)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

PKG_DIR = Path(__file__).resolve().parents[1]


def _load(name: str):
    path = PKG_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_layout_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ls = _load("layout_spec")
we = _load("weight_expansion")


def test_v1_layout_dimensions_and_ranges():
    layout = ls.jeplo_v1_layout()
    assert layout.frame_dim == 45
    assert layout.proprio_hist_dim == 450
    assert layout.height_scan_dim == 300
    assert layout.priv_dim == 50
    assert layout.critic_proprio_dim == 45
    assert layout.total_obs_dim == 845
    assert layout.obs_proprio_hist_range == (0, 450)
    assert layout.obs_height_scan_range == (450, 750)
    assert layout.obs_priv_range == (750, 800)
    assert layout.obs_critic_proprio_range == (800, 845)
    assert layout.obs_curr_proprio_range == (0, 45)
    assert layout.teacher_actor_input_dim == 237
    assert layout.critic_input_dim == 845
    assert layout.proprio_history_columns().dim == 450
    assert layout.actor_input_columns().dim == 237
    assert layout.critic_input_columns().dim == 845


def test_arm_aware_layout_dimensions_and_ranges():
    layout = ls.arm_aware_layout()
    assert layout.frame_dim == 62  # 45 + 6 + 6 + 5
    assert layout.proprio_hist_dim == 620
    assert layout.height_scan_dim == 300
    assert layout.priv_dim == 69  # 50 + 17 + 2 arm contact
    assert layout.critic_proprio_dim == 62
    assert layout.total_obs_dim == 1051
    assert layout.obs_proprio_hist_range == (0, 620)
    assert layout.obs_height_scan_range == (620, 920)
    assert layout.obs_priv_range == (920, 989)
    assert layout.obs_critic_proprio_range == (989, 1051)
    assert layout.obs_curr_proprio_range == (0, 62)
    assert layout.teacher_actor_input_dim == 254
    assert layout.student_actor_input_dim == 254
    assert layout.critic_input_dim == 1051
    layout.check_consistency()


def test_layout_from_env_cfg_and_dict():
    class FakeV1Cfg:
        obs_proprio_dim = 45
        num_obs_hist = 10
        obs_proprio_hist_dim = 450
        obs_height_scan_dim = 300
        obs_priv_dim = 50
        obs_critic_proprio_dim = 45

    class FakeV2Cfg(FakeV1Cfg):
        arm_aware = True
        obs_proprio_dim = 62
        obs_proprio_hist_dim = 620
        obs_priv_dim = 69
        obs_critic_proprio_dim = 62

    assert ls.ObservationLayout.from_env_cfg(FakeV1Cfg()).arm_aware is False
    assert ls.ObservationLayout.from_env_cfg(FakeV2Cfg()).to_dict() == ls.arm_aware_layout().to_dict()
    assert ls.ObservationLayout.from_dict({"arm_aware": True, "history_length": 10}).total_obs_dim == 1051
    class BadCfg(FakeV1Cfg):
        obs_priv_dim = 51

    with pytest.raises(ValueError, match="does not match layout"):
        ls.ObservationLayout.from_env_cfg(BadCfg())


def test_column_tags_move_for_flattened_history():
    old = ls.jeplo_v1_layout()
    new = ls.arm_aware_layout()
    old_map = old.proprio_history_columns().index()
    new_map = new.proprio_history_columns().index()
    # old frame f, base column j -> old index f*45+j ; new index f*62+j
    for frame in range(10):
        for j in range(45):
            # recover tag by position
            old_tag = old.proprio_history_columns().columns[frame * 45 + j]
            assert old_map[old_tag] == frame * 45 + j
            assert new_map[old_tag] == frame * 62 + j
        # new arm columns for every frame are tagged separately
        for k in range(17):
            tag = new.proprio_history_columns().columns[frame * 62 + 45 + k]
            assert tag not in old_map


def test_expand_first_layer_actor_mapping_and_zero_new_columns():
    old = ls.jeplo_v1_layout()
    new = ls.arm_aware_layout()
    rng = np.random.default_rng(0)
    old_w = rng.normal(size=(8, 237)).astype(np.float32)
    new_w = we.expand_first_layer(old_w, old.actor_input_columns(), new.actor_input_columns())
    assert new_w.shape == (8, 254)
    assert new_w.dtype == np.float32
    # old current base proprio columns 0..44 stay 0..44
    np.testing.assert_array_equal(new_w[:, :45], old_w[:, :45])
    # old latent columns 45..236 move to 62..253 (47..61 are the new arm columns)
    np.testing.assert_array_equal(new_w[:, 62:], old_w[:, 45:])
    assert np.all(new_w[:, 45:62] == 0.0)


def test_expand_first_layer_critic_hist_priv_and_encoder():
    old = ls.jeplo_v1_layout()
    new = ls.arm_aware_layout()
    rng = np.random.default_rng(1)

    # critic: old 845 -> new 1051; check semantic slot placements
    old_critic_cols = old.critic_input_columns()
    new_critic_cols = new.critic_input_columns()
    old_w = rng.normal(size=(4, 845)).astype(np.float64)
    new_w = we.expand_first_layer(old_w, old_critic_cols, new_critic_cols)
    assert new_w.shape == (4, 1051)
    mapping = we.first_layer_column_map(old_critic_cols, new_critic_cols)
    old_index = old_critic_cols.index()
    new_index = new_critic_cols.index()
    # height scan columns sit last in the critic input and keep their tags/relative order
    for i in range(300):
        tag = old_critic_cols.columns[545 + i]
        assert mapping[545 + i] == new_index[tag] == 751 + i
        np.testing.assert_array_equal(new_w[:, 751 + i], old_w[:, 545 + i])
    # first base history column, first privileged base column, first critic-proprio base column
    assert old_index[old_critic_cols.columns[0]] == 0
    assert new_index[old_critic_cols.columns[0]] == 0
    assert new_index[old_critic_cols.columns[450]] == 620
    assert new_index[old_critic_cols.columns[500]] == 689
    # new arm columns are zero (62-45 per frame etc.)
    matched_new = set(mapping.values())
    zero_cols = [i for i in range(1051) if i not in matched_new]
    assert len(zero_cols) == 17 * 10 + 17 + 2 + 17  # hist + priv arm + priv arm contact + critic proprio
    assert np.all(new_w[:, zero_cols] == 0.0)

    # proprio history encoder 450 -> 620
    old_h_w = rng.normal(size=(5, 450)).astype(np.float32)
    new_h_w = we.expand_first_layer(
        old_h_w, old.proprio_encoder_input_columns(), new.proprio_encoder_input_columns()
    )
    assert new_h_w.shape == (5, 620)
    for frame in range(10):
        np.testing.assert_array_equal(
            new_h_w[:, frame * 62 : frame * 62 + 45],
            old_h_w[:, frame * 45 : frame * 45 + 45],
        )
        assert np.all(new_h_w[:, frame * 62 + 45 : frame * 62 + 62] == 0.0)

    # priv encoder 50 -> 69
    old_p_w = rng.normal(size=(5, 50)).astype(np.float32)
    new_p_w = we.expand_first_layer(
        old_p_w, old.priv_encoder_input_columns(), new.priv_encoder_input_columns()
    )
    assert new_p_w.shape == (5, 69)
    np.testing.assert_array_equal(new_p_w[:, :50], old_p_w)
    assert np.all(new_p_w[:, 50:] == 0.0)

    # height encoder input is unchanged (300 -> 300)
    old_height = rng.normal(size=(3, 300)).astype(np.float32)
    new_height = we.expand_first_layer(
        old_height, old.height_map_encoder_input_columns(), new.height_map_encoder_input_columns()
    )
    np.testing.assert_array_equal(new_height, old_height)


def _numpy_linear_ordered(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """float32 linear layer summing input columns in explicit left-to-right order.

    Explicit accumulation makes "bit-identical" meaningful: inserting exact-zero terms between
    non-zero terms does not change any partial sum (addition of 0.0 is exact in IEEE-754).
    """
    x = np.asarray(x, dtype=np.float32)
    weight = np.asarray(weight, dtype=np.float32)
    bias = np.asarray(bias, dtype=np.float32)
    out = np.zeros(x.shape[:-1] + (weight.shape[0],), dtype=np.float32)
    for j in range(x.shape[-1]):
        out = out + x[..., j : j + 1] * weight[:, j]
    return out + bias


def _relu(x):
    return np.maximum(x, 0.0)


def _numpy_mlp(x, layers):
    y = x
    for i, (w, b) in enumerate(layers):
        y = _numpy_linear_ordered(y, w, b)
        if i != len(layers) - 1:
            y = np.tanh(y)  # arbitrary fixed non-linearity
    return y


def _embed_old_input_in_new(old_x, old_layout, new_layout):
    old_cols = old_layout.columns
    new_index = {tag: i for i, tag in enumerate(new_layout.columns)}
    new_x = np.zeros((old_x.shape[0], new_layout.dim), dtype=old_x.dtype)
    for j, tag in enumerate(old_cols):
        new_x[:, new_index[tag]] = old_x[:, j]
    return new_x


def test_numpy_mlp_forward_bit_identical_on_old_layout_inputs():
    old = ls.jeplo_v1_layout()
    new = ls.arm_aware_layout()
    rng = np.random.default_rng(42)
    cases = [
        ("actor", old.actor_input_columns(), new.actor_input_columns(), 237, 254),
        ("critic", old.critic_input_columns(), new.critic_input_columns(), 845, 1051),
        (
            "proprio_encoder",
            old.proprio_encoder_input_columns(),
            new.proprio_encoder_input_columns(),
            450,
            620,
        ),
        ("priv_encoder", old.priv_encoder_input_columns(), new.priv_encoder_input_columns(), 50, 69),
    ]
    for name, old_cols, new_cols, old_dim, new_dim in cases:
        batch = 7
        old_x = rng.normal(size=(batch, old_dim)).astype(np.float32)
        new_x = _embed_old_input_in_new(old_x, old_cols, new_cols)
        assert new_x.shape == (batch, new_dim)

        # two-layer numpy MLP: first layer expanded, second layer unchanged
        old_layers = [
            (rng.normal(size=(11, old_dim)).astype(np.float32), rng.normal(size=(11,)).astype(np.float32)),
            (rng.normal(size=(3, 11)).astype(np.float32), rng.normal(size=(3,)).astype(np.float32)),
        ]
        new_first = we.expand_first_layer(old_layers[0][0], old_cols, new_cols)
        new_layers = [(new_first, old_layers[0][1]), old_layers[1]]
        expected = _numpy_mlp(old_x, old_layers)
        actual = _numpy_mlp(new_x, new_layers)
        assert np.array_equal(expected, actual), f"{name}: outputs differ (left/right old/new)"
        # self-check that the comparison is sensitive to an actual perturbation
        perturbed = new_layers[1][0].copy()
        perturbed[0, 0] += np.float32(1.0)
        changed = _numpy_mlp(new_x, [new_layers[0], (perturbed, new_layers[1][1])])
        assert not np.array_equal(expected, changed)


def test_new_arm_columns_are_inert_at_init_but_wired_after_update():
    old = ls.jeplo_v1_layout()
    new = ls.arm_aware_layout()
    rng = np.random.default_rng(7)
    old_w = rng.normal(size=(6, 237)).astype(np.float32)
    new_w = we.expand_first_layer(old_w, old.actor_input_columns(), new.actor_input_columns())
    old_x = rng.normal(size=(4, 237)).astype(np.float32)
    new_x = _embed_old_input_in_new(old_x, old.actor_input_columns(), new.actor_input_columns())

    # arm values nonzero in the new input still produce the same output because weight cols are zero
    new_x_arm = new_x.copy()
    new_x_arm[:, 45:62] = 99.0
    bias = np.zeros((6,), dtype=np.float32)
    np.testing.assert_array_equal(
        _numpy_linear_ordered(old_x, old_w, bias),
        _numpy_linear_ordered(new_x_arm, new_w, bias),
    )
    # after one gradient step updates a new column, the arm block becomes active
    updated = new_w.copy()
    updated[:, 45] = 1.0
    assert not np.array_equal(
        _numpy_linear_ordered(new_x, new_w, bias),
        _numpy_linear_ordered(new_x_arm, updated, bias),
    )


def test_expand_first_layer_validation_errors():
    old = ls.jeplo_v1_layout()
    new = ls.arm_aware_layout()
    with pytest.raises(ValueError, match="2-D matrix"):
        we.expand_first_layer(np.zeros(237), old.actor_input_columns(), new.actor_input_columns())
    with pytest.raises(ValueError, match="columns"):
        we.expand_first_layer(np.zeros((3, 236)), old.actor_input_columns(), new.actor_input_columns())
    with pytest.raises(ValueError, match="absent"):
        we.expand_first_layer(np.zeros((3, 2)), ["a", "b"], ["b", "c"])
    with pytest.raises(ValueError, match="duplicate"):
        we.expand_first_layer(np.zeros((3, 1)), ["a"], ["b", "b"])


def test_arm_aware_expansion_specs_and_remap_state_dict():
    old = ls.jeplo_v1_layout()
    new = ls.arm_aware_layout()
    specs = we.arm_aware_expansion_specs(old, new)
    assert set(specs) == {
        "actor.0.weight",
        "critic.0.weight",
        "proprio_hist_encoder.0.weight",
        "priv_encoder.0.weight",
        "student_encoder.proprio_encoder.0.weight",
        "prop_hist_encoder.0.weight",
    }
    rng = np.random.default_rng(3)
    old_shapes = {
        "actor.0.weight": (4, 237),
        "actor.0.bias": (4,),
        "critic.0.weight": (3, 845),
        "proprio_hist_encoder.0.weight": (5, 450),
        "priv_encoder.0.weight": (5, 50),
        "student_encoder.proprio_encoder.0.weight": (6, 450),
        "prop_hist_encoder.0.weight": (7, 450),
        "depth_encoder.patch_embed.weight": (8, 2, 4, 8),
    }
    state = {k: rng.normal(size=v).astype(np.float32) for k, v in old_shapes.items()}
    remapped, expanded = we.remap_state_dict_arrays(state, specs)
    assert set(expanded) == set(specs)
    assert remapped["actor.0.weight"].shape == (4, 254)
    assert remapped["critic.0.weight"].shape == (3, 1051)
    assert remapped["proprio_hist_encoder.0.weight"].shape == (5, 620)
    assert remapped["priv_encoder.0.weight"].shape == (5, 69)
    assert remapped["student_encoder.proprio_encoder.0.weight"].shape == (6, 620)
    assert remapped["prop_hist_encoder.0.weight"].shape == (7, 620)
    np.testing.assert_array_equal(remapped["actor.0.bias"], state["actor.0.bias"])
    np.testing.assert_array_equal(
        remapped["depth_encoder.patch_embed.weight"], state["depth_encoder.patch_embed.weight"]
    )
    # input state dict is not mutated
    assert state["actor.0.weight"].shape == (4, 237)
    with pytest.raises(KeyError, match="missing"):
        we.remap_state_dict_arrays({"actor.0.bias": state["actor.0.bias"]}, specs)


def test_pure_layout_modules_do_not_import_torch():
    # Run in a fresh interpreter: a pytest session that also collects torch-dependent tests has
    # already imported torch during collection, so checking sys.modules of this process is
    # order-dependent. Load the two pure modules by path in a subprocess and assert torch stays
    # unimported there.
    import subprocess

    script = (
        "import importlib.util, sys\n"
        "for name in ('layout_spec', 'weight_expansion'):\n"
        "    path = sys.argv[1] + '/' + name + '.py'\n"
        "    spec = importlib.util.spec_from_file_location('_pure_' + name, path)\n"
        "    mod = importlib.util.module_from_spec(spec)\n"
        "    sys.modules[spec.name] = mod\n"
        "    spec.loader.exec_module(mod)\n"
        "assert 'torch' not in sys.modules, 'pure layout module imported torch'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script, str(PKG_DIR)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
