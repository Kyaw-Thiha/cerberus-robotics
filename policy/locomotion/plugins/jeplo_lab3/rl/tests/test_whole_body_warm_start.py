"""Warm start of the whole-body policy from the real v2.1 checkpoint (CPU torch).

Skips when CERBERUS_V21_CKPT is unset. The estimator needs a lejepa stub on CPU hosts without
lejepa; rsl_rl is stubbed the same way the other CPU torch tests do.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch import nn


def _install_stubs():
    if "rsl_rl" not in sys.modules and importlib.util.find_spec("rsl_rl") is None:
        rsl = types.ModuleType("rsl_rl")
        utils = types.ModuleType("rsl_rl.utils")
        utils.resolve_nn_activation = lambda name: {"elu": nn.ELU, "relu": nn.ReLU, "silu": nn.SiLU}[name.lower()]()
        utils.resolve_optimizer = lambda name: torch.optim.Adam
        utils.reduce_gradients_in_buckets = lambda *args, **kwargs: None
        env_mod = types.ModuleType("rsl_rl.env")
        env_mod.VecEnv = type("VecEnv", (), {})
        runners = types.ModuleType("rsl_rl.runners")

        class OnPolicyRunner:
            @staticmethod
            def _configure_multi_gpu(runner_obj):
                runner_obj.is_distributed = False
                runner_obj.gpu_world_size = 1
                runner_obj.gpu_global_rank = 0

        runners.OnPolicyRunner = OnPolicyRunner
        logger_mod = types.ModuleType("rsl_rl.utils.logger")
        logger_mod.Logger = type("Logger", (), {})
        rsl.utils = utils
        rsl.env = env_mod
        rsl.runners = runners
        sys.modules.update(
            {
                "rsl_rl": rsl,
                "rsl_rl.utils": utils,
                "rsl_rl.env": env_mod,
                "rsl_rl.runners": runners,
                "rsl_rl.utils.logger": logger_mod,
            }
        )
    if "lejepa" not in sys.modules and importlib.util.find_spec("lejepa") is None:
        lej = types.ModuleType("lejepa")
        univ = types.ModuleType("lejepa.univariate")

        class EppsPulley(nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.register_buffer("t", torch.zeros(17))
                self.register_buffer("phi", torch.zeros(17))
                self.register_buffer("weights", torch.zeros(17))

        univ.EppsPulley = EppsPulley
        mult = types.ModuleType("lejepa.multivariate")

        class SlicingUnivariateTest(nn.Module):
            def __init__(self, univariate_test=None, num_slices=512, **kwargs):
                super().__init__()
                self.univariate_test = univariate_test if univariate_test is not None else EppsPulley()
                self.register_buffer("global_step", torch.tensor(0.0))

            def forward(self, x):
                return torch.zeros((), device=x.device)

        mult.SlicingUnivariateTest = SlicingUnivariateTest
        lej.univariate = univ
        lej.multivariate = mult
        sys.modules.update(
            {"lejepa": lej, "lejepa.univariate": univ, "lejepa.multivariate": mult}
        )


_install_stubs()

from policy.locomotion.jeplo_layout.layout_spec import arm_aware_layout
from policy.locomotion.jeplo_layout.whole_body_layout import (
    joint_body_layout,
)
from policy.locomotion.plugins.jeplo_lab3.rl import checkpoint_io
from policy.locomotion.plugins.jeplo_lab3.rl.actor_critic_teacher_cts import (
    ActorCriticTeacherCTS,
)
from policy.locomotion.plugins.jeplo_lab3.rl.whole_body_policy import (
    WholeBodyActorCritic,
)
from policy.locomotion.plugins.jeplo_lab3.rl.whole_body_warm_start import (
    INIT_FILENAME,
    REPORT_FILENAME,
    save_init,
    warm_start_from_checkpoint,
)

TOLERANCE = 1e-6


def _checkpoint_path() -> Path:
    value = os.environ.get("CERBERUS_V21_CKPT")
    if not value:
        pytest.skip("CERBERUS_V21_CKPT is not set")
    path = Path(value)
    if not path.is_file():
        pytest.skip(f"v2.1 checkpoint not found at {path}")
    return path


def _embed_v21_obs_in_whole_body(obs_old: torch.Tensor) -> torch.Tensor:
    """Place a v2.1 1051-D observation into the 1236-D whole-body layout with hand columns zero."""
    hist_old = obs_old[..., :620].reshape(*obs_old.shape[:-1], 10, 62)
    hist_new = torch.cat([hist_old, torch.zeros(*hist_old.shape[:-1], 15)], dim=-1).reshape(
        *obs_old.shape[:-1], 770
    )
    height = obs_old[..., 620:920]
    priv = obs_old[..., 920:989]
    priv_new = torch.cat([priv, torch.zeros(*priv.shape[:-1], 20)], dim=-1)
    critic_old = obs_old[..., 989:1051]
    critic_new = torch.cat([critic_old, torch.zeros(*critic_old.shape[:-1], 15)], dim=-1)
    return torch.cat([hist_new, height, priv_new, critic_new], dim=-1)


def test_real_v21_warm_start_actor_means_match_teacher_and_student():
    path = _checkpoint_path()
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    policy_sd = checkpoint_io.extract_policy_state_dict(loaded)
    old_layout = arm_aware_layout()
    new_layout = joint_body_layout()
    assert int(policy_sd["actor.0.weight"].shape[1]) == old_layout.teacher_actor_input_dim

    old_policy = ActorCriticTeacherCTS(
        num_actions=12,
        layout=old_layout,
        jepa_feature_dim=512,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        init_noise_std=1.0,
    )
    old_policy.load_state_dict(policy_sd, strict=True)
    old_policy.eval()

    result = warm_start_from_checkpoint(path)
    policy_report = result["report"]["policy"]
    for key, entry in policy_report.items():
        assert entry["status"] in ("copied", "expanded", "fresh"), (key, entry)
    assert policy_report["actor.0.weight"]["status"] == "expanded"
    assert policy_report["critic.0.weight"]["status"] == "fresh"
    assert policy_report["std"]["status"] == "expanded"

    new_policy = WholeBodyActorCritic(
        layout=new_layout,
        actor_hidden_dims=(512, 256, 128),
        critic_trunk_dims=(512, 256),
        critic_branch_dims=(128,),
        init_noise_std=1.0,
    )
    new_policy.load_state_dict(result["policy_state_dict"], strict=True)
    new_policy.eval()

    gen = torch.Generator().manual_seed(1234)
    obs_old = torch.randn(256, old_layout.total_obs_dim, generator=gen) * 0.5
    obs_new = _embed_v21_obs_in_whole_body(obs_old)
    high_feat = torch.randn(256, 512, generator=gen) * 0.5

    with torch.inference_mode():
        old_teacher_mean = old_policy.act_inference(obs_old)
        new_teacher_mean = new_policy.act_inference(obs_new)
        old_student_mean = old_policy.act_inference_student(obs_old, high_feat)
        new_student_mean = new_policy.act_inference_student(obs_new, high_feat)

    # Float32 matmul reduction order changes with the wider first layers (zeros interspersed);
    # compare in float64 so the warm-start equality itself is checked to <= 1e-6.
    old_double = ActorCriticTeacherCTS(
        num_actions=12,
        layout=old_layout,
        jepa_feature_dim=512,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        init_noise_std=1.0,
    ).double()
    old_double.load_state_dict({key: value.double() for key, value in policy_sd.items()})
    old_double.eval()
    new_double = WholeBodyActorCritic(
        layout=new_layout,
        actor_hidden_dims=(512, 256, 128),
        critic_trunk_dims=(512, 256),
        critic_branch_dims=(128,),
        init_noise_std=1.0,
    ).double()
    new_double.load_state_dict({key: value.double() for key, value in result["policy_state_dict"].items()})
    new_double.eval()
    with torch.inference_mode():
        old_teacher_d = old_double.act_inference(obs_old.double())
        new_teacher_d = new_double.act_inference(obs_new.double())
        old_student_d = old_double.act_inference_student(obs_old.double(), high_feat.double())
        new_student_d = new_double.act_inference_student(obs_new.double(), high_feat.double())
    teacher_diff = (new_teacher_d[:, :12] - old_teacher_d).abs().max().item()
    student_diff = (new_student_d[:, :12] - old_student_d).abs().max().item()
    assert teacher_diff <= TOLERANCE, teacher_diff
    assert student_diff <= TOLERANCE, student_diff
    # float32 reduction-order noise only (observed ~8.3e-6 on outputs of magnitude ~13)
    assert (new_teacher_mean[:, :12] - old_teacher_mean).abs().max().item() <= 1e-4
    assert new_teacher_mean.shape == (256, 18)


def test_real_v21_warm_start_report_and_save_init(tmp_path):
    path = _checkpoint_path()
    out = save_init(tmp_path, path)
    assert Path(out["init_path"]).name == INIT_FILENAME
    assert Path(out["report_path"]).name == REPORT_FILENAME
    report = json.loads(Path(out["report_path"]).read_text(encoding="utf-8"))
    loaded_init = torch.load(out["init_path"], map_location="cpu", weights_only=False)
    policy_sd = loaded_init["model_state_dict"]
    assert policy_sd["actor.0.weight"].shape == (512, 269)
    assert policy_sd["critic.0.weight"].shape == (512, 1236)
    assert policy_sd["std"].shape == (18,)
    assert torch.all(policy_sd["std"][12:] == 0.5)
    assert "actor.6.weight" in report["policy"]
    # estimator copied unchanged from v2.1
    original = checkpoint_io.extract_estimator_state_dict(
        torch.load(path, map_location="cpu", weights_only=False)
    )
    for key, value in original.items():
        assert report["estimator"][key]["status"] == "copied"
        assert torch.equal(loaded_init["estimator_state_dict"][key].cpu(), value.cpu()), key
