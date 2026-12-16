# This file is part of the JEPLO port.
# Copyright (c) 2026 Qihao Yuan (GPL-3.0 repository; see third_party/jeplo/LICENSE)
#
# GPL-3.0 derived, optional plugin; core never imports it.
"""JEPLO JepaEstimatorSensorSS port (SmallViT + GRU predictor + lejepa SIGReg).

UNTESTED IN SIMULATOR / UNTESTED WITHOUT TORCH.

State-dict keys are identical to JEPLO's estimator state dict:
``depth_encoder.{patch_embed,cls_token,cls_pos_embed,blocks.*,norm,head}.*``,
``prop_hist_encoder.{0,2,4}.*``, ``action_hist_encoder.{0,2,4}.*``, ``pred_gru.*``,
``latent_predictor.{0,2,4}.*``, ``prop_latent_predictor.{0,2,4}.*`` and the lejepa buffers
``sigreg_loss.global_step``, ``sigreg_loss.univariate_test.{t,phi,weights}``.

``lejepa`` is imported lazily from the box environment (dependency declared in the box setup,
not vendored — see rl/README_box.md and docs/jeplo_lab3_port/breakage_rl.md). Its LICENSE file
is CC BY-NC 4.0 while its pyproject says MIT; conflict recorded there.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn, optim


def _import_lejepa():
    try:
        import lejepa
    except Exception as exc:
        raise ImportError(
            "The JEPLO sensor estimator needs the `lejepa` package (and scipy because lejepa's "
            "univariate/__init__ imports scipy.stats via moments.py). Install it from the JEPLO "
            "checkout in the box setup; see policy/locomotion/plugins/jeplo_lab3/rl/README_box.md."
        ) from exc
    return lejepa


def build_2d_sincos_position_embedding(grid_h: int, grid_w: int, embed_dim: int) -> torch.Tensor:
    """Standard 2D sin-cos positional embedding (as in MoCo-v3 / MAE); returns (H*W, D)."""
    assert embed_dim % 4 == 0, "embed_dim must be divisible by 4 for 2D sin-cos pos embed"
    grid_y, grid_x = torch.meshgrid(
        torch.arange(grid_h, dtype=torch.float32),
        torch.arange(grid_w, dtype=torch.float32),
        indexing="ij",
    )
    pos_dim = embed_dim // 4
    omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
    omega = 1.0 / (10000**omega)

    out_x = torch.einsum("m,d->md", grid_x.flatten(), omega)
    out_y = torch.einsum("m,d->md", grid_y.flatten(), omega)
    return torch.cat([torch.sin(out_x), torch.cos(out_x), torch.sin(out_y), torch.cos(out_y)], dim=1)


class _ViTBlock(nn.Module):
    """Pre-norm transformer block with QK-norm and GELU MLP."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 2.0):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.norm1 = nn.LayerNorm(embed_dim)
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=True)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=True)

        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x


class SmallViT(nn.Module):
    """Small Vision Transformer for the 32x64 padded depth image."""

    def __init__(
        self,
        in_channels: int,
        img_size: tuple,
        patch_size: tuple,
        embed_dim: int = 192,
        depth: int = 4,
        num_heads: int = 3,
        mlp_ratio: float = 2.0,
        out_dim: int = 128,
    ):
        super().__init__()
        H, W = img_size
        pH, pW = patch_size
        assert H % pH == 0 and W % pW == 0, "img_size must be divisible by patch_size"
        self.grid_h = H // pH
        self.grid_w = W // pW
        self.num_tokens = self.grid_h * self.grid_w

        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.cls_pos_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_pos_embed, std=0.02)

        pos_embed = build_2d_sincos_position_embedding(self.grid_h, self.grid_w, embed_dim)
        self.register_buffer("pos_embed", pos_embed.unsqueeze(0), persistent=False)

        self.blocks = nn.ModuleList([_ViTBlock(embed_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, out_dim),
            nn.BatchNorm1d(out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)
        x = x + self.pos_embed
        cls_tokens = (self.cls_token + self.cls_pos_embed).expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        x = x[:, 0]
        return self.head(x)


class JepaEstimatorSensorSS(nn.Module):
    """SS as in Self-Supervised (JEPLO sensor estimator)."""

    depth_latent_dim = 64
    prop_hist_latent_dim = 32
    action_hist_latent_dim = 32
    latent_pred_hidden_dim = 512

    raw_depth_shape = (25, 60)
    depth_shape = (32, 64)

    def __init__(
        self,
        temporal_steps,
        num_one_step_obs,
        prop_hist_dim,
        num_depth_channels,
        action_hist_dim,
        activation="elu",
        max_grad_norm=10.0,
        learning_rate=5.0e-4,
        sigreg_num_slices=512,
        sigreg_coef=0.1,
        **kwargs,
    ):
        if kwargs:
            print(
                "JepaEstimatorSensor.__init__ got unexpected arguments, which will be ignored: "
                + str(list(kwargs.keys()))
            )
        super().__init__()
        from rsl_rl.utils import resolve_nn_activation

        activation_mod = resolve_nn_activation(activation)

        self.temporal_steps = temporal_steps
        self.num_one_step_obs = num_one_step_obs
        self.prop_hist_dim = prop_hist_dim
        self.num_depth_channels = num_depth_channels
        self.action_hist_dim = action_hist_dim
        self.max_grad_norm = max_grad_norm
        self.sigreg_coef = float(sigreg_coef)

        self.depth_encoder = SmallViT(
            in_channels=self.num_depth_channels,
            img_size=self.depth_shape,
            patch_size=(4, 8),
            embed_dim=128,
            depth=6,
            num_heads=4,
            mlp_ratio=2.0,
            out_dim=self.depth_latent_dim,
        )

        self.prop_hist_encoder = nn.Sequential(
            nn.Linear(self.prop_hist_dim, 512),
            activation_mod,
            nn.Linear(512, 256),
            activation_mod,
            nn.Linear(256, self.prop_hist_latent_dim),
        )

        self.action_hist_encoder = nn.Sequential(
            nn.Linear(self.action_hist_dim, 256),
            activation_mod,
            nn.Linear(256, 128),
            activation_mod,
            nn.Linear(128, self.action_hist_latent_dim),
        )

        self.pred_gru = nn.GRUCell(
            input_size=self.depth_latent_dim + self.prop_hist_latent_dim,
            hidden_size=self.latent_pred_hidden_dim,
        )

        predictor_input_dim = self.latent_pred_hidden_dim + self.action_hist_latent_dim
        self.latent_predictor = nn.Sequential(
            nn.Linear(predictor_input_dim, 512),
            activation_mod,
            nn.Linear(512, 256),
            activation_mod,
            nn.Linear(256, self.depth_latent_dim),
        )

        self.prop_latent_predictor = nn.Sequential(
            nn.Linear(predictor_input_dim, 512),
            activation_mod,
            nn.Linear(512, 256),
            activation_mod,
            nn.Linear(256, self.prop_hist_latent_dim),
        )

        # lejepa SIGReg loss (imported dependency, not copied; box setup must install it + scipy).
        lejepa = _import_lejepa()
        univariate_test = lejepa.univariate.EppsPulley()
        self.sigreg_loss = lejepa.multivariate.SlicingUnivariateTest(
            univariate_test=univariate_test, num_slices=int(sigreg_num_slices)
        )

        self.learning_rate = float(learning_rate)
        self.optimizer = optim.Adam(self.parameters(), lr=self.learning_rate)

        print("__init__ of JepaEstimatorSensorSS:")
        print(self)

    def get_feature_dim(self):
        return self.latent_pred_hidden_dim

    def get_hidden_dim(self):
        return self.latent_pred_hidden_dim

    def pad_depth(self, depth):
        pad_h = self.depth_shape[0] - self.raw_depth_shape[0]
        pad_w = self.depth_shape[1] - self.raw_depth_shape[1]
        return F.pad(depth, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2))

    def get_depth_shape(self):
        return (self.num_depth_channels,) + self.raw_depth_shape

    def forward(self, prop_hist: torch.Tensor, depth_stack: torch.Tensor, hidden: torch.Tensor):
        """Returns (feature, hidden): both are ``pred_hidden.detach()`` as in JEPLO."""
        prop_hist_latent = self.prop_hist_encoder(prop_hist)
        depth_stack = self.pad_depth(depth_stack)
        depth_latent = self.depth_encoder(depth_stack)
        latent = torch.cat([prop_hist_latent, depth_latent], dim=-1)
        pred_hidden = self.pred_gru(latent, hidden)
        return pred_hidden.detach(), pred_hidden.detach()

    def update(self, batch_data, lr=None):
        """Run one estimator optimizer step on a time-major batch dict (T, B, ...)."""
        prop_hists: torch.Tensor = batch_data["prop_hist"].detach()
        depth_stacks: torch.Tensor = batch_data["depth_stack"].detach()
        action_hists: torch.Tensor = batch_data["action_hist"].detach()
        hidden_states: torch.Tensor = batch_data["hidden_states"].detach()
        dones: torch.Tensor = batch_data["dones"].detach()

        pred_hiddens = hidden_states

        prop_hist_latents = self.prop_hist_encoder(prop_hists)
        T, B, _, _, _ = depth_stacks.shape
        depth_stacks = depth_stacks.flatten(0, 1)
        depth_stacks = self.pad_depth(depth_stacks)
        depth_latents = self.depth_encoder(depth_stacks)
        depth_latents = torch.unflatten(depth_latents, 0, (T, B))
        action_hist_latents = self.action_hist_encoder(action_hists)

        total_latent_pred_loss = torch.zeros((), dtype=depth_latents.dtype, device=depth_latents.device)
        total_prop_latent_pred_loss = torch.zeros((), dtype=depth_latents.dtype, device=depth_latents.device)
        pred_hidden = pred_hiddens[0]
        num_prediction_terms = 0

        for t in range(T - 1):
            if t > 0:
                reset_mask = dones[t - 1].squeeze(-1).bool()
                if reset_mask.any():
                    pred_hidden = torch.where(reset_mask.unsqueeze(-1), pred_hiddens[t], pred_hidden)

            latent = torch.cat([prop_hist_latents[t], depth_latents[t]], dim=-1)
            pred_hidden = self.pred_gru(latent, pred_hidden)
            predictor_input = torch.cat([pred_hidden, action_hist_latents[t]], dim=-1)
            predicted_next_latent = self.latent_predictor(predictor_input)
            predicted_next_prop_latent = self.prop_latent_predictor(predictor_input)

            valid_mask = ~dones[t].squeeze(-1).bool()
            if valid_mask.any():
                total_latent_pred_loss = total_latent_pred_loss + F.mse_loss(
                    predicted_next_latent[valid_mask], depth_latents[t + 1][valid_mask]
                )
                total_prop_latent_pred_loss = total_prop_latent_pred_loss + F.mse_loss(
                    predicted_next_prop_latent[valid_mask], prop_hist_latents[t + 1][valid_mask]
                )
                num_prediction_terms += 1

        denom = max(num_prediction_terms, 1)
        total_latent_pred_loss = total_latent_pred_loss / denom
        total_prop_latent_pred_loss = total_prop_latent_pred_loss / denom
        sigreg_loss = self.sigreg_loss(depth_latents)
        prop_sigreg_loss = self.sigreg_loss(prop_hist_latents)

        total_loss = (
            total_latent_pred_loss
            + total_prop_latent_pred_loss
            + self.sigreg_coef * sigreg_loss
            + self.sigreg_coef * prop_sigreg_loss
        )

        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
        self.optimizer.step()

        return {
            "latent_pred_loss": total_latent_pred_loss.item(),
            "prop_latent_pred_loss": total_prop_latent_pred_loss.item(),
            "sigreg_loss": sigreg_loss.item(),
            "prop_sigreg_loss": prop_sigreg_loss.item(),
            "total_loss": total_loss.item(),
        }

    @staticmethod
    def vicreg_loss(z):
        z = z.reshape(-1, z.shape[-1])
        std = z.std(dim=0)
        var_loss = torch.relu(1.0 - std).mean()
        z_centered = z - z.mean(dim=0)
        cov = (z_centered.T @ z_centered) / (z.shape[0] - 1)
        off_diag = cov - torch.diag(cov.diag())
        cov_loss = off_diag.pow(2).mean()
        return var_loss + cov_loss


# Kept for compatibility with any external helper importing the name.
def get_activation(act_name):
    from rsl_rl.utils import resolve_nn_activation

    return resolve_nn_activation(act_name)


__all__ = ["JepaEstimatorSensorSS", "SmallViT", "build_2d_sincos_position_embedding", "get_activation"]
