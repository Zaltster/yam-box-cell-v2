"""V2 Deep RL Manipulation Policies (PyTorch CNN+MLP Hybrid Actor-Critic PPO + Surface Selector).

Replaces V1's broken stateless 1-step regression+tiny-residual with:
  1. SurfaceSelectorNet: RGB-D heightmap + geometry classifier predicting which segmented inside-carton
     candidate is a top cover to unpack vs the main product to inspect (zero ground-truth leaks).
  2. GraspManipPolicyV2: 2D CNN heightmap encoder + MLP geometry/clearance/force encoder with:
     - Valid-masked 5-mode discrete grasp strategy head (single_v, single_u, single_rim, dual_u, dual_v)
     - 8-D continuous object-frame grasp, clearance, force & motion parameter head with learnable log_std
     - 3-D post-pickup closed-loop force-adaptation head (adapts hold force & placement from tactile weight)
     - Dedicated State-Value Critic V(s) for proper GAE + clipped PPO updates.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal


VEC_DIM = 34
FORCE_DIM = 14
N_MODES = 5      # 0:SINGLE_V, 1:SINGLE_U, 2:SINGLE_RIM, 3:DUAL_U, 4:DUAL_V
CONT_DIM = 8     # [du, dv, z_frac, dyaw, f_clamp, jaw_pad, lift_extra, pitch_delta (-0.18..+0.18 rad)]
ADAPT_DIM = 3    # [df_hold, lift_trim, place_dz]

# Physical bounds for continuous grasp parameters (maps tanh [-1, 1] -> [lo, hi])
CONT_LOW = torch.tensor([-0.028, -0.028, 0.22, -0.32,  8.0, 0.006, 0.00, -0.18], dtype=torch.float32)
CONT_HIGH = torch.tensor([+0.028, +0.028, 0.88, +0.32, 34.0, 0.028, 0.08, +0.18], dtype=torch.float32)

ADAPT_LOW = torch.tensor([-4.0, -0.025, -0.015], dtype=torch.float32)
ADAPT_HIGH = torch.tensor([+10.0, +0.035, +0.015], dtype=torch.float32)


def _ortho_init(module, gain=math.sqrt(2.0)):
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class HeightmapEncoder(nn.Module):
    """Lightweight 2D CNN encoding 3x32x32 object-centric 3D heightmap -> 128-D embedding."""
    def __init__(self, in_ch=3, out_dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 24, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(inplace=True),
        )
        self.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))

    def forward(self, x):
        return self.conv(x)


class SurfaceSelectorNet(nn.Module):
    """Per-candidate RGB-D + geometry network classifying:
      0 = background / side packing (do not move)
      1 = top cover / accessory (unpack to staging pad before inspection)
      2 = main product (lift, turn, inspect, return)
    """
    def __init__(self, vec_dim=VEC_DIM):
        super().__init__()
        self.cnn = HeightmapEncoder(3, 96)
        self.mlp = nn.Sequential(
            nn.Linear(vec_dim, 96),
            nn.LayerNorm(96),
            nn.SiLU(inplace=True),
            nn.Linear(96, 96),
            nn.LayerNorm(96),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.10),
            nn.Linear(128, 3),
        )
        self.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))
        _ortho_init(self.head[-1], gain=0.1)

    def forward(self, hmap, vec):
        h = torch.cat([self.cnn(hmap), self.mlp(vec)], dim=-1)
        return self.head(h)


class GraspManipPolicyV2(nn.Module):
    """Hybrid Discrete+Continuous 2-Stage Actor-Critic Policy for Closed-Loop Carton Manipulation."""
    def __init__(self, vec_dim=VEC_DIM, force_dim=FORCE_DIM, n_modes=N_MODES, cont_dim=CONT_DIM, adapt_dim=ADAPT_DIM):
        super().__init__()
        self.n_modes = n_modes
        self.cont_dim = cont_dim
        self.adapt_dim = adapt_dim

        # Stage-0 Encoder (vision + geometry + clearances)
        self.hmap_enc = HeightmapEncoder(3, 128)
        self.vec_enc = nn.Sequential(
            nn.Linear(vec_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
        )
        self.trunk = nn.Sequential(
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 192),
            nn.LayerNorm(192),
            nn.SiLU(inplace=True),
        )
        # Stage-0 Actor Heads
        self.mode_head = nn.Linear(192, n_modes)
        self.cont_mean = nn.Linear(192 + n_modes, cont_dim)
        # Meaningful exploration std (~0.35 in normalized [-1, 1] space)
        self.cont_log_std = nn.Parameter(torch.full((cont_dim,), -1.05))

        # Stage-0 State-Value Critic V0(s)
        self.critic0 = nn.Sequential(
            nn.Linear(256, 192),
            nn.LayerNorm(192),
            nn.SiLU(inplace=True),
            nn.Linear(192, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

        # Stage-1 Post-Pickup Tactile Adaptation Head (runs after real 3D wrist weight/force sensing)
        self.adapt_enc = nn.Sequential(
            nn.Linear(192 + n_modes + cont_dim + force_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 96),
            nn.LayerNorm(96),
            nn.SiLU(inplace=True),
        )
        self.adapt_mean = nn.Linear(96, adapt_dim)
        self.adapt_log_std = nn.Parameter(torch.full((adapt_dim,), -1.20))
        self.critic1 = nn.Sequential(
            nn.Linear(96, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

        self.register_buffer("cont_low", CONT_LOW.clone())
        self.register_buffer("cont_high", CONT_HIGH.clone())
        self.register_load_state_dict_pre_hook(self._upgrade_clamp_bound)
        self.register_buffer("adapt_low", ADAPT_LOW.clone())
        self.register_buffer("adapt_high", ADAPT_HIGH.clone())

        self.apply(lambda m: _ortho_init(m, gain=math.sqrt(2.0)))
        _ortho_init(self.mode_head, gain=0.05)
        _ortho_init(self.cont_mean, gain=0.05)
        _ortho_init(self.adapt_mean, gain=0.05)
        _ortho_init(self.critic0[-1], gain=1.0)
        _ortho_init(self.critic1[-1], gain=1.0)

    @staticmethod
    def _upgrade_clamp_bound(module, state_dict, prefix, *args):
        # PPO resumes and inference both restore the old physical bounds as buffers.
        key = prefix + "cont_high"
        high = state_dict.get(key)
        if high is not None and high.shape == module.cont_high.shape and high[4].item() == 26.0:
            state_dict[key] = high.clone()
            state_dict[key][4] = CONT_HIGH[4]

    def encode_stage0(self, hmap, vec):
        z_img = self.hmap_enc(hmap)
        z_vec = self.vec_enc(vec)
        z_cat = torch.cat([z_img, z_vec], dim=-1)
        h = self.trunk(z_cat)
        return z_cat, h

    def decode_cont(self, raw_u):
        s = torch.tanh(raw_u)
        return self.cont_low + 0.5 * (s + 1.0) * (self.cont_high - self.cont_low)

    def encode_cont_target(self, phys_params):
        """Inverse map physical params -> pre-tanh raw space (clamped safely for BC warm-start)."""
        norm = 2.0 * (phys_params - self.cont_low) / (self.cont_high - self.cont_low) - 1.0
        norm = torch.clamp(norm, -0.96, 0.96)
        return torch.atanh(norm)

    def decode_adapt(self, raw_a):
        s = torch.tanh(raw_a)
        return self.adapt_low + 0.5 * (s + 1.0) * (self.adapt_high - self.adapt_low)

    def _masked_logits(self, logits, mode_mask):
        if mode_mask is None:
            return logits
        return logits.masked_fill(~mode_mask.bool(), -1e8)

    def act_stage0(self, hmap, vec, mode_mask=None, deterministic=False):
        z_cat, h = self.encode_stage0(hmap, vec)
        logits = self._masked_logits(self.mode_head(h), mode_mask)
        dist_m = Categorical(logits=logits)
        mode = logits.argmax(dim=-1) if deterministic else dist_m.sample()
        mode_oh = F.one_hot(mode, num_classes=self.n_modes).float()

        mean_c = self.cont_mean(torch.cat([h, mode_oh], dim=-1))
        std_c = torch.exp(self.cont_log_std.clamp(-2.8, 0.35)).expand_as(mean_c)
        dist_c = Normal(mean_c, std_c)
        raw_c = mean_c if deterministic else dist_c.rsample()
        phys_c = self.decode_cont(raw_c)

        logp = dist_m.log_prob(mode) + dist_c.log_prob(raw_c).sum(dim=-1)
        val = self.critic0(z_cat).squeeze(-1)
        return dict(mode=mode, raw_c=raw_c, phys_c=phys_c, logp=logp, value=val, h=h, logits=logits)

    def eval_stage0(self, hmap, vec, mode_mask, mode, raw_c):
        z_cat, h = self.encode_stage0(hmap, vec)
        logits = self._masked_logits(self.mode_head(h), mode_mask)
        dist_m = Categorical(logits=logits)
        mode_oh = F.one_hot(mode.long(), num_classes=self.n_modes).float()

        mean_c = self.cont_mean(torch.cat([h, mode_oh], dim=-1))
        std_c = torch.exp(self.cont_log_std.clamp(-2.8, 0.35)).expand_as(mean_c)
        dist_c = Normal(mean_c, std_c)

        logp = dist_m.log_prob(mode.long()) + dist_c.log_prob(raw_c).sum(dim=-1)
        ent = dist_m.entropy() + dist_c.entropy().sum(dim=-1)
        val = self.critic0(z_cat).squeeze(-1)
        return logp, ent, val

    def act_stage1(self, h, mode, raw_c, force_obs, deterministic=False):
        mode_oh = F.one_hot(mode.long(), num_classes=self.n_modes).float()
        x = torch.cat([h, mode_oh, torch.tanh(raw_c), force_obs], dim=-1)
        h1 = self.adapt_enc(x)
        mean_a = self.adapt_mean(h1)
        std_a = torch.exp(self.adapt_log_std.clamp(-2.8, 0.25)).expand_as(mean_a)
        dist_a = Normal(mean_a, std_a)
        raw_a = mean_a if deterministic else dist_a.rsample()
        phys_a = self.decode_adapt(raw_a)
        logp = dist_a.log_prob(raw_a).sum(dim=-1)
        val = self.critic1(h1).squeeze(-1)
        return dict(raw_a=raw_a, phys_a=phys_a, logp=logp, value=val)

    def eval_stage1(self, hmap, vec, mode, raw_c, force_obs, raw_a):
        _, h = self.encode_stage0(hmap, vec)
        mode_oh = F.one_hot(mode.long(), num_classes=self.n_modes).float()
        x = torch.cat([h, mode_oh, torch.tanh(raw_c), force_obs], dim=-1)
        h1 = self.adapt_enc(x)
        mean_a = self.adapt_mean(h1)
        std_a = torch.exp(self.adapt_log_std.clamp(-2.8, 0.25)).expand_as(mean_a)
        dist_a = Normal(mean_a, std_a)
        logp = dist_a.log_prob(raw_a).sum(dim=-1)
        ent = dist_a.entropy().sum(dim=-1)
        val = self.critic1(h1).squeeze(-1)
        return logp, ent, val
