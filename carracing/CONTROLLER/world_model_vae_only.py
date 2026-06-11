from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import gymnasium as gym
except Exception:  # pragma: no cover
    import gym

from VAE.vae import ConvVAE


class LinearController(nn.Module):
    """Linear policy used by CMA-ES.

    Input:  z_t in R^32
    Output: continuous CarRacing action [steering, gas, brake]
    """

    def __init__(self, input_dim: int = 32, action_dim: int = 3):
        super().__init__()
        self.input_dim = input_dim
        self.action_dim = action_dim
        self.linear = nn.Linear(input_dim, action_dim)

    @property
    def param_count(self) -> int:
        return self.input_dim * self.action_dim + self.action_dim

    def set_params(self, params: np.ndarray | torch.Tensor) -> None:
        if isinstance(params, np.ndarray):
            params_t = torch.from_numpy(params.astype(np.float32))
        else:
            params_t = params.detach().float().cpu()

        expected = self.param_count
        if params_t.numel() != expected:
            raise ValueError(f"Expected {expected} controller params, got {params_t.numel()}")

        w_numel = self.action_dim * self.input_dim
        W = params_t[:w_numel].view(self.action_dim, self.input_dim)
        b = params_t[w_numel:].view(self.action_dim)

        with torch.no_grad():
            self.linear.weight.copy_(W.to(self.linear.weight.device))
            self.linear.bias.copy_(b.to(self.linear.bias.device))

    def get_params(self) -> np.ndarray:
        with torch.no_grad():
            W = self.linear.weight.detach().cpu().reshape(-1)
            b = self.linear.bias.detach().cpu().reshape(-1)
            return torch.cat([W, b], dim=0).numpy().astype(np.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.linear(x)
        action = torch.empty_like(raw)
        action[..., 0] = torch.tanh(raw[..., 0])       # steering in [-1, 1]
        action[..., 1] = torch.sigmoid(raw[..., 1])    # gas in [0, 1]
        action[..., 2] = torch.sigmoid(raw[..., 2])    # brake in [0, 1]
        return action


class WorldModelVAEOnlyController:
    """World-model controller ablation that uses only V: obs_t -> z_t -> action_t.

    There is no memory model M and no recurrent/attention state.
    The policy input is only the current VAE latent mean z_t.
    """

    def __init__(
        self,
        vae_checkpoint: str,
        device: torch.device,
        env_name: str = "CarRacing-v2",
        render_mode: Optional[str] = None,
        z_size: Optional[int] = None,
        image_size: int = 64,
        use_mu: bool = True,
    ):
        self.device = device
        self.env_name = env_name
        self.render_mode = render_mode
        self.image_size = image_size
        self.use_mu = use_mu
        self.env = None

        self.vae = self._load_vae(vae_checkpoint, z_size=z_size).to(device)
        self.vae.eval()

        self.z_size = z_size or self._infer_z_size(vae_checkpoint)
        self.controller = LinearController(input_dim=self.z_size, action_dim=3).to(device)
        self.controller.eval()

    @property
    def param_count(self) -> int:
        return self.controller.param_count

    @property
    def controller_input_dim(self) -> int:
        return self.z_size

    def _infer_z_size(self, checkpoint_path: str) -> int:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        config = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
        args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}

        for source in (config, args):
            for key in ("z_size", "latent_dim", "latent_size"):
                if isinstance(source, dict) and key in source:
                    return int(source[key])

        return 32

    def _make_vae(self, z_size: int) -> ConvVAE:
        # Robust to small differences in constructor names used during the rewrite.
        try:
            return ConvVAE(z_size=z_size)
        except TypeError:
            pass
        try:
            return ConvVAE(latent_dim=z_size)
        except TypeError:
            pass
        try:
            return ConvVAE(z_dim=z_size)
        except TypeError:
            pass
        return ConvVAE()

    def _load_vae(self, checkpoint_path: str, z_size: Optional[int] = None) -> ConvVAE:
        if z_size is None:
            z_size = self._infer_z_size(checkpoint_path)

        vae = self._make_vae(z_size)
        ckpt = torch.load(checkpoint_path, map_location="cpu")

        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state = ckpt["model_state_dict"]
        elif isinstance(ckpt, dict) and "state_dict" in ckpt:
            state = ckpt["state_dict"]
        else:
            state = ckpt

        vae.load_state_dict(state)
        return vae

    def make_env(self):
        kwargs = {}
        if self.render_mode is not None:
            kwargs["render_mode"] = self.render_mode
        self.env = gym.make(self.env_name, **kwargs)
        return self.env

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None

    def reset_controller_state(self) -> None:
        # Kept for API compatibility with controllers that have memory.
        return None

    def set_controller_params(self, params: np.ndarray | torch.Tensor) -> None:
        self.controller.set_params(params)

    def preprocess_obs(self, obs: np.ndarray) -> torch.Tensor:
        # obs: (H, W, 3), uint8 or float, from CarRacing.
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if x.max() > 1.5:
            x = x / 255.0
        x = x.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(
                x,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )
        return x

    @torch.no_grad()
    def encode_obs(self, obs: np.ndarray) -> torch.Tensor:
        x = self.preprocess_obs(obs)

        if hasattr(self.vae, "encode"):
            out = self.vae.encode(x)
            if isinstance(out, tuple):
                mu = out[0]
                if self.use_mu or len(out) < 2:
                    z = mu
                else:
                    logvar = out[1]
                    std = torch.exp(0.5 * logvar)
                    z = mu + std * torch.randn_like(std)
            else:
                z = out
        else:
            out = self.vae(x)
            # Common VAE forward convention: recon, mu, logvar
            if isinstance(out, tuple) and len(out) >= 2:
                z = out[1]
            else:
                raise RuntimeError("VAE has neither encode(x) nor a forward returning mu")

        return z.squeeze(0)  # (z_size,)

    @torch.no_grad()
    def get_action(self, z: torch.Tensor) -> np.ndarray:
        z = z.to(self.device).float().view(1, -1)
        action = self.controller(z).squeeze(0)
        return action.detach().cpu().numpy().astype(np.float32)
