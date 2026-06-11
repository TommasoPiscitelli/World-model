from pathlib import Path
from collections import deque

import gym
import numpy as np
import torch

from VAE.vae import ConvVAE
from TRASFORMER.transformer_m import TransformerM, TransformerMConfig


class LinearController:
    """
    Controller lineare:

        action = W [z_t, h_t] + b

    dove:
        z_t ∈ R^32
        h_t ∈ R^128 nel caso Transformer-M

    Parametri totali:
        input_dim * action_dim + action_dim
    """

    def __init__(self, input_dim=160, action_dim=3):
        self.input_dim = input_dim
        self.action_dim = action_dim

        self.weight = np.zeros((action_dim, input_dim), dtype=np.float32)
        self.bias = np.zeros(action_dim, dtype=np.float32)

    @property
    def param_count(self):
        return self.input_dim * self.action_dim + self.action_dim

    def set_params(self, params):
        params = np.asarray(params, dtype=np.float32)

        expected = self.param_count
        if params.shape[0] != expected:
            raise ValueError(
                f"Expected {expected} controller params, got {params.shape[0]}"
            )

        w_size = self.input_dim * self.action_dim

        self.weight = params[:w_size].reshape(self.action_dim, self.input_dim)
        self.bias = params[w_size:w_size + self.action_dim]

    def get_params(self):
        return np.concatenate(
            [
                self.weight.reshape(-1),
                self.bias.reshape(-1),
            ]
        ).astype(np.float32)

    def __call__(self, x):
        """
        x: np.ndarray shape (input_dim,)
        """
        action = self.weight @ x + self.bias

        # CarRacing action space:
        # steering ∈ [-1, 1]
        # gas      ∈ [0, 1]
        # brake    ∈ [0, 1]
        action[0] = np.tanh(action[0])
        action[1] = 1.0 / (1.0 + np.exp(-action[1]))
        action[2] = 1.0 / (1.0 + np.exp(-action[2]))

        return action.astype(np.float32)


class WorldModelTransformerController:
    """
    World Model controller basato su VAE + Transformer-M.

    Differenza rispetto alla versione MDN-RNN:
    - non esiste hidden state ricorrente;
    - manteniamo un buffer degli ultimi input [z_t, action_t];
    - passiamo il buffer al Transformer-M;
    - usiamo h_last = h[:, -1, :] come memoria contestuale.
    """

    def __init__(
        self,
        vae_checkpoint,
        transformer_checkpoint,
        device,
        z_size=32,
        action_size=3,
        d_model=128,
        context_len=64,
        render_mode=None,
    ):
        self.device = device
        self.z_size = z_size
        self.action_size = action_size
        self.d_model = d_model
        self.context_len = context_len
        self.render_mode = render_mode

        self.vae_checkpoint = Path(vae_checkpoint)
        self.transformer_checkpoint = Path(transformer_checkpoint)

        self.vae = self._load_vae(self.vae_checkpoint)
        self.transformer = self._load_transformer(self.transformer_checkpoint)

        self.controller_input_dim = self.z_size + self.d_model
        self.controller = LinearController(
            input_dim=self.controller_input_dim,
            action_dim=self.action_size,
        )

        self.env = None

        # buffer di elementi x_t = [z_t, action_t], shape (35,)
        self.context_buffer = deque(maxlen=self.context_len)

        # h contestuale corrente del Transformer
        self.h_context = np.zeros(self.d_model, dtype=np.float32)

    @property
    def param_count(self):
        return self.controller.param_count

    def _load_vae(self, checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=self.device)

        args = ckpt.get("args", {})
        z_size = args.get("z_size", self.z_size)
        kl_tolerance = args.get("kl_tolerance", 0.5)

        model = ConvVAE(
            z_size=z_size,
            kl_tolerance=kl_tolerance,
        ).to(self.device)

        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        elif "state_dict" in ckpt:
            model.load_state_dict(ckpt["state_dict"])
        else:
            model.load_state_dict(ckpt)

        model.eval()
        return model

    def _load_transformer(self, checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=self.device)

        args = ckpt.get("args", {})

        config = TransformerMConfig(
            input_size=args.get("input_size", 35),
            output_size=args.get("output_size", 32),
            seq_len=args.get("seq_len", self.context_len),
            d_model=args.get("d_model", self.d_model),
            num_heads=args.get("num_heads", 4),
            num_layers=args.get("num_layers", 4),
            dim_feedforward=args.get("dim_feedforward", 512),
            dropout=args.get("dropout", 0.1),
        )

        model = TransformerM(config).to(self.device)

        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        elif "state_dict" in ckpt:
            model.load_state_dict(ckpt["state_dict"])
        else:
            model.load_state_dict(ckpt)

        model.eval()

        # aggiorno d_model/context_len nel caso siano presi dal checkpoint
        self.d_model = config.d_model
        self.context_len = config.seq_len

        return model

    def make_env(self):
        """
        Crea ambiente CarRacing.
        """
        try:
            self.env = gym.make("CarRacing-v2", render_mode=self.render_mode)
        except Exception:
            self.env = gym.make("CarRacing-v0")

        return self.env

    def reset(self):
        """
        Reset memoria contestuale Transformer.
        """
        self.context_buffer.clear()
        self.h_context = np.zeros(self.d_model, dtype=np.float32)

    def set_model_params(self, params):
        self.controller.set_params(params)

    def get_model_params(self):
        return self.controller.get_params()

    @torch.no_grad()
    def preprocess_obs(self, obs):
        """
        obs: np.ndarray (H, W, 3), uint8 o float

        returns:
            x: torch.Tensor (1, 3, 64, 64), valori in [0,1]
        """
        if not isinstance(obs, np.ndarray):
            obs = np.asarray(obs)

        x = torch.from_numpy(obs).to(self.device)

        if x.dtype != torch.float32:
            x = x.float()

        if x.max() > 1.0:
            x = x / 255.0

        # HWC -> CHW
        if x.ndim == 3 and x.shape[-1] == 3:
            x = x.permute(2, 0, 1)

        x = x.unsqueeze(0)  # (1, 3, H, W)

        # resize a 64x64 se necessario
        if x.shape[-2:] != (64, 64):
            x = torch.nn.functional.interpolate(
                x,
                size=(64, 64),
                mode="bilinear",
                align_corners=False,
            )

        return x

    @torch.no_grad()
    def encode_obs(self, obs):
        """
        Codifica osservazione reale in z_t.

        returns:
            z: np.ndarray shape (32,)
        """
        x = self.preprocess_obs(obs)

        mu, logvar = self.vae.encode(x)

        # Come nel dataset hai usato latent_key="mu",
        # quindi per coerenza usiamo mu deterministica.
        z = mu.squeeze(0).detach().cpu().numpy().astype(np.float32)

        return z

    @torch.no_grad()
    def compute_transformer_context(self):
        """
        Calcola h_context dagli ultimi elementi del buffer.

        Se il buffer è vuoto, restituisce zeri.
        """
        if len(self.context_buffer) == 0:
            self.h_context = np.zeros(self.d_model, dtype=np.float32)
            return self.h_context

        x_context = np.stack(list(self.context_buffer), axis=0).astype(np.float32)
        x_context = torch.from_numpy(x_context).to(self.device).unsqueeze(0)
        # shape: (1, L, 35)

        pred, h = self.transformer(x_context)
        h_last = h[0, -1, :]  # (d_model,)

        self.h_context = h_last.detach().cpu().numpy().astype(np.float32)
        return self.h_context

    def get_action(self, z):
        """
        Calcola azione dal controller.

        z: np.ndarray shape (32,)
        """
        z = np.asarray(z, dtype=np.float32)

        h = self.compute_transformer_context()

        controller_input = np.concatenate([z, h], axis=0).astype(np.float32)

        action = self.controller(controller_input)

        return action

    def update_context(self, z, action):
        """
        Dopo aver scelto action_t, aggiunge [z_t, action_t]
        al buffer di contesto.
        """
        z = np.asarray(z, dtype=np.float32)
        action = np.asarray(action, dtype=np.float32)

        x_t = np.concatenate([z, action], axis=0).astype(np.float32)

        if x_t.shape[0] != self.z_size + self.action_size:
            raise ValueError(
                f"Expected context item size {self.z_size + self.action_size}, "
                f"got {x_t.shape[0]}"
            )

        self.context_buffer.append(x_t)