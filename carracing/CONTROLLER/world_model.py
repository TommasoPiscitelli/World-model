from pathlib import Path
import sys

# from carracing import model
import numpy as np
import torch

try:
    import gymnasium as gym
except ImportError:
    import gym

from VAE.vae import ConvVAE
from MDNRNN.mdn_rnn import MDNRNN, MDNRNNConfig
from CONTROLLER.controller import LinearController


class WorldModelController:
    """
    Modello completo per valutare il controller.

    Componenti:
        VAE frozen
        MDN-RNN frozen
        Linear controller trainabile con ES

    Loop:
        obs_t
          -> VAE encoder -> z_t
          -> concat(z_t, h_t)
          -> controller -> action_t
          -> env.step(action_t)
          -> update MDN-RNN hidden with [z_t, action_t]
    """

    def __init__(
        self,
        vae_checkpoint: str,
        mdn_checkpoint: str,
        device: torch.device,
        env_name: str = "CarRacing-v2",
        render_mode=None,
        use_mu: bool = True,
    ):
        self.device = device
        self.env_name = env_name
        self.render_mode = render_mode
        self.use_mu = use_mu

        self.vae = self._load_vae(vae_checkpoint)
        self.mdn_rnn = self._load_mdn_rnn(mdn_checkpoint)

        self.z_size = self.vae.z_size
        self.hidden_size = self.mdn_rnn.config.hidden_size

        self.controller = LinearController(
            input_size=self.z_size + self.hidden_size,
            action_size=3,
        )

        self.param_count = self.controller.param_count

        self.env = None
        self.hidden = None

    def _load_vae(self, checkpoint_path: str):
        checkpoint_path = Path(checkpoint_path)
        ckpt = torch.load(checkpoint_path, map_location=self.device)

        args = ckpt["args"]

        model = ConvVAE(
            z_size=args["z_size"],
            kl_tolerance=args["kl_tolerance"],
        ).to(self.device)

        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        return model

    def _load_mdn_rnn(self, checkpoint_path: str):
        checkpoint_path = Path(checkpoint_path)
        ckpt = torch.load(checkpoint_path, map_location=self.device)

        config = MDNRNNConfig(**ckpt["config"])

        model = MDNRNN(config).to(self.device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        return model

    def make_env(self, seed=None):
        """
        Crea l'ambiente CarRacing.
        """
        try:
            self.env = gym.make(self.env_name, render_mode=self.render_mode)
        except TypeError:
            self.env = gym.make(self.env_name)

        if seed is not None:
            try:
                self.env.reset(seed=seed)
            except TypeError:
                self.env.seed(seed)

        return self.env

    def reset(self, seed=None):
        """
        Reset ambiente e hidden state della MDN-RNN.
        """
        if self.env is None:
            self.make_env(seed=seed)

        reset_out = self.env.reset(seed=seed) if seed is not None else self.env.reset()

        if isinstance(reset_out, tuple):
            obs, info = reset_out
        else:
            obs = reset_out
            info = {}

        self.hidden = self.mdn_rnn.init_hidden(
            batch_size=1,
            device=self.device,
        )

        return obs

    @torch.no_grad()
    def encode_obs(self, obs):
        """
        obs può essere:
            (96, 96, 3) da CarRacing-v2
            (64, 64, 3) già preprocessata

        Returns:
            z: numpy array shape (32,)
        """
        import torch.nn.functional as F

        obs = np.asarray(obs)

        if obs.dtype == np.uint8:
            obs = obs.astype(np.float32) / 255.0
        else:
            obs = obs.astype(np.float32)
            if obs.max() > 1.0:
                obs = obs / 255.0

        # HWC -> CHW
        obs_tensor = torch.from_numpy(obs).permute(2, 0, 1).unsqueeze(0)
        obs_tensor = obs_tensor.to(self.device)  # (1, 3, H, W)

        # Resize a 64x64, perché il VAE è stato addestrato su frame 64x64
        if obs_tensor.shape[-2:] != (64, 64):
            obs_tensor = F.interpolate(
                obs_tensor,
                size=(64, 64),
                mode="bilinear",
                align_corners=False,
            )

        mu, logvar = self.vae.encode(obs_tensor)

        if self.use_mu:
            z = mu
        else:
            z = self.vae.reparameterize(mu, logvar)

        return z.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def get_rnn_h(self):
        """
        Restituisce h_t dell'ultimo layer LSTM.

        hidden = (h, c)
        h shape: (num_layers, batch, hidden_size)
        """
        h, c = self.hidden
        h_last = h[-1, 0]  # (hidden_size,)
        return h_last.detach().cpu().numpy().astype(np.float32)

    def get_controller_input(self, z):
        """
        Controller input = concat(z_t, h_t)
        """
        h = self.get_rnn_h()
        state = np.concatenate([z, h], axis=0).astype(np.float32)
        return state

    def get_action(self, z):
        """
        Calcola action_t dal controller.
        """
        state = self.get_controller_input(z)
        action = self.controller.get_action(state)
        return action

    @torch.no_grad()
    def update_rnn_hidden(self, z, action):
        """
        Aggiorna lo stato della MDN-RNN usando [z_t, action_t].

        z:      (32,)
        action: (3,)
        """
        z_tensor = torch.from_numpy(z).float().to(self.device).view(1, 1, -1)
        a_tensor = torch.from_numpy(action).float().to(self.device).view(1, 1, -1)

        x = torch.cat([z_tensor, a_tensor], dim=-1)  # (1, 1, 35)

        _, _, _, self.hidden = self.mdn_rnn(x, self.hidden)

    def set_model_params(self, params):
        """
        Compatibile con lo stile originale:
            model.set_model_params(weights)
        """
        self.controller.set_params(params)

    def get_model_params(self):
        return self.controller.get_params()

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


def simulate(
    model: WorldModelController,
    train_mode: bool = True,
    render_mode: bool = False,
    num_episode: int = 1,
    seed: int = -1,
    max_len: int = -1,
):
    """
    Simile alla simulate originale.

    Esegue num_episode episodi e restituisce:
        reward_list
        timestep_list
    """
    reward_list = []
    timestep_list = []

    for ep in range(num_episode):
        ep_seed = None if seed < 0 else seed + ep

        obs = model.reset(seed=ep_seed)

        total_reward = 0.0
        t = 0
        done = False

        while not done:
            z = model.encode_obs(obs)
            action = model.get_action(z)

            action_np = np.asarray(action, dtype=np.float32).reshape(3)
            action_np = np.nan_to_num(action_np, nan=0.0, posinf=1.0, neginf=-1.0)
            action_np = np.clip(
                action_np,
                np.array([-1.0, 0.0, 0.0], dtype=np.float32),
                np.array([1.0, 1.0, 1.0], dtype=np.float32),
            ).astype(np.float32)

            step_out = model.env.step(action_np)

            if len(step_out) == 5:
                next_obs, reward, terminated, truncated, info = step_out
                done = terminated or truncated
            else:
                next_obs, reward, done, info = step_out

            total_reward += float(reward)

            # Qui usa action_np, non action_env
            model.update_rnn_hidden(z, action_np)

            obs = next_obs
            t += 1

            if render_mode:
                model.env.render()

            if max_len > 0 and t >= max_len:
                break

        reward_list.append(total_reward)
        timestep_list.append(t)

    return reward_list, timestep_list