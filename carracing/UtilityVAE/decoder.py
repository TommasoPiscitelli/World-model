import torch
import numpy as np
from pathlib import Path
import imageio


@torch.no_grad()
def decode_latent_sequence(vae_model, z_seq, device):
    """
    vae_model: modello ConvVAE già caricato
    z_seq: tensor shape (T, z_dim) oppure numpy array
    device: cpu/cuda

    return:
        frames_uint8: numpy array shape (T, 64, 64, 3), dtype uint8
    """
    vae_model.eval()

    if isinstance(z_seq, np.ndarray):
        z_seq = torch.from_numpy(z_seq).float()

    z_seq = z_seq.to(device)  # (T, z_dim)

    recon = vae_model.decode(z_seq)   # (T, 3, 64, 64)
    recon = recon.clamp(0, 1)

    recon = recon.permute(0, 2, 3, 1).cpu().numpy()   # (T, 64, 64, 3)
    recon = (recon * 255).astype(np.uint8)

    return recon

def save_gif(frames, out_path, fps=8, loop=0):
    """
    frames: numpy array/list di frame (T, H, W, 3), uint8
    out_path: path della gif
    fps: frame per secondo
    loop: 0 = loop infinito
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    duration = 1.0 / fps
    imageio.mimsave(out_path, frames, duration=duration, loop=loop)
    print(f"Saved GIF to {out_path}")

def load_latent_episode(npz_path, latent_key="mu"):
    data = np.load(npz_path)

    z = torch.tensor(data[latent_key], dtype=torch.float32)   # (T_episode, 32)
    actions = torch.tensor(data["action"], dtype=torch.float32)

    # Per predire z_{t+1}, servono input fino a T-1 e target da 1 a T
    T = min(len(z), len(actions))

    z = z[:T]
    actions = actions[:T]

    return z, actions