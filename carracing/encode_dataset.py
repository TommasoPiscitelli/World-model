import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import CarRacingSequenceDataset
from carracing_torch.VAE.vae import ConvVAE


@torch.no_grad()
def encode_episode(model, obs, device, batch_size):
    """
    obs: (T, 3, 64, 64)
    returns:
        z:  (T, z_size)
        mu: (T, z_size)
        logvar: (T, z_size)
    """
    zs = []
    mus = []
    logvars = []

    for start in range(0, obs.shape[0], batch_size):
        batch = obs[start:start + batch_size].to(device)

        mu, logvar = model.encode(batch)
        z = model.reparameterize(mu, logvar)

        zs.append(z.cpu())
        mus.append(mu.cpu())
        logvars.append(logvar.cpu())

    z = torch.cat(zs, dim=0).numpy()
    mu = torch.cat(mus, dim=0).numpy()
    logvar = torch.cat(logvars, dim=0).numpy()

    return z, mu, logvar


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    ckpt_args = checkpoint["args"]

    model = ConvVAE(
        z_size=ckpt_args["z_size"],
        kl_tolerance=ckpt_args["kl_tolerance"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dataset = CarRacingSequenceDataset(
        record_dir=args.record_dir,
        max_files=args.max_files,
    )

    print(f"Encoding {len(dataset)} episodes")

    for idx in tqdm(range(len(dataset))):
        item = dataset[idx]

        obs = item["obs"]
        action = item["action"].numpy().astype(np.float32)

        z, mu, logvar = encode_episode(
            model=model,
            obs=obs,
            device=device,
            batch_size=args.batch_size,
        )

        source_path = dataset.files[idx]
        out_path = out_dir / source_path.name

        np.savez_compressed(
            out_path,
            z=z.astype(np.float32),
            mu=mu.astype(np.float32),
            logvar=logvar.astype(np.float32),
            action=action,
            source_file=str(source_path),
        )

    print(f"Saved latent dataset to {out_dir}")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--record-dir", type=str, default="../carracing/record")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/vae/vae.pt")
    parser.add_argument("--out-dir", type=str, default="../carracing/latent")

    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-files", type=int, default=None)

    parser.add_argument("--cpu", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())