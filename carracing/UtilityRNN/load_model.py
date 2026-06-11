import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import torch

from latent_dataset import CarRacingLatentSequenceDataset

PROJECT_DIR = Path("..").resolve()
sys.path.append(str(PROJECT_DIR))

from VAE.vae import MDNRNN, MDNRNNConfig, sample_from_mdn


# def load_mdn_rnn(checkpoint_path, device):
#     ckpt = torch.load(checkpoint_path, map_location=device)
#     config = MDNRNNConfig(**ckpt["config"])

#     model = MDNRNN(config).to(device)
#     model.load_state_dict(ckpt["model_state_dict"])
#     model.eval()

#     return model, ckpt


# def load_latent_dataset(
#     latent_dir,
#     latent_key="mu",
#     seq_len=64,
#     stride=32,
#     max_files=None,
# ):
#     return CarRacingLatentSequenceDataset(
#         latent_dir=latent_dir,
#         latent_key=latent_key,
#         seq_len=seq_len,
#         stride=stride,
#         max_files=max_files,
#     )
