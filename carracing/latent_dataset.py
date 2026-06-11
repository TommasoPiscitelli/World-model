from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class CarRacingLatentSequenceDataset(Dataset):
    """
    Dataset per addestrare il world model M.

    Ogni file .npz in latent_dir deve contenere:
        z:      (T, z_size)
        mu:     (T, z_size)
        logvar: (T, z_size)
        action: (T, 3)

    Restituisce finestre temporali:

        input[t]  = concat(latent[t], action[t])
        target[t] = latent[t + 1]

    Shapes:
        input:  (seq_len, z_size + action_size)
        target: (seq_len, z_size)
    """

    def __init__(
        self,
        latent_dir: str,
        latent_key: str = "mu",
        seq_len: int = 64,
        stride: int = 32,
        max_files: Optional[int] = None,
    ) -> None:
        self.latent_dir = Path(latent_dir)
        self.latent_key = latent_key
        self.seq_len = seq_len
        self.stride = stride

        if latent_key not in {"z", "mu"}:
            raise ValueError(f"latent_key must be 'z' or 'mu', got {latent_key}")

        if not self.latent_dir.exists():
            raise FileNotFoundError(f"Latent directory not found: {self.latent_dir}")

        self.files = sorted(self.latent_dir.glob("*.npz"))
        if max_files is not None:
            self.files = self.files[:max_files]

        if len(self.files) == 0:
            raise FileNotFoundError(f"No .npz files found in {self.latent_dir}")

        self.index: List[Tuple[int, int]] = []

        for file_idx, path in enumerate(self.files):
            with np.load(path) as data:
                T = data[self.latent_key].shape[0]

            # Need seq_len inputs plus one future target.
            max_start = T - seq_len - 1

            if max_start < 0:
                continue

            for start in range(0, max_start + 1, stride):
                self.index.append((file_idx, start))

        if len(self.index) == 0:
            raise ValueError(
                f"No valid sequences found. Try smaller seq_len. "
                f"seq_len={seq_len}, files={len(self.files)}"
            )

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        file_idx, start = self.index[idx]
        path = self.files[file_idx]

        with np.load(path) as data:
            latent = data[self.latent_key].astype(np.float32)
            action = data["action"].astype(np.float32)

        end = start + self.seq_len

        latent_t = latent[start:end]          # (seq_len, z_size)
        latent_tp1 = latent[start + 1:end + 1] # (seq_len, z_size)
        action_t = action[start:end]          # (seq_len, action_size)

        x = np.concatenate([latent_t, action_t], axis=-1)

        return {
            "input": torch.from_numpy(x),              # (seq_len, z_size + action_size)
            "target": torch.from_numpy(latent_tp1),    # (seq_len, z_size)
            "latent": torch.from_numpy(latent_t),      # (seq_len, z_size)
            "action": torch.from_numpy(action_t),      # (seq_len, action_size)
            "file": str(path),
            "start": start,
        }