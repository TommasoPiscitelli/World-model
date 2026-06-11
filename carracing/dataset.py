from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def resize_chw(x: torch.Tensor, image_size: int) -> torch.Tensor:
    """
    x: (C, H, W)
    returns: (C, image_size, image_size)
    """
    if x.shape[-2:] == (image_size, image_size):
        return x

    x = x.unsqueeze(0)  # (1, C, H, W)
    x = F.interpolate(
        x,
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )
    return x.squeeze(0)


def resize_tchw(x: torch.Tensor, image_size: int) -> torch.Tensor:
    """
    x: (T, C, H, W)
    returns: (T, C, image_size, image_size)
    """
    if x.shape[-2:] == (image_size, image_size):
        return x

    return F.interpolate(
        x,
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )


class CarRacingFrameDataset(Dataset):
    """
    Dataset PyTorch per addestrare il VAE.

    Legge i file .npz generati da extract.py.
    Ogni .npz contiene una sequenza di frame in 'obs'.

    Output:
        frame: torch.Tensor, shape (3, image_size, image_size), float32 in [0, 1]
    """

    def __init__(
        self,
        record_dir: str,
        max_files: Optional[int] = None,
        skip_files: int = 0,
        image_size: int = 64,
    ) -> None:

        self.record_dir = Path(record_dir)
        self.image_size = image_size

        if not self.record_dir.exists():
            raise FileNotFoundError(f"Record directory not found: {self.record_dir}")

        self.files = sorted(self.record_dir.glob("*.npz"))
        self.files = self.files[skip_files:]
        if max_files is not None:
            self.files = self.files[:max_files]

        if len(self.files) == 0:
            raise FileNotFoundError(f"No .npz files found in {self.record_dir}")

        self.index = []
        for file_idx, file_path in enumerate(self.files):
            with np.load(file_path) as data:
                n_frames = len(data["obs"])
            for frame_idx in range(n_frames):
                self.index.append((file_idx, frame_idx))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> torch.Tensor:
        file_idx, frame_idx = self.index[idx]
        file_path = self.files[file_idx]

        with np.load(file_path) as data:
            frame = data["obs"][frame_idx]  # (96, 96, 3), uint8

        frame = frame.astype(np.float32) / 255.0
        frame = np.transpose(frame, (2, 0, 1))  # (3, H, W)

        frame = torch.from_numpy(frame)
        frame = resize_chw(frame, self.image_size)

        return frame


class CarRacingSequenceDataset(Dataset):
    """
    Dataset per addestrare il modello M.

    Output:
        {
            "obs": torch.Tensor, shape (T, 3, image_size, image_size), float32 in [0, 1],
            "action": torch.Tensor, shape (T, 3), float32
        }
    """

    def __init__(
        self,
        record_dir: str,
        max_files: Optional[int] = None,
        image_size: int = 64,
    ) -> None:
        self.record_dir = Path(record_dir)
        self.image_size = image_size

        if not self.record_dir.exists():
            raise FileNotFoundError(f"Record directory not found: {self.record_dir}")

        self.files = sorted(self.record_dir.glob("*.npz"))
        if max_files is not None:
            self.files = self.files[:max_files]

        if len(self.files) == 0:
            raise FileNotFoundError(f"No .npz files found in {self.record_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        with np.load(self.files[idx]) as data:
            obs = data["obs"].astype(np.float32) / 255.0
            action = data["action"].astype(np.float32)

        obs = np.transpose(obs, (0, 3, 1, 2))  # (T, 3, H, W)

        obs = torch.from_numpy(obs)
        obs = resize_tchw(obs, self.image_size)

        action = torch.from_numpy(action)

        return {
            "obs": obs,
            "action": action,
        }