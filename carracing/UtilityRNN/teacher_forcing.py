import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

from latent_dataset import CarRacingLatentSequenceDataset
from MDNRNN.mdn_rnn import MDNRNN, MDNRNNConfig, sample_from_mdn


@torch.no_grad()
def teacher_forcing_prediction(
    model,
    item,
    device,
    use_mean=True,
    temperature=1.0,
):
    """
    Teacher forcing prediction.

    The model receives the true sequence:
        input_t = [z_t, action_t]

    and predicts z_{t+1} for every timestep.

    Parameters
    ----------
    model:
        Trained MDNRNN.
    item:
        One item from CarRacingLatentSequenceDataset.
    device:
        torch device.
    use_mean:
        If True, use the expected value of the mixture.
        If False, sample from the mixture.
    temperature:
        Sampling temperature, used only if use_mean=False.

    Returns
    -------
    target:
        Tensor of shape (T, 32)
    pred:
        Tensor of shape (T, 32)
    mse:
        Scalar float
    """

    x = item["input"].unsqueeze(0).to(device)        # (1, T, 35)
    target = item["target"].unsqueeze(0).to(device)  # (1, T, 32)

    log_pi, mu, log_std, _ = model(x)

    if use_mean:
        pi = log_pi.exp()
        pred = (pi * mu).sum(dim=-1)                 # (1, T, 32)
    else:
        pred = sample_from_mdn(
            log_pi,
            mu,
            log_std,
            temperature=temperature,
        )                                            # (1, T, 32)

    target = target.squeeze(0).detach().cpu()
    pred = pred.squeeze(0).detach().cpu()

    mse = torch.mean((pred - target) ** 2).item()

    return target, pred, mse


def plot_latent_prediction(
    target,
    pred,
    title="MDN-RNN prediction",
    num_dims=6,
    output_path=None,
):
    """
    Plot target vs prediction for selected latent dimensions.

    Parameters
    ----------
    target:
        Tensor of shape (T, 32)
    pred:
        Tensor of shape (T, 32)
    title:
        Figure title.
    num_dims:
        Number of latent dimensions to plot.
    output_path:
        If not None, save the plot to this path.
        If None, show the plot inline.
    """

    target = target.detach().cpu()
    pred = pred.detach().cpu()

    dims = [0] + list(range(6, target.shape[-1], 6))

    plt.figure(figsize=(14, 2.5 * len(dims)))

    for i, dim in enumerate(dims):
        plt.subplot(len(dims), 1, i + 1)
        plt.plot(target[:, dim].numpy(), label=f"target z[{dim}]")
        plt.plot(pred[:, dim].numpy(), label=f"pred z[{dim}]")
        plt.title(f"{title} - dim {dim}")
        plt.legend()
        plt.grid(True)

    plt.tight_layout()

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Saved plot to {out_path}")
    else:
        plt.show()

def mse_by_horizon(target, pred):
    """
    MSE at each rollout timestep.

    target: (T, 32)
    pred:   (T, 32)

    returns:
        Tensor of shape (T,)
    """
    target = target.detach().cpu()
    pred = pred.detach().cpu()
    return ((target - pred) ** 2).mean(dim=-1)

@torch.no_grad()
def evaluate_teacher_forcing_dataset(
    model,
    dataset,
    device,
    num_sequences=None,
    indices=None,
    use_mean=True,
    temperature=1.0,
    return_individual_curves=True,
):
    """
    Valuta il teacher forcing su più sequenze del dataset.

    In teacher forcing il modello riceve sempre la sequenza vera:
        input_t = [z_t, action_t]

    e predice:
        target_t = z_{t+1}

    Parameters
    ----------
    model:
        Trained MDNRNN.
    dataset:
        CarRacingLatentSequenceDataset.
        Ogni item deve contenere:
            item["input"]   (T, 35)
            item["target"]  (T, 32)
    device:
        torch device.
    num_sequences:
        Numero di sequenze da valutare.
        Se None, usa tutti gli indici selezionati.
    indices:
        Lista opzionale di indici del dataset da valutare.
        Se None, usa range(len(dataset)).
    use_mean:
        Se True, usa la media della mixture.
        Se False, campiona dalla mixture.
    temperature:
        Temperatura di sampling, usata solo se use_mean=False.
    return_individual_curves:
        Se True, restituisce anche la curva MSE per ogni sequenza.

    Returns
    -------
    results: dict
        {
            "mean_mse": float,
            "std_mse": float,
            "mse_per_sequence": Tensor (N,),
            "mean_mse_by_horizon": Tensor (T,),
            "std_mse_by_horizon": Tensor (T,),
            "all_mse_by_horizon": Tensor (N, T) opzionale,
            "num_sequences": int,
        }
    """

    model.eval()

    if indices is None:
        indices = list(range(len(dataset)))
    else:
        indices = list(indices)

    if num_sequences is not None:
        indices = indices[:num_sequences]

    mse_per_sequence = []
    mse_curves = []

    for idx in tqdm(indices, desc="Evaluating teacher forcing"):
        item = dataset[idx]

        target, pred, mse = teacher_forcing_prediction(
            model=model,
            item=item,
            device=device,
            use_mean=use_mean,
            temperature=temperature,
        )

        err_t = mse_by_horizon(target, pred)  # (T,)

        mse_per_sequence.append(mse)
        mse_curves.append(err_t)

    mse_per_sequence = torch.tensor(mse_per_sequence, dtype=torch.float32)
    mse_curves = torch.stack(mse_curves, dim=0)  # (N, T)

    results = {
        "mean_mse": mse_per_sequence.mean().item(),
        "std_mse": mse_per_sequence.std().item(),
        "mse_per_sequence": mse_per_sequence,
        "mean_mse_by_horizon": mse_curves.mean(dim=0),
        "std_mse_by_horizon": mse_curves.std(dim=0),
        "num_sequences": len(indices),
    }

    if return_individual_curves:
        results["all_mse_by_horizon"] = mse_curves

    return results