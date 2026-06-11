import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

def plot_latent_comparison(target, pred, title, num_dims=6):
    """
    target: (T, 32)
    pred:   (T, 32)
    """
    target = target.detach().cpu()
    pred = pred.detach().cpu()

    dims = [0] + list(range(6, target.shape[-1], 6))

    plt.figure(figsize=(14, 2.5 * len(dims)))

    for i, dim in enumerate(dims):
        plt.subplot(len(dims), 1, i + 1)
        plt.plot(target[:, dim].numpy(), label=f"target z[{dim}]")
        plt.plot(pred[:, dim].numpy(), label=f"pred z[{dim}]")
        plt.title(f"{title} - latent dim {dim}")
        plt.legend()
        plt.grid(True)

    plt.tight_layout()
    plt.show()


def mse_by_horizon(target, pred):
        """
        target: (T, 32)
        pred:   (T, 32)
        """
        return ((target - pred) ** 2).mean(dim=-1)

@torch.no_grad()
def transformer_teacher_forcing_prediction_long(
    model,
    item,
    device,
    max_context=None,
):
    """
    Teacher forcing per Transformer-M su sequenze anche più lunghe di model.config.seq_len.

    Per ogni tempo t:
        input_context = x[max(0, t-max_context+1):t+1]
        pred_t = Transformer(input_context)[-1]

    Returns
    -------
    target_cpu: Tensor (T, 32)
    pred_cpu: Tensor (T, 32)
    mse: float
    """

    model.eval()

    x_full = item["input"].to(device)       # (T, 35)
    target = item["target"].to(device)      # (T, 32)

    T = x_full.shape[0]

    if max_context is None:
        max_context = model.config.seq_len  # di solito 64

    preds = []

    for t in range(T):
        start = max(0, t - max_context + 1)

        x_context = x_full[start:t+1].unsqueeze(0)   # (1, L, 35), L <= 64

        pred_context, _ = model(x_context)           # (1, L, 32)

        pred_t = pred_context[0, -1, :]              # (32,)
        preds.append(pred_t)

    pred = torch.stack(preds, dim=0)                 # (T, 32)

    mse = torch.mean((pred - target) ** 2).item()

    target_cpu = target.detach().cpu()
    pred_cpu = pred.detach().cpu()

    return target_cpu, pred_cpu, mse

@torch.no_grad()
def analyze_transformer_teacher_forcing_over_time(
    model,
    dataset,
    device,
    num_sequences=200,
):
    """
    Analizza le prestazioni del Transformer-M in teacher forcing,
    mediando su più sequenze.

    Per ogni sequenza:
        input_t = [z_t vero, action_t vera]
        target_t = z_{t+1} vero

    Restituisce metriche medie per timestep.

    A differenza della MDN-RNN, il Transformer non ha h_t e c_t ricorrenti.
    Qui analizziamo:
        - MSE per timestep
        - norma del vettore predetto
        - norma del target
        - norma della rappresentazione contestuale Transformer
    """

    model.eval()

    mse_per_t = []
    pred_norm_per_t = []
    target_norm_per_t = []
    feature_norm_per_t = []

    n = min(num_sequences, len(dataset))

    for idx in tqdm(range(n)):
        item = dataset[idx]

        x = item["input"].unsqueeze(0).to(device)   # (1, T, 35)
        target = item["target"].to(device)          # (T, 32)

        pred, features = model(x)

        pred = pred.squeeze(0)                      # (T, 32)
        features = features.squeeze(0)              # (T, d_model)

        mse_t = ((pred - target) ** 2).mean(dim=-1)        # (T,)

        pred_norm_t = torch.linalg.norm(pred, dim=-1)      # (T,)
        target_norm_t = torch.linalg.norm(target, dim=-1)  # (T,)
        feature_norm_t = torch.linalg.norm(features, dim=-1)  # (T,)

        mse_per_t.append(mse_t.detach().cpu())
        pred_norm_per_t.append(pred_norm_t.detach().cpu())
        target_norm_per_t.append(target_norm_t.detach().cpu())
        feature_norm_per_t.append(feature_norm_t.detach().cpu())

    mse_per_t = torch.stack(mse_per_t, dim=0)                  # (N, T)
    pred_norm_per_t = torch.stack(pred_norm_per_t, dim=0)
    target_norm_per_t = torch.stack(target_norm_per_t, dim=0)
    feature_norm_per_t = torch.stack(feature_norm_per_t, dim=0)

    metrics = {
        "mse_mean": mse_per_t.mean(dim=0),
        "mse_std": mse_per_t.std(dim=0),

        "pred_norm_mean": pred_norm_per_t.mean(dim=0),
        "pred_norm_std": pred_norm_per_t.std(dim=0),

        "target_norm_mean": target_norm_per_t.mean(dim=0),
        "target_norm_std": target_norm_per_t.std(dim=0),

        "feature_norm_mean": feature_norm_per_t.mean(dim=0),
        "feature_norm_std": feature_norm_per_t.std(dim=0),
    }

    return metrics

@torch.no_grad()
def evaluate_transformer_teacher_forcing_dataset(
    model,
    dataset,
    device,
    num_sequences=None,
    indices=None,
    return_individual_curves=True,
):
    """
    Valuta il Transformer-M in teacher forcing su più sequenze.

    Returns
    -------
    results: dict
        {
            "mean_mse": float,
            "std_mse": float,
            "mse_per_sequence": Tensor (N,),
            "mean_mse_by_horizon": Tensor (T,),
            "std_mse_by_horizon": Tensor (T,),
            "all_mse_by_horizon": Tensor (N, T), opzionale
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

    for idx in tqdm(indices, desc="Evaluating Transformer teacher forcing"):
        item = dataset[idx]

        target, pred, mse = transformer_teacher_forcing_prediction_long(
            model=model,
            item=item,
            device=device,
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