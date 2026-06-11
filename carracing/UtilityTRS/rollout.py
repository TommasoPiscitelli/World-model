import torch
from tqdm import tqdm

@torch.no_grad()
def transformer_autoregressive_rollout(
    model,
    item,
    device,
    context_len=64,
):
    """
    Rollout autoregressivo per Transformer-M.

    Parte da z_0 vero.
    A ogni passo:
        input sequence = [z_pred/history, action]
        model predice il prossimo z
        uso la predizione come prossimo z

    model:
        TransformerM addestrato.
    item:
        elemento di CarRacingLatentSequenceDataset.
    context_len:
        lunghezza massima del contesto passato al Transformer.

    Returns:
        target: (T, 32)
        pred:   (T, 32)
        mse:    float
    """

    true_latent = item["latent"].to(device)      # (T, 32)
    target = item["target"].to(device)           # (T, 32)
    actions = item["action"].to(device)          # (T, 3)

    T = true_latent.shape[0]

    # Parto dallo stato vero z_0
    z_history = [true_latent[0]]
    preds = []

    for t in range(T):
        # Uso le azioni vere fino al tempo t.
        # La sequenza di input deve essere [z_i, a_i].
        start = max(0, len(z_history) - context_len)

        z_context = torch.stack(z_history[start:], dim=0)        # (L, 32)

        # Azioni corrispondenti agli stati nel contesto.
        # Se z_context contiene z_0,...,z_t, servono a_0,...,a_t.
        action_start = start
        action_end = action_start + z_context.shape[0]
        a_context = actions[action_start:action_end]             # (L, 3)

        x_context = torch.cat([z_context, a_context], dim=-1)    # (L, 35)
        x_context = x_context.unsqueeze(0)                       # (1, L, 35)

        pred_seq, _ = model(x_context)                              # (1, L, 32)

        # L'ultima posizione predice il prossimo stato.
        z_next = pred_seq[0, -1, :]                               # (32,)

        preds.append(z_next.detach().cpu())

        # Autoregressivo: aggiungo la predizione alla storia.
        z_history.append(z_next.detach())

    pred = torch.stack(preds, dim=0)                              # (T, 32)
    target_cpu = target.detach().cpu()

    mse = torch.mean((pred - target_cpu) ** 2).item()

    return target_cpu, pred, mse

def mse_by_horizon(target, pred):
    """
    MSE per timestep.

    target: (T, 32)
    pred:   (T, 32)

    returns:
        Tensor shape (T,)
    """
    target = target.detach().cpu()
    pred = pred.detach().cpu()

    return ((target - pred) ** 2).mean(dim=-1)


@torch.no_grad()
def evaluate_transformer_rollout_dataset(
    model,
    dataset,
    device,
    context_len=64,
    num_sequences=None,
    indices=None,
    return_individual_curves=True,
):
    """
    Valuta il Transformer-M in rollout autoregressivo su più sequenze.

    Parameters
    ----------
    context_len:
        Lunghezza massima della finestra di contesto del Transformer.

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
            "context_len": int,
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

    for idx in tqdm(indices, desc=f"Evaluating Transformer rollout context={context_len}"):
        item = dataset[idx]

        target, pred, mse = transformer_autoregressive_rollout(
            model=model,
            item=item,
            device=device,
            context_len=context_len,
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
        "context_len": context_len,
    }

    if return_individual_curves:
        results["all_mse_by_horizon"] = mse_curves

    return results