import torch
from tqdm import tqdm

def mse_per_timestep(pred, target):
    """
    pred:   (T, 32)
    target: (T, 32)

    returns:
        (T,)
    """
    return ((pred - target) ** 2).mean(dim=-1)

def summarize_errors(errors):
    """
    errors: list of tensors (T,)

    returns:
        mean: (T,)
        std:  (T,)
        scalar_mean: float
    """
    errors = torch.stack(errors, dim=0)  # (N, T)
    return {
        "mean": errors.mean(dim=0),
        "std": errors.std(dim=0),
        "scalar_mean": errors.mean().item(),
    }

@torch.no_grad()
def mdn_rnn_teacher_forcing_with_memory(
    model,
    item,
    device,
):
    """
    MDN-RNN normale.

    Passa tutta la sequenza al modello.
    La LSTM costruisce h_t, c_t lungo la sequenza.

    input_t = [z_t vero, action_t vera]
    pred_t  = E[p(z_{t+1} | storia vera fino a t)]
    """
    x = item["input"].unsqueeze(0).to(device)    # (1, T, 35)
    target = item["target"].to(device)           # (T, 32)

    log_pi, mu, log_std, _ = model(x)

    pi = log_pi.exp()
    pred = (pi * mu).sum(dim=-1).squeeze(0)      # (T, 32)

    return target.detach().cpu(), pred.detach().cpu()

@torch.no_grad()
def mdn_rnn_teacher_forcing_reset_hidden(
    model,
    item,
    device,
):
    """
    MDN-RNN senza memoria.

    A ogni timestep passa solo x_t e resetta hidden=None.
    Quindi il modello predice z_{t+1} usando solo [z_t, action_t],
    senza storia precedente.
    """
    x = item["input"].to(device)                 # (T, 35)
    target = item["target"].to(device)           # (T, 32)

    T = x.shape[0]
    preds = []

    for t in range(T):
        x_t = x[t:t+1].unsqueeze(0)              # (1, 1, 35)

        # hidden=None a ogni step: memoria azzerata
        log_pi, mu, log_std, _ = model(x_t, hidden=None)

        pi = log_pi.exp()
        pred_t = (pi * mu).sum(dim=-1)           # (1, 1, 32)
        preds.append(pred_t.squeeze(0).squeeze(0).detach().cpu())

    pred = torch.stack(preds, dim=0)             # (T, 32)

    return target.detach().cpu(), pred

@torch.no_grad()
def transformer_teacher_forcing_context(
    model,
    item,
    device,
    context_len=64,
):
    """
    Transformer-M in teacher forcing con lunghezza di contesto variabile.

    context_len = 64:
        per predire a tempo t usa fino agli ultimi 64 input veri.

    context_len = 1:
        per predire a tempo t usa solo [z_t, action_t],
        quindi niente contesto temporale.
    """
    x = item["input"].to(device)                 # (T, 35)
    target = item["target"].to(device)           # (T, 32)

    T = x.shape[0]
    preds = []

    for t in range(T):
        start = max(0, t - context_len + 1)

        x_context = x[start:t+1]                 # (L, 35)
        x_context = x_context.unsqueeze(0)       # (1, L, 35)

        pred_seq, _ = model(x_context)              # (1, L, 32)

        # L'ultima posizione predice z_{t+1}
        pred_t = pred_seq[0, -1, :]              # (32,)
        preds.append(pred_t.detach().cpu())

    pred = torch.stack(preds, dim=0)             # (T, 32)

    return target.detach().cpu(), pred

@torch.no_grad()
def run_memory_ablation_experiment(
    rnn_model,
    transformer_model,
    dataset,
    device,
    num_sequences=200,
    transformer_context_full=64,
):
    rnn_memory_errors = []
    rnn_reset_errors = []

    transformer_full_errors = []
    transformer_ctx1_errors = []

    n = min(num_sequences, len(dataset))

    for idx in tqdm(range(n)):
        item = dataset[idx]

        # --- MDN-RNN con memoria ---
        target_rnn_mem, pred_rnn_mem = mdn_rnn_teacher_forcing_with_memory(
            model=rnn_model,
            item=item,
            device=device,
        )
        rnn_memory_errors.append(
            mse_per_timestep(pred_rnn_mem, target_rnn_mem)
        )

        # --- MDN-RNN reset hidden ---
        target_rnn_reset, pred_rnn_reset = mdn_rnn_teacher_forcing_reset_hidden(
            model=rnn_model,
            item=item,
            device=device,
        )
        rnn_reset_errors.append(
            mse_per_timestep(pred_rnn_reset, target_rnn_reset)
        )

        # --- Transformer context 64 ---
        target_tf_full, pred_tf_full = transformer_teacher_forcing_context(
            model=transformer_model,
            item=item,
            device=device,
            context_len=transformer_context_full,
        )
        transformer_full_errors.append(
            mse_per_timestep(pred_tf_full, target_tf_full)
        )

        # --- Transformer context 1 ---
        target_tf_1, pred_tf_1 = transformer_teacher_forcing_context(
            model=transformer_model,
            item=item,
            device=device,
            context_len=1,
        )
        transformer_ctx1_errors.append(
            mse_per_timestep(pred_tf_1, target_tf_1)
        )

    results = {
        "rnn_memory": summarize_errors(rnn_memory_errors),
        "rnn_reset": summarize_errors(rnn_reset_errors),
        "transformer_context_full": summarize_errors(transformer_full_errors),
        "transformer_context_1": summarize_errors(transformer_ctx1_errors),
    }

    return results

