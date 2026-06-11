import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from latent_dataset import CarRacingLatentSequenceDataset
from carracing_torch.TRASFORMER.transformer_m import TransformerM, TransformerMConfig, transformer_m_loss


def save_checkpoint(model, optimizer, config, args, global_step, epoch, path):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config.__dict__,
            "args": vars(args),
            "global_step": global_step,
            "epoch": epoch,
        },
        path,
    )


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")

    dataset = CarRacingLatentSequenceDataset(
        latent_dir=args.latent_dir,
        latent_key=args.latent_key,
        seq_len=args.seq_len,
        stride=args.stride,
        max_files=args.max_files,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    config = TransformerMConfig(
        input_size=args.input_size,
        output_size=args.output_size,
        seq_len=args.seq_len,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
    )

    model = TransformerM(config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    start_epoch = 0

    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device)

        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

        global_step = ckpt.get("global_step", 0)
        start_epoch = ckpt.get("epoch", 0)

        print(f"Resumed from {args.resume}")
        print(f"global_step={global_step}, start_epoch={start_epoch}")

    print("num sequences:", len(dataset))
    print("num batches per epoch:", len(loader))
    print("model config:", config)

    try:
        for epoch in range(start_epoch, args.num_epochs):
            model.train()
            epoch_loss = 0.0

            pbar = tqdm(loader, desc=f"epoch {epoch + 1}/{args.num_epochs}")

            for batch in pbar:
                x = batch["input"].to(device)       # (B, T, 35)
                target = batch["target"].to(device) # (B, T, 32)

                pred = model(x)                     # (B, T, 32)
                loss = transformer_m_loss(pred, target)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

                optimizer.step()

                global_step += 1
                epoch_loss += loss.item()

                pbar.set_postfix(loss=f"{loss.item():.6f}")

                if global_step % args.log_every == 0:
                    print(
                        f"epoch={epoch + 1} "
                        f"step={global_step} "
                        f"loss={loss.item():.6f}"
                    )

                if global_step % args.save_every == 0:
                    save_checkpoint(
                        model=model,
                        optimizer=optimizer,
                        config=config,
                        args=args,
                        global_step=global_step,
                        epoch=epoch,
                        path=save_dir / "transformer_m.pt",
                    )
                    print(f"Saved checkpoint to {save_dir / 'transformer_m.pt'}")

            avg_loss = epoch_loss / max(1, len(loader))
            print(f"epoch={epoch + 1} avg_loss={avg_loss:.6f}")

            epoch_path = save_dir / f"transformer_m_epoch_{epoch + 1:02d}.pt"
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                config=config,
                args=args,
                global_step=global_step,
                epoch=epoch + 1,
                path=epoch_path,
            )
            print(f"Saved epoch checkpoint to {epoch_path}")

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            config=config,
            args=args,
            global_step=global_step,
            epoch=args.num_epochs,
            path=save_dir / "transformer_m.pt",
        )
        print(f"Saved Transformer-M to {save_dir / 'transformer_m.pt'}")

    except KeyboardInterrupt:
        interrupt_path = save_dir / "transformer_m_interrupted.pt"

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            config=config,
            args=args,
            global_step=global_step,
            epoch=epoch,
            path=interrupt_path,
        )

        print(f"\nInterrupted. Saved checkpoint to {interrupt_path}")
        raise


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--resume", type=str, default=None)

    parser.add_argument("--latent-dir", type=str, default="../carracing/latent_full_vae_epoch4")
    parser.add_argument("--save-dir", type=str, default="checkpoints/transformer_m_full_vae_epoch4")

    parser.add_argument("--latent-key", type=str, default="mu", choices=["mu", "z"])
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--max-files", type=int, default=None)

    parser.add_argument("--input-size", type=int, default=35)
    parser.add_argument("--output-size", type=int, default=32)

    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--dim-feedforward", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=2)

    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=1000)

    parser.add_argument("--cpu", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())