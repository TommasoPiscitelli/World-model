import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from latent_dataset import CarRacingLatentSequenceDataset
from carracing_torch.MDNRNN.mdn_rnn import MDNRNN, MDNRNNConfig, mdn_loss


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

    config = MDNRNNConfig(
        input_size=args.input_size,
        output_size=args.output_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_mixtures=args.num_mixtures,
        dropout=args.dropout,
    )

    model = MDNRNN(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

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

    try:
        for epoch in range(start_epoch, args.num_epochs):
            model.train()
            epoch_loss = 0.0

            pbar = tqdm(loader, desc=f"epoch {epoch + 1}/{args.num_epochs}")

            for batch in pbar:
                x = batch["input"].to(device)
                target = batch["target"].to(device)

                log_pi, mu, log_std, _ = model(x)
                loss = mdn_loss(log_pi, mu, log_std, target)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

                global_step += 1
                epoch_loss += loss.item()

                pbar.set_postfix(loss=f"{loss.item():.4f}")

                if global_step % args.log_every == 0:
                    print(
                        f"epoch={epoch + 1} "
                        f"step={global_step} "
                        f"loss={loss.item():.4f}"
                    )

                if global_step % args.save_every == 0:
                    save_checkpoint(
                        model=model,
                        optimizer=optimizer,
                        config=config,
                        args=args,
                        global_step=global_step,
                        epoch=epoch,
                        path=save_dir / "mdn_rnn.pt",
                    )
                    print(f"Saved checkpoint to {save_dir / 'mdn_rnn.pt'}")

            avg_loss = epoch_loss / max(1, len(loader))
            print(f"epoch={epoch + 1} avg_loss={avg_loss:.4f}")

            epoch_path = save_dir / f"mdn_rnn_epoch_{epoch + 1:02d}.pt"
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
            path=save_dir / "mdn_rnn.pt",
        )
        print(f"Saved MDN-RNN to {save_dir / 'mdn_rnn.pt'}")

    except KeyboardInterrupt:
        interrupt_path = save_dir / "mdn_rnn_interrupted.pt"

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
    parser.add_argument("--latent-dir", type=str, default="../carracing/latent_test")
    parser.add_argument("--save-dir", type=str, default="checkpoints/mdn_rnn")

    parser.add_argument("--latent-key", type=str, default="mu", choices=["mu", "z"])
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--max-files", type=int, default=None)

    parser.add_argument("--input-size", type=int, default=35)
    parser.add_argument("--output-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--num-mixtures", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.0)

    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=2)

    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=500)

    parser.add_argument("--cpu", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())