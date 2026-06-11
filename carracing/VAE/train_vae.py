import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import CarRacingFrameDataset
from carracing_torch.VAE.vae import ConvVAE


def save_checkpoint(model, optimizer, args, global_step, epoch, path):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "global_step": global_step,
            "epoch": epoch,
            "args": vars(args),
        },
        path,
    )


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")

    dataset = CarRacingFrameDataset(
        record_dir=args.record_dir,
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

    model = ConvVAE(
        z_size=args.z_size,
        kl_tolerance=args.kl_tolerance,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    start_epoch = 0

    if args.resume is not None:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

        checkpoint = torch.load(resume_path, map_location=device)

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        global_step = checkpoint.get("global_step", 0)
        start_epoch = checkpoint.get("epoch", 0)

        print(f"Resumed from {resume_path}")
        print(f"global_step={global_step}, start_epoch={start_epoch}")

    checkpoint_path = save_dir / "vae.pt"

    try:
        for epoch in range(start_epoch, args.num_epochs):
            model.train()

            for batch in loader:
                batch = batch.to(device)

                recon, mu, logvar = model(batch)
                loss, recon_loss, kl_loss = model.loss(recon, batch, mu, logvar)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                global_step += 1

                if global_step % args.log_every == 0:
                    print(
                        f"epoch={epoch + 1} "
                        f"step={global_step} "
                        f"loss={loss.item():.4f} "
                        f"recon={recon_loss.item():.4f} "
                        f"kl={kl_loss.item():.4f}"
                    )

                if global_step % args.save_every == 0:
                    save_checkpoint(
                        model=model,
                        optimizer=optimizer,
                        args=args,
                        global_step=global_step,
                        epoch=epoch,
                        path=checkpoint_path,
                    )
                    print(f"Saved checkpoint to {checkpoint_path}")
        
            # === SAVE AT END OF EPOCH ===
            epoch_path = save_dir / f"vae_epoch_{epoch + 1:02d}.pt"

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            args=args,
            global_step=global_step,
            epoch=epoch + 1,
            path=epoch_path,
        )

        print(f"Saved epoch checkpoint to {epoch_path}")

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            args=args,
            global_step=global_step,
            epoch=args.num_epochs,
            path=checkpoint_path,
        )
        print(f"Saved VAE to {checkpoint_path}")

    except KeyboardInterrupt:
        interrupt_path = save_dir / "vae_interrupted.pt"
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            args=args,
            global_step=global_step,
            epoch=epoch,
            path=interrupt_path,
        )
        print(f"\nInterrupted. Saved checkpoint to {interrupt_path}")
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--record-dir", type=str, default="../carracing/record")
    parser.add_argument("--save-dir", type=str, default="checkpoints/vae")

    parser.add_argument("--z-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--kl-tolerance", type=float, default=0.5)

    parser.add_argument("--num-epochs", type=int, default=10)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)

    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=1000)

    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--cpu", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())