import argparse
import json
import time
from pathlib import Path

import cma
import numpy as np
import torch

from CONTROLLER.world_model_transformer import WorldModelTransformerController


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_controller_params(path):
    """
    Load controller parameters from .json or .pt/.pth.
    """
    path = Path(path)

    if path.suffix == ".json":
        with open(path, "r") as f:
            data = json.load(f)

        if isinstance(data, list):
            return np.array(data, dtype=np.float32)

        if isinstance(data, dict):
            for key in ["best_params", "controller_params", "params", "solution"]:
                if key in data:
                    return np.array(data[key], dtype=np.float32)

        raise ValueError(f"Unrecognized JSON controller format: {path}")

    elif path.suffix in [".pt", ".pth"]:
        ckpt = torch.load(path, map_location="cpu")

        if isinstance(ckpt, dict):
            for key in ["best_params", "controller_params", "params", "solution"]:
                if key in ckpt:
                    value = ckpt[key]
                    if isinstance(value, torch.Tensor):
                        return value.detach().cpu().numpy().astype(np.float32)
                    return np.array(value, dtype=np.float32)

        if isinstance(ckpt, torch.Tensor):
            return ckpt.detach().cpu().numpy().astype(np.float32)

        raise ValueError(f"Unrecognized checkpoint format: {path}")

    else:
        raise ValueError(f"Unsupported extension: {path.suffix}")


@torch.no_grad()
def rollout_episode(model, seed, max_len=1000):
    """
    Rollout in real CarRacing environment using VAE + Transformer-M memory.
    """
    model.reset()

    reset_out = model.env.reset(seed=int(seed))
    if isinstance(reset_out, tuple):
        obs, info = reset_out
    else:
        obs = reset_out

    total_reward = 0.0
    timesteps = 0

    for t in range(max_len):
        z = model.encode_obs(obs)

        action = model.get_action(z)
        
        action = np.asarray(action, dtype=np.float32)
        action = np.nan_to_num(action, nan=0.0, posinf=1.0, neginf=-1.0)
        
        steer = float(np.clip(action[0], -1.0, 1.0))
        gas = float(np.clip(action[1], 0.0, 1.0))
        brake = float(np.clip(action[2], 0.0, 1.0))

        step_out = model.env.step([steer, gas, brake])
        
        if len(step_out) == 5:
            obs, reward, terminated, truncated, info = step_out
            done = terminated or truncated
        else:
            obs, reward, done, info = step_out

        total_reward += float(reward)
        timesteps += 1

        # Transformer memory update:
        # after choosing action_t, add [z_t, action_t] to context buffer.
        model.update_context(z, action)

        if done:
            break

    return total_reward, timesteps


@torch.no_grad()
def evaluate_params(model, params, seeds, max_len=1000):
    """
    Evaluate one controller parameter vector over multiple seeds.
    """
    model.set_model_params(params)

    rewards = []
    timesteps = []

    for seed in seeds:
        r, t = rollout_episode(
            model=model,
            seed=seed,
            max_len=max_len,
        )
        rewards.append(r)
        timesteps.append(t)

    rewards = np.array(rewards, dtype=np.float32)
    timesteps = np.array(timesteps, dtype=np.float32)

    return {
        "reward_mean": float(rewards.mean()),
        "reward_std": float(rewards.std()),
        "reward_min": float(rewards.min()),
        "reward_max": float(rewards.max()),
        "timesteps_mean": float(timesteps.mean()),
    }


def save_controller(path, params, metadata):
    obj = dict(metadata)
    obj["best_params"] = np.asarray(params, dtype=np.float32).tolist()
    save_json(obj, path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--vae-checkpoint",
        type=str,
        default="checkpoints/vae_full/vae.pt",
    )
    parser.add_argument(
        "--transformer-checkpoint",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        required=True,
    )

    parser.add_argument("--optimizer", type=str, default="cma")
    parser.add_argument("--population", type=int, default=32)
    parser.add_argument("--num-iterations", type=int, default=500)
    parser.add_argument("--num-episode", type=int, default=1)
    parser.add_argument("--max-len", type=int, default=1000)

    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-population", type=int, default=8)

    parser.add_argument("--sigma-init", type=float, default=0.03)
    parser.add_argument("--init-controller", type=str, default=None)

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")

    args = parser.parse_args()

    if args.optimizer.lower() != "cma":
        raise ValueError("Only --optimizer cma is currently supported.")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )

    print("Using device:", device)

    rng = np.random.default_rng(args.seed)

    model = WorldModelTransformerController(
        vae_checkpoint=args.vae_checkpoint,
        transformer_checkpoint=args.transformer_checkpoint,
        device=device,
        render_mode=None,
    )

    model.make_env()

    param_count = model.param_count
    print("controller param_count:", param_count)

    if args.init_controller is not None:
        init_params = load_controller_params(args.init_controller)
        print(f"Loaded init controller from {args.init_controller}")
        print("init params shape:", init_params.shape)
        print("init params norm:", float(np.linalg.norm(init_params)))

        if init_params.shape[0] != param_count:
            raise ValueError(
                f"Init controller has {init_params.shape[0]} params, "
                f"but Transformer controller expects {param_count}."
            )

        x0 = init_params.astype(np.float64)
    else:
        x0 = np.zeros(param_count, dtype=np.float64)

        # For a final Linear(input_dim, 3), the last 3 parameters are the action biases:
        # steering, gas, brake.
        # This avoids the bad default sigmoid(0)=0.5 for both gas and brake.
        x0[-3:] = np.array([0.0, -1.0, -4.0], dtype=np.float64)

        print("Using hand-designed Transformer-controller initial action bias:")
        print("  steer bias = 0.0  -> tanh(0) ~= 0")
        print("  gas bias   = -1.0 -> sigmoid(-1) ~= 0.27")
        print("  brake bias = -4.0 -> sigmoid(-4) ~= 0.018")
        print("init params norm:", float(np.linalg.norm(x0)))

    es = cma.CMAEvolutionStrategy(
        x0,
        args.sigma_init,
        {
            "popsize": args.population,
            "seed": int(rng.integers(0, 1_000_000)),
        },
    )

    print("es current norm:", float(np.linalg.norm(es.mean)))
    if args.init_controller is not None:
        print("max abs diff init/current:", float(np.max(np.abs(x0 - es.mean))))

    history = []
    eval_history = []

    best_eval_reward = -np.inf
    best_eval_params = None

    historical_best_reward = -np.inf
    historical_best_params = None

    start_time = time.time()

    try:
        for iteration in range(1, args.num_iterations + 1):
            solutions = es.ask()

            rewards = []
            episode_lengths = []

            current_batch_best_reward = -np.inf
            current_batch_best_params = None

            for params in solutions:
                # Each candidate is evaluated over num_episode environment seeds.
                seeds = rng.integers(0, 1_000_000, size=args.num_episode)

                eval_result = evaluate_params(
                    model=model,
                    params=np.asarray(params, dtype=np.float32),
                    seeds=seeds,
                    max_len=args.max_len,
                )

                reward = eval_result["reward_mean"]
                rewards.append(reward)
                episode_lengths.append(eval_result["timesteps_mean"])

                if reward > current_batch_best_reward:
                    current_batch_best_reward = reward
                    current_batch_best_params = np.asarray(params, dtype=np.float32)

                if reward > historical_best_reward:
                    historical_best_reward = reward
                    historical_best_params = np.asarray(params, dtype=np.float32)

            rewards = np.array(rewards, dtype=np.float32)
            episode_lengths = np.array(episode_lengths, dtype=np.float32)

            # CMA-ES minimizes, so we pass negative rewards.
            es.tell(solutions, (-rewards).tolist())

            current_mean = np.asarray(es.mean, dtype=np.float32)

            elapsed_sec = int(time.time() - start_time)

            row = {
                "iteration": iteration,
                "elapsed_sec": elapsed_sec,
                "avg_reward": float(rewards.mean()),
                "std_reward": float(rewards.std()),
                "min_reward": float(rewards.min()),
                "max_reward": float(rewards.max()),
                "historical_best_reward": float(historical_best_reward),
                "current_batch_best_reward": float(current_batch_best_reward),
                "mean_timesteps": float(episode_lengths.mean()),
                "sigma": float(es.sigma),
            }

            history.append(row)
            print(row, flush=True)

            save_json(history, save_dir / "history.json")

            save_controller(
                save_dir / "controller_current.json",
                current_mean,
                metadata={
                    "iteration": iteration,
                    "type": "current_mean",
                    "controller_param_count": param_count,
                    "model_type": "transformer",
                    "transformer_checkpoint": args.transformer_checkpoint,
                    "vae_checkpoint": args.vae_checkpoint,
                },
            )

            if historical_best_params is not None:
                save_controller(
                    save_dir / "controller_best_train_candidate.json",
                    historical_best_params,
                    metadata={
                        "iteration": iteration,
                        "type": "best_train_candidate",
                        "historical_best_reward": float(historical_best_reward),
                        "controller_param_count": param_count,
                        "model_type": "transformer",
                        "transformer_checkpoint": args.transformer_checkpoint,
                        "vae_checkpoint": args.vae_checkpoint,
                    },
                )

            if iteration % args.eval_every == 0:
                eval_seeds = rng.integers(
                    0,
                    1_000_000,
                    size=args.eval_population,
                )

                eval_result = evaluate_params(
                    model=model,
                    params=current_mean,
                    seeds=eval_seeds,
                    max_len=args.max_len,
                )

                eval_reward = eval_result["reward_mean"]

                if eval_reward > best_eval_reward:
                    best_eval_reward = eval_reward
                    best_eval_params = current_mean.copy()

                    save_controller(
                        save_dir / "controller_best.json",
                        best_eval_params,
                        metadata={
                            "iteration": iteration,
                            "type": "best_eval_mean",
                            "eval_reward": float(eval_reward),
                            "best_eval_reward": float(best_eval_reward),
                            "eval_population": args.eval_population,
                            "controller_param_count": param_count,
                            "model_type": "transformer",
                            "transformer_checkpoint": args.transformer_checkpoint,
                            "vae_checkpoint": args.vae_checkpoint,
                        },
                    )

                eval_row = {
                    "iteration": iteration,
                    "eval_reward": float(eval_reward),
                    "best_eval_reward": float(best_eval_reward),
                    "eval_reward_std": float(eval_result["reward_std"]),
                    "eval_reward_min": float(eval_result["reward_min"]),
                    "eval_reward_max": float(eval_result["reward_max"]),
                    "eval_mean_timesteps": float(eval_result["timesteps_mean"]),
                }

                eval_history.append(eval_row)
                print("EVAL:", eval_row, flush=True)

                save_json(eval_history, save_dir / "eval_history.json")

    finally:
        if model.env is not None:
            model.env.close()

    print("Training finished.")
    print("best_eval_reward:", best_eval_reward)


if __name__ == "__main__":
    main()