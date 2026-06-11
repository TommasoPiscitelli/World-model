from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import torch

from CONTROLLER.world_model_vae_only import WorldModelVAEOnlyController


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def reset_env(env, seed: int):
    out = env.reset(seed=int(seed))
    if isinstance(out, tuple):
        return out[0]
    return out


def step_env(env, action):
    out = env.step(action)
    if len(out) == 5:
        obs, reward, terminated, truncated, info = out
        done = terminated or truncated
    else:
        obs, reward, done, info = out
    return obs, float(reward), bool(done), info


@torch.no_grad()
def rollout_episode(
    model: WorldModelVAEOnlyController,
    params: np.ndarray,
    seed: int,
    max_len: int = 1000,
) -> Tuple[float, int]:
    if model.env is None:
        model.make_env()

    model.set_controller_params(params)
    model.reset_controller_state()

    obs = reset_env(model.env, seed)
    total_reward = 0.0
    t = 0

    while True:
        z = model.encode_obs(obs)
        action = model.get_action(z)
        obs, reward, done, _ = step_env(model.env, action)

        total_reward += reward
        t += 1

        if done:
            break
        if max_len is not None and max_len > 0 and t >= max_len:
            break

    return total_reward, t


def evaluate_params(
    model: WorldModelVAEOnlyController,
    params: np.ndarray,
    seed: int,
    num_episode: int = 1,
    max_len: int = 1000,
) -> Tuple[float, float]:
    rewards = []
    timesteps = []
    for j in range(num_episode):
        reward, steps = rollout_episode(
            model=model,
            params=params,
            seed=int(seed) + j,
            max_len=max_len,
        )
        rewards.append(reward)
        timesteps.append(steps)
    return float(np.mean(rewards)), float(np.mean(timesteps))


def evaluate_batch(
    model: WorldModelVAEOnlyController,
    solutions: Iterable[np.ndarray],
    seeds: Iterable[int],
    num_episode: int,
    max_len: int,
):
    rewards = []
    timesteps = []
    for params, seed in zip(solutions, seeds):
        r, t = evaluate_params(
            model=model,
            params=np.asarray(params, dtype=np.float32),
            seed=int(seed),
            num_episode=num_episode,
            max_len=max_len,
        )
        rewards.append(r)
        timesteps.append(t)
    return np.asarray(rewards, dtype=np.float32), np.asarray(timesteps, dtype=np.float32)


def load_init_params(path: str, expected_dim: int) -> np.ndarray:
    with open(path, "r") as f:
        data = json.load(f)

    if "params" in data:
        params = np.asarray(data["params"], dtype=np.float32)
    elif "best_params" in data:
        params = np.asarray(data["best_params"], dtype=np.float32)
    else:
        raise ValueError(f"No params or best_params found in {path}")

    if params.shape[0] != expected_dim:
        raise ValueError(f"Expected {expected_dim} params, got {params.shape[0]}")
    return params


def train(args):
    try:
        import cma
    except ImportError as exc:
        raise ImportError("This script needs the cma package. Install with: pip install cma") from exc

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("Using device:", device)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    model = WorldModelVAEOnlyController(
        vae_checkpoint=args.vae_checkpoint,
        device=device,
        env_name=args.env_name,
        render_mode=None,
        z_size=args.z_size,
        image_size=args.image_size,
        use_mu=not args.sample_z,
    )
    model.make_env()

    num_params = model.param_count
    print("controller type: VAE-only")
    print("controller input_dim:", model.controller_input_dim)
    print("controller param_count:", num_params)

    if args.init_controller is not None:
        x0 = load_init_params(args.init_controller, expected_dim=num_params)
        print(f"Loaded init controller from {args.init_controller}")
        print("init params norm:", float(np.linalg.norm(x0)))
    else:
        x0 = np.zeros(num_params, dtype=np.float32)

        # For Linear(32, 3), the last 3 parameters are the action biases:
        # steering, gas, brake.
        # This avoids the bad default sigmoid(0)=0.5 for both gas and brake.
        x0[-3:] = np.array([0.0, -1.0, -4.0], dtype=np.float32)

        print("Using hand-designed V-only initial action bias:")
        print("  steer bias = 0.0  -> tanh(0) ~= 0")
        print("  gas bias   = -1.0 -> sigmoid(-1) ~= 0.27")
        print("  brake bias = -4.0 -> sigmoid(-4) ~= 0.018")

    es = cma.CMAEvolutionStrategy(
        x0,
        args.sigma_init,
        {
            "popsize": args.population,
            "seed": args.seed,
            "verbose": -9,
        },
    )

    rng = np.random.default_rng(args.seed_start)

    best_eval_reward = -1e9
    best_params = None
    best_train_reward = -1e9
    best_train_params = None

    history = []
    eval_history = []
    start_time = time.time()

    for iteration in range(1, args.num_iterations + 1):
        solutions = es.ask()
        seeds = rng.integers(0, 2**31 - 1, size=len(solutions)).tolist()

        rewards, timesteps = evaluate_batch(
            model=model,
            solutions=solutions,
            seeds=seeds,
            num_episode=args.num_episode,
            max_len=args.max_len,
        )

        # cma minimizes; maximize reward by minimizing -reward.
        es.tell(solutions, (-rewards).tolist())

        idx_best = int(np.argmax(rewards))
        if float(rewards[idx_best]) > best_train_reward:
            best_train_reward = float(rewards[idx_best])
            best_train_params = np.asarray(solutions[idx_best], dtype=np.float32)
            save_json(
                save_dir / "controller_best_train_candidate.json",
                {
                    "params": best_train_params.round(4).tolist(),
                    "best_train_reward": best_train_reward,
                    "iteration": iteration,
                },
            )

        current_params = np.asarray(es.mean, dtype=np.float32)
        elapsed = int(time.time() - start_time)

        record = {
            "iteration": iteration,
            "elapsed_sec": elapsed,
            "avg_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "min_reward": float(np.min(rewards)),
            "max_reward": float(np.max(rewards)),
            "historical_best_reward": best_train_reward,
            "current_batch_best_reward": float(np.max(rewards)),
            "mean_timesteps": float(np.mean(timesteps)),
            "sigma": float(es.sigma),
        }
        history.append(record)
        print(record, flush=True)

        save_json(
            save_dir / "controller_current.json",
            {
                "params": current_params.round(4).tolist(),
                "iteration": iteration,
                "avg_reward": record["avg_reward"],
            },
        )
        save_json(save_dir / "history.json", history)

        if iteration % args.eval_every == 0:
            eval_params = np.asarray(es.mean, dtype=np.float32)
            eval_solutions = [eval_params for _ in range(args.eval_population)]
            eval_seeds = list(range(args.eval_population))
            
            print("eval params norm:", float(np.linalg.norm(eval_params)), flush=True)
            print("eval params first 5:", eval_params[:5], flush=True)
            eval_rewards, eval_timesteps = evaluate_batch(
                model=model,
                solutions=eval_solutions,
                seeds=eval_seeds,
                num_episode=1,
                max_len=args.eval_max_len,
            )

            eval_reward = float(np.mean(eval_rewards))
            eval_std = float(np.std(eval_rewards))

            if eval_reward > best_eval_reward:
                best_eval_reward = eval_reward
                best_params = eval_params.round(4).tolist()
                save_json(
                    save_dir / "controller_best.json",
                    {
                        "params": best_params,
                        "best_eval_reward": best_eval_reward,
                        "eval_std_reward": eval_std,
                        "iteration": iteration,
                    },
                )

            eval_record = {
                "iteration": iteration,
                "eval_reward": eval_reward,
                "eval_std_reward": eval_std,
                "best_eval_reward": best_eval_reward,
                "mean_timesteps": float(np.mean(eval_timesteps)),
            }
            eval_history.append(eval_record)
            save_json(save_dir / "eval_history.json", eval_history)
            print("EVAL:", eval_record, flush=True)

    model.close()
    print("Training finished.")
    print("best_eval_reward:", best_eval_reward)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--vae-checkpoint", type=str, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--env-name", type=str, default="CarRacing-v2")

    parser.add_argument("--z-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--sample-z", action="store_true")

    parser.add_argument("--optimizer", type=str, default="cma", choices=["cma"])
    parser.add_argument("--population", type=int, default=32)
    parser.add_argument("--num-iterations", type=int, default=500)
    parser.add_argument("--num-episode", type=int, default=1)
    parser.add_argument("--max-len", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-population", type=int, default=8)
    parser.add_argument("--eval-max-len", type=int, default=1000)
    parser.add_argument("--sigma-init", type=float, default=0.03)
    parser.add_argument("--init-controller", type=str, default=None)

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
