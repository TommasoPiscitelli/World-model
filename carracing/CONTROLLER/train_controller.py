import argparse
import json
import sys
from pathlib import Path
import time

import numpy as np
import torch

# Per riusare gli optimizer evolutivi originali in carracing/es.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_CARRACING_DIR = PROJECT_ROOT / "carracing"

if str(ORIGINAL_CARRACING_DIR) not in sys.path:
    sys.path.append(str(ORIGINAL_CARRACING_DIR))

from es import CMAES, SimpleGA, OpenES, PEPG

from CONTROLLER.world_model import WorldModelController, simulate


def make_es(
    optimizer_name,
    num_params,
    population,
    sigma_init,
    sigma_decay,
    antithetic=True,
    init_params=None,
):
    """
    Crea optimizer evolutivo, seguendo la logica del train.py originale.
    """
    if optimizer_name == "ga":
        return SimpleGA(
            num_params,
            sigma_init=sigma_init,
            sigma_decay=sigma_decay,
            sigma_limit=0.02,
            elite_ratio=0.1,
            weight_decay=0.005,
            popsize=population,
        )

    if optimizer_name == "cma":
        es = CMAES(
            num_params,
            sigma_init=sigma_init,
            popsize=population,
        )

        if init_params is not None:
            import cma

            init_params = np.asarray(init_params, dtype=np.float32)

            es.es = cma.CMAEvolutionStrategy(
                init_params,
                sigma_init,
                {
                    "popsize": population,
                },
            )

        return es

    if optimizer_name == "pepg":
        return PEPG(
            num_params,
            sigma_init=sigma_init,
            sigma_decay=sigma_decay,
            sigma_alpha=0.20,
            sigma_limit=0.02,
            learning_rate=0.01,
            learning_rate_decay=1.0,
            learning_rate_limit=0.01,
            weight_decay=0.005,
            popsize=population,
        )

    if optimizer_name == "openes":
        return OpenES(
            num_params,
            sigma_init=sigma_init,
            sigma_decay=sigma_decay,
            sigma_limit=0.02,
            learning_rate=0.01,
            learning_rate_decay=1.0,
            learning_rate_limit=0.01,
            antithetic=antithetic,
            weight_decay=0.005,
            popsize=population,
        )

    raise ValueError(f"Unknown optimizer: {optimizer_name}")


def evaluate_solution(
    model,
    weights,
    seed,
    num_episode,
    max_len,
    batch_mode="mean",
):
    """
    Valuta un singolo vettore di parametri del controller.
    """
    model.set_model_params(weights)

    reward_list, timestep_list = simulate(
        model=model,
        train_mode=True,
        render_mode=False,
        num_episode=num_episode,
        seed=seed,
        max_len=max_len,
    )

    if batch_mode == "min":
        reward = float(np.min(reward_list))
    else:
        reward = float(np.mean(reward_list))

    timesteps = float(np.mean(timestep_list))

    return reward, timesteps


def evaluate_batch(
    model,
    solutions,
    seeds,
    num_episode,
    max_len,
    batch_mode="mean",
):
    """
    Versione seriale del lavoro che nel codice originale era distribuito con MPI.
    """
    rewards = []
    timesteps = []

    for weights, seed in zip(solutions, seeds):
        reward, t = evaluate_solution(
            model=model,
            weights=weights,
            seed=seed,
            num_episode=num_episode,
            max_len=max_len,
            batch_mode=batch_mode,
        )

        rewards.append(reward)
        timesteps.append(t)

    return np.array(rewards, dtype=np.float32), np.array(timesteps, dtype=np.float32)

def load_controller_params(path):
    with open(path, "r") as f:
        data = json.load(f)

    if "params" in data:
        return np.array(data["params"], dtype=np.float32)

    if "best_params" in data:
        return np.array(data["best_params"], dtype=np.float32)

    raise ValueError(f"No params found in {path}")

def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        json.dump(obj, f, sort_keys=False, indent=2)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("Using device:", device)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    model = WorldModelController(
        vae_checkpoint=args.vae_checkpoint,
        mdn_checkpoint=args.mdn_checkpoint,
        device=device,
        env_name=args.env_name,
        render_mode=None,
        use_mu=True,
    )

    model.make_env()

    num_params = model.param_count

    print("controller param_count:", num_params)

    population = args.population
    
    init_params = None

    if args.init_controller is not None:
        with open(args.init_controller, "r") as f:
            data = json.load(f)

        if "params" in data:
            init_params = np.array(data["params"], dtype=np.float32)
        elif "best_params" in data:
            init_params = np.array(data["best_params"], dtype=np.float32)
        else:
            raise ValueError(f"No params found in {args.init_controller}")

        if init_params.shape[0] != num_params:
            raise ValueError(
                f"Expected {num_params} params, got {init_params.shape[0]}"
            )

        print(f"Loaded init controller from {args.init_controller}")
        print("init params norm:", np.linalg.norm(init_params))

    else:
        init_params = np.zeros(num_params, dtype=np.float32)

        # For a final Linear(input_dim, 3), the last 3 parameters are the action biases:
        # steering, gas, brake.
        # This avoids the bad default sigmoid(0)=0.5 for both gas and brake.
        init_params[-3:] = np.array([0.0, -1.0, -4.0], dtype=np.float32)

        print("Using hand-designed controller initial action bias:")
        print("  steer bias = 0.0  -> tanh(0) ~= 0")
        print("  gas bias   = -1.0 -> sigmoid(-1) ~= 0.27")
        print("  brake bias = -4.0 -> sigmoid(-4) ~= 0.018")
        print("init params norm:", np.linalg.norm(init_params))    
    
    es = make_es(
        optimizer_name=args.optimizer,
        num_params=num_params,
        population=population,
        sigma_init=args.sigma_init,
        sigma_decay=args.sigma_decay,
        antithetic=args.antithetic,
        init_params=init_params,
    )

    if init_params is not None:
        current = np.asarray(es.current_param(), dtype=np.float32)

        print("es current norm:", np.linalg.norm(current))
        print("max abs diff init/current:", np.max(np.abs(init_params - current)))
    
    rng = np.random.default_rng(args.seed_start)

    best_eval_reward = -1e9
    best_params = None

    history = []
    eval_history = []

    max_len = args.max_len

    start_time = time.time()

    for iteration in range(1, args.num_iterations + 1):
        solutions = es.ask()

        if args.antithetic and population % 2 == 0:
            half = population // 2
            seeds_half = rng.integers(0, 2**31 - 1, size=half).tolist()
            seeds = seeds_half + seeds_half
        else:
            seeds = rng.integers(0, 2**31 - 1, size=population).tolist()

        rewards, timesteps = evaluate_batch(
            model=model,
            solutions=solutions,
            seeds=seeds,
            num_episode=args.num_episode,
            max_len=max_len,
            batch_mode=args.batch_mode,
        )

        es.tell(rewards)

        es_result = es.result()
        current_best_params = es_result[0]
        historical_best_reward = float(es_result[1])
        current_batch_best_reward = float(es_result[2])

        avg_reward = float(np.mean(rewards))
        std_reward = float(np.std(rewards))
        min_reward = float(np.min(rewards))
        max_reward = float(np.max(rewards))
        mean_t = float(np.mean(timesteps))

        elapsed = int(time.time() - start_time)

        record = {
            "iteration": iteration,
            "elapsed_sec": elapsed,
            "avg_reward": avg_reward,
            "std_reward": std_reward,
            "min_reward": min_reward,
            "max_reward": max_reward,
            "historical_best_reward": historical_best_reward,
            "current_batch_best_reward": current_batch_best_reward,
            "mean_timesteps": mean_t,
            "sigma": float(es.rms_stdev()) if hasattr(es, "rms_stdev") else None,
        }

        history.append(record)

        print(record)

        # Salva parametri correnti della distribuzione ES
        current_params = np.array(es.current_param()).round(4).tolist()

        save_json(
            save_dir / "controller_current.json",
            {
                "params": current_params,
                "iteration": iteration,
                "avg_reward": avg_reward,
            },
        )

        save_json(save_dir / "history.json", history)

        # Valutazione periodica senza max_len
        if iteration % args.eval_every == 0:
            eval_params = np.array(es.current_param()).round(4)

            eval_solutions = [eval_params for _ in range(args.eval_population)]
            eval_seeds = list(range(args.eval_population))

            eval_rewards, eval_timesteps = evaluate_batch(
                model=model,
                solutions=eval_solutions,
                seeds=eval_seeds,
                num_episode=1,
                max_len=-1,
                batch_mode="mean",
            )

            eval_reward = float(np.mean(eval_rewards))

            if eval_reward > best_eval_reward:
                best_eval_reward = eval_reward
                best_params = eval_params.tolist()

                save_json(
                    save_dir / "controller_best.json",
                    {
                        "params": best_params,
                        "best_eval_reward": best_eval_reward,
                        "iteration": iteration,
                    },
                )

            eval_record = {
                "iteration": iteration,
                "eval_reward": eval_reward,
                "best_eval_reward": best_eval_reward,
            }

            eval_history.append(eval_record)
            save_json(save_dir / "eval_history.json", eval_history)

            print("EVAL:", eval_record)

    model.close()

    print("Training finished.")
    print("best_eval_reward:", best_eval_reward)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--init-controller", type=str, default=None)
    parser.add_argument("--vae-checkpoint", type=str, default="checkpoints/vae_full/vae.pt")
    parser.add_argument("--mdn-checkpoint", type=str, default="checkpoints/mdn_rnn_full_vae_epoch4/mdn_rnn.pt")

    parser.add_argument("--save-dir", type=str, default="checkpoints/controller_es_full_vae_epoch4")
    parser.add_argument("--env-name", type=str, default="CarRacing-v2")

    parser.add_argument("--optimizer", type=str, default="cma", choices=["cma", "pepg", "openes", "ga"])

    parser.add_argument("--population", type=int, default=64)
    parser.add_argument("--num-iterations", type=int, default=1000)

    parser.add_argument("--num-episode", type=int, default=1)
    parser.add_argument("--batch-mode", type=str, default="mean", choices=["mean", "min"])

    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-population", type=int, default=16)

    parser.add_argument("--max-len", type=int, default=-1)

    parser.add_argument("--sigma-init", type=float, default=0.1)
    parser.add_argument("--sigma-decay", type=float, default=0.999)

    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--antithetic", action="store_true")

    parser.add_argument("--cpu", action="store_true")

    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())