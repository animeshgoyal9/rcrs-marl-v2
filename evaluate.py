"""Evaluate a trained MAPPO checkpoint against baselines.

Protocol (the original only had GIFs and reward curves):
* N episodes on **held-out seeds** — a seed range disjoint from anything the
  VecEnv saw during training (training uses base_seed + env_idx*10000 + k).
* A second split on **held-out layouts** — a harder map distribution
  (more buildings, more initial fires) never seen in training.
* Baselines: uniform-random policy and a greedy nearest-fire heuristic.
* Metrics: mean episode team reward, buildings-saved %, fires-extinguished %,
  mean episode length. Writes ``results.json`` + a comparison plot.

Usage:
    python evaluate.py --checkpoint runs/run_XXX/checkpoint_final.pt --set eval.n_episodes=20
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from rcrs_marl.algos.mappo import MAPPO
from rcrs_marl.envs.rcrs_env import EnvConfig, RCRSMultiAgentEnv
from rcrs_marl.sim.surrogate import SurrogateConfig
from rcrs_marl.utils.builders import build_algo_config, build_env_config
from rcrs_marl.utils.config import build_parser, load_all

HELD_OUT_SEED_BASE = 5_000_000  # disjoint from any training seed


def run_episode(env: RCRSMultiAgentEnv, policy_fn, seed: int) -> dict:
    obs = env.reset(seed=seed)
    done = False
    team_rew = 0.0
    steps = 0
    last_info: dict = {}
    while not done:
        actions = policy_fn(env, obs)
        obs, rewards, dones, info = env.step(actions)
        team_rew += info["team_reward"]
        steps += 1
        done = all(dones.values())
        last_info = info
    n_ever_burned = max(1, last_info["n_buildings"] - last_info["n_saved"])
    n_extinguished = n_ever_burned - last_info["n_burning"]
    return {
        "team_reward": team_rew,
        "saved_frac": last_info["n_saved"] / last_info["n_buildings"],
        "extinguished_frac": float(np.clip(n_extinguished / n_ever_burned, 0, 1)),
        "steps": steps,
    }


def make_policies(mappo: MAPPO | None, n_actions: int, agent_id_dim: int = 0):
    """Build the policy dict. ``agent_id_dim`` must match the env's
    EnvConfig: obs layout is [x, y, water] + onehot(agent_id) +
    k*(dx, dy, fieryness) + [total_f, n_burning, saved_frac], so the
    greedy baseline has to skip the one-hot block to read fieryness."""
    def mappo_policy(env, obs):
        if mappo is None:
            raise RuntimeError("no checkpoint loaded for mappo policy")
        o = torch.tensor(
            np.stack([obs[i] for i in range(env.n_agents)])[None], dtype=torch.float32
        )
        with torch.no_grad():
            a, _ = mappo.act(o, deterministic=True)
        return {i: int(a[0, i]) for i in range(env.n_agents)}

    def random_policy(env, obs):
        return {i: int(np.random.randint(n_actions)) for i in range(env.n_agents)}

    def greedy_policy(env, obs):
        """Nearest burning building per agent; refill when water runs low."""
        base = 3 + agent_id_dim  # skip [x, y, water] + one-hot agent id
        acts = {}
        for i in range(env.n_agents):
            o = obs[i]
            if o[2] < 0.25:
                acts[i] = n_actions - 1  # REFILL
                continue
            # obs[base+3j+2] = fieryness of j-th nearest burning building (sorted)
            k = (len(o) - base - 3) // 3
            choice = n_actions - 1
            for j in range(k):
                if o[base + 3 * j + 2] > 0:
                    choice = j
                    break
            acts[i] = choice
        return acts

    return {"mappo": mappo_policy, "random": random_policy, "greedy": greedy_policy}


def summarize(episodes: list[dict]) -> dict:
    arr = lambda k: np.array([e[k] for e in episodes])
    return {
        "n_episodes": len(episodes),
        "mean_team_reward": float(arr("team_reward").mean()),
        "std_team_reward": float(arr("team_reward").std()),
        "mean_saved_frac": float(arr("saved_frac").mean()),
        "mean_extinguished_frac": float(arr("extinguished_frac").mean()),
        "mean_episode_steps": float(arr("steps").mean()),
    }


def main() -> None:
    parser = build_parser()
    parser.add_argument("--n-episodes", type=int, default=20)
    args = parser.parse_args()
    cfg = load_all(args)
    if not args.checkpoint:
        raise SystemExit("--checkpoint is required")
    out_dir = Path(args.out_dir) / f"eval_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_env_cfg: EnvConfig = build_env_config(cfg["env"])
    algo_cfg = build_algo_config(cfg["algo"])

    # Harder, unseen layout distribution for the generalization split.
    hard_sim = SurrogateConfig(
        **{**base_env_cfg.base_sim.__dict__, "n_buildings": 75, "n_initial_fires": 6,
           "spread_prob": 0.10, "max_steps": 220}
    )
    splits = {
        "heldout_seeds": base_env_cfg,
        "heldout_layouts": EnvConfig(
            n_targets=base_env_cfg.n_targets,
            k_nearest_obs=base_env_cfg.k_nearest_obs,
            agent_id_dim=base_env_cfg.agent_id_dim,
            rewards=base_env_cfg.rewards,
            base_sim=hard_sim,
            curriculum=[],
        ),
    }

    results: dict = {"checkpoint": args.checkpoint, "splits": {}}
    for split_name, ecfg in splits.items():
        env = RCRSMultiAgentEnv(ecfg)
        mappo = MAPPO(
            obs_dim=env.obs_dim, state_dim=env.state_dim,
            n_actions=env.n_actions, config=algo_cfg, device="cpu",
        )
        mappo.load(args.checkpoint, map_location="cpu")
        policies = make_policies(mappo, env.n_actions, env.cfg.agent_id_dim)

        split_res: dict = {}
        for pname, pfn in policies.items():
            eps = [
                run_episode(env, pfn, HELD_OUT_SEED_BASE + e)
                for e in range(args.n_episodes)
            ]
            split_res[pname] = summarize(eps)
            print(f"[{split_name}] {pname}: {split_res[pname]}", flush=True)
        results["splits"][split_name] = split_res

    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Comparison plot: saved % and extinguished % per policy, per split.
    policies = ["mappo", "greedy", "random"]
    splits_list = list(results["splits"])
    x = np.arange(len(policies))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax_i, (metric, title) in enumerate(
        [("mean_saved_frac", "Buildings saved %"), ("mean_extinguished_frac", "Fires extinguished %")]
    ):
        ax = axes[ax_i]
        for s_i, sname in enumerate(splits_list):
            vals = [results["splits"][sname][p][metric] * 100 for p in policies]
            ax.bar(x + (s_i - 0.5) * width, vals, width, label=sname)
        ax.set_xticks(x)
        ax.set_xticklabels(policies)
        ax.set_ylabel("%")
        ax.set_title(title)
        ax.legend()
        ax.set_ylim(0, 100)
    fig.suptitle(f"Policy comparison ({args.checkpoint})")
    fig.tight_layout()
    plot_path = out_dir / "eval_comparison.png"
    fig.savefig(plot_path, dpi=120)
    print(f"wrote {out_dir / 'results.json'} and {plot_path}")


if __name__ == "__main__":
    main()
