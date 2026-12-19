"""Train MAPPO on the RCRS firefighting task.

Usage:
    python train.py
    python train.py --set train.total_steps=50000 env.sim.spread_prob=0.05
    python train.py --checkpoint runs/run_xxx/checkpoint.pt   # resume/continue
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from rcrs_marl.algos.mappo import MAPPO, RolloutBuffer
from rcrs_marl.utils.builders import build_algo_config, build_env_config
from rcrs_marl.utils.config import build_parser, load_all
from rcrs_marl.utils.vec_env import VecEnv


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def phase_for_step(phases, total_steps: int) -> int:
    idx = 0
    for i, p in enumerate(phases):
        if total_steps >= p.until_steps:
            idx = i
    return idx


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_all(args)
    env_cfg = build_env_config(cfg["env"])
    algo_cfg = build_algo_config(cfg["algo"])
    tcfg = cfg["train"]

    set_seeds(int(tcfg.get("seed", 0)))
    device = str(tcfg.get("device", "cpu"))

    run_dir = Path(args.out_dir) / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(run_dir))

    vec = VecEnv(env_cfg, n_envs=int(tcfg["n_envs"]), base_seed=int(tcfg.get("seed", 0)))
    A = vec.n_agents
    mappo = MAPPO(
        obs_dim=vec.envs[0].obs_dim,
        state_dim=vec.envs[0].state_dim,
        n_actions=vec.envs[0].n_actions,
        config=algo_cfg,
        device=device,
    )
    if args.checkpoint:
        mappo.load(args.checkpoint, map_location=device)
        print(f"loaded checkpoint {args.checkpoint}")

    T = int(tcfg["rollout_len"])
    B = int(tcfg["n_envs"])
    total_steps = int(tcfg["total_steps"])
    n_updates = max(1, total_steps // (T * B))

    obs, state = vec.reset()
    obs_t = torch.tensor(obs, dtype=torch.float32)
    state_t = torch.tensor(state, dtype=torch.float32)

    ep_returns: list[float] = []
    ep_saved_frac: list[float] = []
    ep_team_accum = np.zeros(B)  # per-env cumulative team reward this episode
    start = time.time()
    for update in range(1, n_updates + 1):
        # Curriculum phase from total env steps so far.
        env_steps = (update - 1) * T * B
        phase = phase_for_step(env_cfg.curriculum, env_steps) if env_cfg.curriculum else 0
        vec.set_phase(phase)
        if vec.n_agents != A:
            # Team size changed -> re-sync rollout tensors.
            A = vec.n_agents
            obs, state = vec.reset()
            obs_t = torch.tensor(obs, dtype=torch.float32)
            state_t = torch.tensor(state, dtype=torch.float32)

        buf = RolloutBuffer(T, B, A, vec.envs[0].obs_dim, vec.envs[0].state_dim)
        for _ in range(T):
            with torch.no_grad():
                actions, logprobs = mappo.act(obs_t.to(device))
                values = mappo.value(state_t.to(device), A)
            nobs, nstate, rewards, dones, infos = vec.step(actions.cpu().numpy())
            buf.add(
                obs_t,
                state_t,
                actions,
                logprobs,
                torch.tensor(rewards),
                torch.tensor(dones),
                values.cpu(),
            )
            for b, info in enumerate(infos):
                ep_team_accum[b] += info["team_reward"]
                if info.get("episode_done"):
                    ep_returns.append(float(ep_team_accum[b]))
                    ep_saved_frac.append(info["n_saved"] / max(1, info["n_buildings"]))
                    ep_team_accum[b] = 0.0
            obs_t, state_t = torch.tensor(nobs, dtype=torch.float32), torch.tensor(
                nstate, dtype=torch.float32
            )

        with torch.no_grad():
            last_values = mappo.value(state_t.to(device), A).cpu()
        stats = mappo.update(buf, last_values)

        done_steps = update * T * B
        if update % int(tcfg.get("log_interval", 5)) == 0:
            sps = done_steps / max(1e-6, time.time() - start)
            msg = (
                f"update {update}/{n_updates} | steps {done_steps} | phase {phase} | "
                f"{sps:.0f} steps/s | pol_loss {stats['policy_loss']:.4f} | "
                f"val_loss {stats['value_loss']:.4f} | ent {stats['entropy']:.4f}"
            )
            if ep_returns:
                msg += f" | ep_team_rew {np.mean(ep_returns[-20:]):.2f} | saved {np.mean(ep_saved_frac[-20:]):.2%}"
            print(msg, flush=True)
            writer.add_scalar("loss/policy", stats["policy_loss"], done_steps)
            writer.add_scalar("loss/value", stats["value_loss"], done_steps)
            writer.add_scalar("loss/entropy", stats["entropy"], done_steps)
            writer.add_scalar("train/steps_per_sec", sps, done_steps)
            writer.add_scalar("train/phase", phase, done_steps)
            if ep_returns:
                writer.add_scalar("ep/team_reward", float(np.mean(ep_returns[-20:])), done_steps)
                writer.add_scalar("ep/saved_frac", float(np.mean(ep_saved_frac[-20:])), done_steps)

        if update % int(tcfg.get("checkpoint_interval", 20)) == 0:
            ckpt = run_dir / f"checkpoint_{done_steps}.pt"
            mappo.save(str(ckpt))
            print(f"saved {ckpt}", flush=True)

    final = run_dir / "checkpoint_final.pt"
    mappo.save(str(final))
    print(f"done. final checkpoint: {final}")
    writer.close()


if __name__ == "__main__":
    main()
