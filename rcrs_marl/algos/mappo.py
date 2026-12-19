"""Clean-room MAPPO (Multi-Agent PPO) in PyTorch — no RL library dependencies.

Design (CTDE — centralized training, decentralized execution):

* **Shared actor**: one policy network with parameters shared across the
  homogeneous fire-brigade agents. Each agent acts from its own local
  observation; the minibatch update pools experience from all agents, which
  is the standard trick that makes shared-parameter MARL sample-efficient.
* **Centralized critic**: sees the *global* state (fieryness summary +
  every agent's observation) so value estimates account for teammates —
  this is the fix for the original's independent DQN/PPO, where each agent
  learned as if the others were part of a non-stationary environment.
* PPO clipped surrogate objective, GAE(\\u03bb) advantages, clipped value
  loss, entropy bonus. Discrete (Categorical) actions.

Reference: Yu et al., "The Surprising Effectiveness of PPO in Cooperative
Multi-Agent Games" (MAPPO), NeurIPS 2022.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MAPPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_clip_eps: float = 0.2
    entropy_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    minibatch_size: int = 512
    hidden: int = 128


def _mlp(in_dim: int, out_dim: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
        nn.Linear(hidden, out_dim),
    )


class Actor(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = _mlp(obs_dim, n_actions, hidden)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)  # logits


class Critic(nn.Module):
    def __init__(self, state_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = _mlp(state_dim, 1, hidden)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)


class RolloutBuffer:
    """Stores one rollout: (T, B, A) per-agent tensors."""

    def __init__(self, T: int, B: int, A: int, obs_dim: int, state_dim: int) -> None:
        self.T, self.B, self.A = T, B, A
        self.obs = torch.zeros(T, B, A, obs_dim)
        self.state = torch.zeros(T, B, state_dim)
        self.actions = torch.zeros(T, B, A, dtype=torch.long)
        self.logprobs = torch.zeros(T, B, A)
        self.rewards = torch.zeros(T, B, A)
        self.dones = torch.zeros(T, B, A)
        self.values = torch.zeros(T, B, A)
        self.ptr = 0

    def add(self, obs, state, actions, logprobs, rewards, dones, values) -> None:
        i = self.ptr
        self.obs[i] = obs
        self.state[i] = state
        self.actions[i] = actions
        self.logprobs[i] = logprobs
        self.rewards[i] = rewards
        self.dones[i] = dones
        self.values[i] = values
        self.ptr += 1

    def compute_returns(self, last_values: torch.Tensor, gamma: float, lam: float) -> None:
        """GAE + returns, per agent, with episode-boundary bootstrapping."""
        T, B, A = self.T, self.B, self.A
        adv = torch.zeros(T, B, A)
        gae = torch.zeros(B, A)
        # value of the state *after* the rollout, per (env, agent)
        next_v = last_values
        for t in reversed(range(T)):
            not_done = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_v * not_done - self.values[t]
            gae = delta + gamma * lam * not_done * gae
            adv[t] = gae
            next_v = self.values[t]
        self.advantages = adv
        self.returns = adv + self.values


class MAPPO:
    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        n_actions: int,
        config: MAPPOConfig,
        device: str = "cpu",
    ) -> None:
        self.cfg = config
        self.device = torch.device(device)
        self.actor = Actor(obs_dim, n_actions, config.hidden).to(self.device)
        self.critic = Critic(state_dim, config.hidden).to(self.device)
        self.opt = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=config.lr
        )
        self.n_actions = n_actions

    # ------------------------------------------------------------------ #
    # Interaction
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def act(
        self, obs: torch.Tensor, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """obs: (B, A, obs_dim) -> (actions, logprobs), same leading dims."""
        B, A, _ = obs.shape
        logits = self.actor(obs.reshape(B * A, -1)).reshape(B, A, -1)
        dist = torch.distributions.Categorical(logits=logits)
        if deterministic:
            actions = logits.argmax(-1)
        else:
            actions = dist.sample()
        return actions, dist.log_prob(actions)

    @torch.no_grad()
    def value(self, state: torch.Tensor, n_agents: int) -> torch.Tensor:
        """state: (B, state_dim) -> (B, n_agents) broadcast per-agent values.

        The agent count is an explicit argument -- value() must be callable
        on its own (e.g. for the bootstrap value after a rollout), never
        depend on act() having run first.
        """
        v = self.critic(state)  # (B,)
        return v.unsqueeze(-1).expand(-1, n_agents)

    # ------------------------------------------------------------------ #
    # Learning
    # ------------------------------------------------------------------ #
    def update(self, buf: RolloutBuffer, last_values: torch.Tensor) -> dict[str, float]:
        cfg = self.cfg
        dev = self.device
        buf.compute_returns(last_values=last_values, gamma=cfg.gamma, lam=cfg.gae_lambda)
        # Flatten to (T*B*A, ...) — shared actor pools all agents' experience.
        N = buf.T * buf.B * buf.A
        obs = buf.obs.reshape(N, -1).to(dev)
        state_rep = buf.state.reshape(buf.T * buf.B, -1).to(dev)
        state_rep = state_rep.unsqueeze(1).expand(-1, buf.A, -1).reshape(N, -1)
        actions = buf.actions.reshape(N).to(dev)
        old_logp = buf.logprobs.reshape(N).to(dev)
        adv = buf.advantages.reshape(N).to(dev)
        ret = buf.returns.reshape(N).to(dev)
        old_val = buf.values.reshape(N).to(dev)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        stats: dict[str, list[float]] = {
            "policy_loss": [], "value_loss": [], "entropy": [], "clip_frac": []
        }
        idx = np.arange(N)
        for _ in range(cfg.ppo_epochs):
            np.random.shuffle(idx)
            for s in range(0, N, cfg.minibatch_size):
                mb = idx[s : s + cfg.minibatch_size]
                logits = self.actor(obs[mb])
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(actions[mb])
                ratio = torch.exp(logp - old_logp[mb])

                pg1 = ratio * adv[mb]
                pg2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv[mb]
                policy_loss = -torch.min(pg1, pg2).mean()

                v = self.critic(state_rep[mb])
                v_clipped = old_val[mb] + torch.clamp(
                    v - old_val[mb], -cfg.vf_clip_eps, cfg.vf_clip_eps
                )
                value_loss = torch.max((v - ret[mb]) ** 2, (v_clipped - ret[mb]) ** 2).mean()

                entropy = dist.entropy().mean()
                loss = policy_loss + cfg.vf_coef * value_loss - cfg.entropy_coef * entropy

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    cfg.max_grad_norm,
                )
                self.opt.step()

                stats["policy_loss"].append(policy_loss.item())
                stats["value_loss"].append(value_loss.item())
                stats["entropy"].append(entropy.item())
                stats["clip_frac"].append(((ratio - 1).abs() > cfg.clip_eps).float().mean().item())
        return {k: float(np.mean(v)) for k, v in stats.items()}

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "opt": self.opt.state_dict(),
                "n_actions": self.n_actions,
            },
            path,
        )

    def load(self, path: str, map_location: str = "cpu") -> None:
        ckpt = torch.load(path, map_location=map_location)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if "opt" in ckpt:
            self.opt.load_state_dict(ckpt["opt"])
