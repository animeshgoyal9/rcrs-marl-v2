"""Unified rollout renderer: one CLI for every visualization use case.

Replaces render_rollout.py, render_gml_rollout.py, render_gml_multifire.py
and render_gml_bigmaps.py. Runs MAPPO / greedy / random on the SAME seed
(fair visual comparison), renders viewer-style GIFs, and prints a
quantitative + coordination (split) report per policy.

Usage:
    # surrogate sim, standard config (old render_rollout.py)
    python render.py --map surrogate --checkpoint runs/run_XXX/checkpoint_final.pt

    # real test map, scenario fires (old render_gml_rollout.py)
    python render.py --map test --checkpoint runs/run_XXX/checkpoint_final.pt

    # real test map, 3 far-apart fires (old render_gml_multifire.py)
    python render.py --map test --n-fires 3 --checkpoint runs/run_XXX/checkpoint_final.pt

    # big maps, 5 fires, 4 agents, fast background pre-render
    # (old render_gml_bigmaps.py)
    python render.py --map berlin --n-fires 5 --n-agents 4 --fast \\
        --checkpoint runs/run_XXX/checkpoint_final.pt

    # just the greedy baseline, no checkpoint needed
    python render.py --map test --policies greedy --seed 7
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from evaluate import make_policies
from rcrs_marl.algos.mappo import MAPPO
from rcrs_marl.envs.rcrs_env import EnvConfig, RCRSMultiAgentEnv
from rcrs_marl.sim.gml_loader import load_original_map
from rcrs_marl.sim.gml_scenario import GmlAdapter, tune_spread_radius
from rcrs_marl.sim.surrogate import SurrogateConfig
from rcrs_marl.utils.builders import build_algo_config, build_env_config
from rcrs_marl.utils.config import build_parser, load_all
from rcrs_marl.viz.renderer import (
    pick_spread_fires,
    rollout,
    save_gif,
    split_report,
)


def build_parser_render():
    p = build_parser()
    p.add_argument("--map", default="test",
                   help="'surrogate' or a GML map name (test, berlin, paris, ny, ...)")
    p.add_argument("--policies", default="mappo,greedy,random",
                   help="comma-separated subset of mappo,greedy,random")
    p.add_argument("--seed", type=int, default=7,
                   help="shared episode seed for all policies")
    p.add_argument("--n-fires", type=int, default=0,
                   help="GML maps: 0 = use scenario.xml fires, else farthest-point pick k")
    p.add_argument("--n-agents", type=int, default=0,
                   help="GML maps: 0 = scenario brigade count, else override")
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--max-frames", type=int, default=200,
                   help="frames kept for the GIF (episode may run longer)")
    p.add_argument("--spread-prob", type=float, default=0.08,
                   help="GML maps: fire spread probability")
    p.add_argument("--fast", action="store_true",
                   help="pre-render static map background once (big maps)")
    p.add_argument("--figsize", type=float, default=7.0)
    p.add_argument("--dpi", type=int, default=80)
    p.add_argument("--fps", type=int, default=6)
    return p


def build_surrogate_env(cfg) -> tuple[RCRSMultiAgentEnv, dict]:
    """Standard config env (phase 0); geometry comes from frame snapshots."""
    env_cfg: EnvConfig = build_env_config(cfg["env"])
    env = RCRSMultiAgentEnv(env_cfg)
    return env, {}  # no static geometry -> surrogate drawing style


def build_gml_env(args, map_name: str) -> tuple[RCRSMultiAgentEnv, dict, str]:
    gml = load_original_map(map_name).normalized()
    # Agent count: explicit flag wins; else the scenario's brigade count when
    # it names real buildings (>= 2); else a size-based default that matches
    # the historical scripts (2 on the small test map, 4 on the big maps).
    # (Some scenario.xml files reference non-building ids, e.g. the test
    # map's second brigade, so the parsed count can undercount.)
    n_brg = len(gml.brigade_ids)
    n_agents = args.n_agents or (n_brg if n_brg >= 2 else (4 if gml.n_buildings > 500 else 2))
    if n_agents <= 0:
        raise SystemExit(f"map {map_name}: pass --n-agents explicitly")
    if args.n_fires > 0:
        refuge_idx = {gml.id_to_idx[r] for r in gml.refuge_ids}
        fire_idx = pick_spread_fires(gml.centroids, refuge_idx, k=args.n_fires)
        gml = dataclasses.replace(
            gml, fire_ids=[gml.building_ids[i] for i in fire_idx]
        )
        dmin = min(
            float(np.linalg.norm(gml.centroids[fire_idx[i]] - gml.centroids[fire_idx[j]]))
            for i in range(len(fire_idx)) for j in range(i + 1, len(fire_idx))
        ) if len(fire_idx) > 1 else 0.0
        print(f"fires at buildings {fire_idx}, min pairwise dist {dmin:.3f}",
              flush=True)
    print(f"map={gml.name}: {gml.n_buildings} buildings, "
          f"{len(gml.refuge_ids)} refuges, agents={n_agents}, "
          f"fires={gml.fire_ids}", flush=True)

    spread_radius = tune_spread_radius(gml.centroids, k=3)
    print(f"tuned spread_radius={spread_radius:.4f}", flush=True)
    sim_cfg = SurrogateConfig(
        n_agents=n_agents,
        n_refuges=len(gml.refuge_ids),
        max_steps=args.max_steps,
        spread_radius=spread_radius,
        spread_prob=args.spread_prob,
    )
    env = RCRSMultiAgentEnv(
        EnvConfig(n_targets=8, k_nearest_obs=8, base_sim=sim_cfg, curriculum=[]),
        backend=GmlAdapter(gml, sim_cfg),
    )
    # Static geometry snapshot (constant for the episode).
    env.reset(seed=args.seed)
    s = env._state
    geo = {
        "building_polys": s.building_polys,
        "road_polys": s.road_polys,
        "road_lines": s.road_lines,
        "centroids": s.building_pos.copy(),
    }
    return env, geo, gml.name


def main() -> None:
    args = build_parser_render().parse_args()
    cfg = load_all(args)
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    for p in policies:
        if p not in ("mappo", "greedy", "random"):
            raise SystemExit(f"unknown policy {p!r}")
    if "mappo" in policies and not args.checkpoint:
        raise SystemExit("--checkpoint is required for the mappo policy")

    out_dir = Path(args.out_dir) / f"render_{args.map}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.map == "surrogate":
        env, geo = build_surrogate_env(cfg)
        map_label = "surrogate"
    else:
        env, geo, map_label = build_gml_env(args, args.map)

    mappo = None
    if "mappo" in policies:
        algo_cfg = build_algo_config(cfg["algo"])
        mappo = MAPPO(obs_dim=env.obs_dim, state_dim=env.state_dim,
                      n_actions=env.n_actions, config=algo_cfg, device="cpu")
        mappo.load(args.checkpoint, map_location="cpu")
    policy_fns = make_policies(mappo, env.n_actions, env.cfg.agent_id_dim)

    figsize = (args.figsize, args.figsize)
    summary = {"map": args.map, "seed": args.seed, "policies": {}}
    for name in policies:
        np.random.seed(args.seed)  # fair random baseline across policies
        frames, metrics, th = rollout(
            env, policy_fns[name], args.seed, args.max_steps, args.max_frames)
        path = out_dir / f"{name}.gif"
        save_gif(frames, geo, path, map_name=map_label, fps=args.fps,
                 figsize=figsize, dpi=args.dpi, fast=args.fast)
        split = split_report(th)
        summary["policies"][name] = {**metrics, **split}
        print(f"\n[{name}] gif: {path} ({len(frames)} frames, "
              f"{path.stat().st_size / 1024:.0f} KB)", flush=True)
        print(f"  team_reward={metrics['team_reward']:.2f}  "
              f"saved={metrics['n_saved']}/{metrics['n_buildings']}  "
              f"extinguished={metrics['total_extinguished']}  "
              f"burning_at_end={metrics['n_burning_end']}  "
              f"steps={metrics['episode_steps']}", flush=True)
        print(f"  split_frac={split['split_frac']:.2f} "
              f"(fire-only {split['split_frac_fire']:.2f}, "
              f"strict {split['strict_split_frac']:.2f})", flush=True)
        print(f"  per-agent top targets: {split['per_agent_top']}", flush=True)

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nseed={args.seed}  out_dir={out_dir}")


if __name__ == "__main__":
    main()
