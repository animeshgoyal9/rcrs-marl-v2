# RCRS-MARL v2 — Modernized Multi-Agent RL for RoboCup Rescue Firefighting

A clean-room rebuild of the 2020 RoboCup Rescue multi-agent RL project
(`animeshgoyal9/RoboCup_Rescue_Simulator_Gym_Integration`, used only as
domain reference — it is **not** modified). Same task — fire-brigade agents
learning to coordinate and extinguish fires — rebuilt to fix the six
weaknesses of the original:

| # | Original weakness | Fix in v2 | Where |
|---|---|---|---|
| 1 | `env.step()` rebooted the Java sim over gRPC every step (~5 steps/s, 11–14 s resets) | Fast numpy surrogate sim: ~7,300 steps/s on CPU; Java sim plugs back via a documented adapter, started **once** as a persistent service | `rcrs_marl/sim/surrogate.py`, `rcrs_marl/sim/sim_adapter.py` |
| 2 | Flat discrete action over ~1000 building IDs — policy had to learn pathfinding | Hierarchical actions: policy picks 1 of 8 nearest burning buildings or REFILL; greedy straight-line driving handled internally | `rcrs_marl/envs/rcrs_env.py` |
| 3 | Independent DQN/PPO — agents treat teammates as noise | Clean-room MAPPO: shared actor + centralized critic (CTDE), GAE, PPO clipping | `rcrs_marl/algos/mappo.py` |
| 4 | Hand-tuned fieryness reward | Team reward (fieryness destroyed + extinguish bonus − step penalty) + per-agent shaping + coordination penalty for duplicate targeting; one-hot agent ID in obs; curriculum over map size/fires/agents with far-apart multi-fire ignition | `rcrs_marl/envs/rcrs_env.py`, `configs/env.yaml` |
| 5 | TF1-era stack, hardcoded `/u/animesh9/...` paths, no configs | PyTorch + plain YAML configs + argparse overrides, full seeding | `configs/`, `rcrs_marl/utils/` |
| 6 | Evaluation = GIFs and reward curves | Held-out seeds + held-out layouts, random & greedy baselines, metrics JSON + comparison plot | `evaluate.py` |

### Reward shaping (v2 — coordination)

Per step, every agent receives:

```
r_i = 2.0 * (fieryness destroyed this step)
    + 1.0 * (buildings newly extinguished)
    - 0.01                                                     (step penalty)
    + 0.25 * (fieryness agent i personally sprayed)             (credit shaping)
    - 0.1  * (agents beyond the first targeting the same       (coordination
               burning building this step; REFILL excluded)      shaping)
```

plus a one-time `+2.0` bonus per agent when the city is fully saved. The
coordination term is deliberately small: it only breaks ties toward
splitting up and never dominates the team reward. Observations also carry a
one-hot agent ID (`agent_id_dim: 4`, fixed across curriculum phases so the
actor input dim never changes) — without it, two collocated agents see
identical observations and a shared policy cannot learn to differentiate.
Initial fires are ignited via farthest-point selection
(`pick_spread_fires` in `surrogate.py`) so training sees the multi-fire
coordination problem it is tested on.

## Architecture (text diagram)

```
                        +-----------------+
                        |   configs/*.yaml |  env / algo / training knobs
                        +--------+--------+
                                 |
 train.py  +---------------------v----------------------+
 (VecEnv)  |  RCRSMultiAgentEnv  x N (batched, in-proc) |
           |   obs: dict[agent -> vec]  (local + global)|
           |   act: {agent: 0..8}  hierarchical target  |
           +----------+---------------+----------------+
                      | sim.step(targets)
                      v
           +----------------------+      +-------------------+
           | SurrogateCity (numpy)|<---->| SimAdapter protocol |
           | fire spread/exting.  |      | JavaSimAdapter     |
           +----------------------+      | (real sim hookup)  |
                                         +-------------------+
           +---------------------+
           | MAPPO (clean-room)  |  shared actor / central critic
           | rollout -> GAE ->   |
           | PPO-clip minibatches|
           +---------------------+

 evaluate.py: checkpoint + {random, greedy} baselines
             -> results.json + eval_comparison.png
```

## Tests

```bash
python -m pytest tests/   # 20 tests: MAPPO/GAE math, env mechanics, GML loader
```

Covers hand-computed GAE (incl. episode-boundary bootstrapping), rollout
buffer shapes, fixed obs/state dims across curriculum phases, reset
determinism, the exact team-reward formula, the same-target penalty
(REFILL excluded), nearest-burning-building action resolution, and the
explicit `MAPPO.value(state, n_agents)` contract.

## Rendering rollouts

`render.py` is the single entry point for all rendering (it replaced
`render_rollout.py`, `render_gml_rollout.py`, `render_gml_multifire.py` and
`render_gml_bigmaps.py`). It runs MAPPO / greedy / random on the same seed
and writes GIFs plus `summary.json` with metrics and a split-coordination
analysis (`split_frac`: mean fraction of agents on unique targets;
`strict_split_frac`: fraction of steps where all fire-targeting agents
chose different buildings — the old two-agent split metric).

```bash
# Surrogate sim, standard config (old render_rollout.py)
python render.py --map surrogate --checkpoint runs/run_<ts>/checkpoint_final.pt \
    --policies mappo,greedy,random --seed 12345

# Real test map, scenario fires (old render_gml_rollout.py)
python render.py --map test --checkpoint runs/run_<ts>/checkpoint_final.pt \
    --policies mappo --seed 7

# Real test map, 3 far-apart fires (old render_gml_multifire.py)
python render.py --map test --n-fires 3 \
    --checkpoint runs/run_<ts>/checkpoint_final.pt \
    --policies mappo,greedy,random --seed 7

# Big real maps, e.g. Berlin (old render_gml_bigmaps.py); --fast uses a
# pre-rendered static background so 1000+ building maps stay interactive
python render.py --map berlin --n-fires 5 --n-agents 4 \
    --checkpoint runs/run_<ts>/checkpoint_final.pt \
    --policies mappo,greedy --seed 7 --fast
```

Notes:

* `--map test` loads the real 37-building GML test map; the scenario file's
  second fire brigade (256) is not a building in `map.gml`, so both agents
  start at the refuge (building 255) — the same as the old scripts.
* The old per-map scripts read the policy's observations with a hardcoded
  offset that ignored the agent-ID one-hot, so their **greedy baseline was
  broken** on v2 envs (it picked targets from the wrong observation slice).
  The consolidated renderer passes `agent_id_dim` through, and greedy is
  correct again: on the 3-fire test map (seed 7) it scores 12.17 in 34
  steps vs the broken 3.01 / timeout before.

## Quickstart

```bash
pip install -r requirements.txt   # torch CPU: see requirements.txt note

# Smoke training (~2-3 min on CPU)
python train.py --set train.total_steps=20000 train.n_envs=4

# Full training (defaults: 300k steps, 8 envs, 3-phase curriculum)
python train.py

# Evaluate a checkpoint vs baselines (held-out seeds + held-out layouts)
python evaluate.py --checkpoint runs/run_YYYYMMDD_HHMMSS/checkpoint_final.pt \
    --n-episodes 20

# TensorBoard
tensorboard --logdir runs
```

Checkpoints land in `runs/run_<timestamp>/`; eval outputs in
`<out-dir>/eval_<timestamp>/{results.json,eval_comparison.png}`.

## Swapping the surrogate for the real Java sim

1. Implement the `SimAdapter` protocol (`rcrs_marl/sim/sim_adapter.py`) —
   `JavaSimAdapter`'s docstring is the step-by-step recipe (persistent JVM,
   single-step kernel calls, normalize coords/fieryness).
2. Pass your adapter into `RCRSMultiAgentEnv(config, backend=adapter)`.
3. The env, MAPPO, training, and evaluation code are backend-agnostic.

## Project layout

```
rcrs-marl-v2/
  configs/{env,algo,train}.yaml  # all knobs; override with --set a.b=c
  rcrs_marl/
    sim/surrogate.py      # numpy fire dynamics (~200 lines)
    sim/sim_adapter.py    # backend protocol + JavaSimAdapter recipe
    envs/rcrs_env.py      # multi-agent env, hierarchy, rewards, curriculum
    algos/mappo.py        # clean-room MAPPO (~400 lines, zero RL deps)
    utils/{config,builders,vec_env}.py
    viz/renderer.py       # shared rollout + metrics + GIF code
  train.py                # batched training, curriculum, TB logging, ckpts
  evaluate.py             # held-out eval + baselines + JSON + plot
  render.py               # unified rollout renderer (all maps / policies)
  tests/                  # pytest suite (MAPPO math, env mechanics, GML loader)
  requirements.txt  Dockerfile  README.md
```

## Deliberately left for later

* Full-scale training runs (smoke-tested only) and hyperparameter sweeps.
* The real Java-sim hookup (`JavaSimAdapter` is a documented recipe, not code).
* Multi-map training distribution beyond the curriculum phases.

## Changelog

* **2026-09-27 — evaluation & coordination (v2).** One-hot agent ID in
  observations (breaks actor symmetry so collocated agents can split);
  same-target coordination penalty (−0.1 beyond the first agent on a
  building, REFILL excluded); multi-fire curriculum with farthest-point
  fire placement. Held-out results (MAPPO checkpoint
  `runs/run_20260927_061744/checkpoint_final.pt`, 20 episodes),
  re-measured after the refactor with a **fixed greedy baseline** — the
  old scripts read policy observations at a hardcoded offset that ignored
  the new agent-ID one-hot, so greedy was silently broken (it had scored
  −4.46 / 54.56):
  held-out seeds — MAPPO 12.42, greedy 12.32, random −17.51;
  held-out layouts — MAPPO 86.37, greedy 98.22, random −65.23.
  Takeaway: nearest-fire greedy is genuinely strong on single-fire-heavy
  layouts (it even beats MAPPO there); MAPPO's edge is multi-fire
  coordination — on the 3-fire test map (seed 7) MAPPO scores 13.48 vs
  greedy 12.17 and actually splits up (strict split 0.30 vs 0.00).
* **2026-09-27 — code-quality refactor.** `MAPPO.value(state, n_agents)`
  takes the agent count explicitly instead of the fragile
  `set_n_agents()` ordering contract; pytest suite added (`tests/`,
  20 tests); the four renderer scripts were consolidated into one
  `render.py` + `rcrs_marl/viz/renderer.py` (this also fixed a broken
  greedy baseline in the old multi-fire scripts, which read observations
  at the wrong offset after the agent-ID change); GML scenario parsing
  now strips XML comments; `requirements.txt` pins `pytest==9.1.1`;
  surrogate speed docstring corrected to the measured ~7,300 steps/s.
* **Difficult-map experiment (results pending).** Nine rollout GIFs on
  the most difficult real maps (NY 2,900 buildings, Paris 1,618,
  Berlin 1,426) were rendered on 2026-09-27 under
  `runs/render_gml_bigmaps*/`; results will be added here when that job
  finishes.
