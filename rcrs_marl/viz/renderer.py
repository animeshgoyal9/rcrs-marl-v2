"""Reusable rollout renderer for the RCRS firefighting env.

Two visual styles, chosen automatically from the geometry dict:
* **viewer** -- real GML map geometry (``building_polys`` present): draws in
  the original RoboCup Rescue viewer style -- grey background, light road
  polygons, grey buildings with dark outlines, yellow->red fire glow,
  burnt-out black, red agent dots, red/white refuge markers.
* **surrogate** -- abstract numpy layouts (no polygons): dark top-down view,
  buildings as squares colored by fieryness, blue agents with water bars,
  green refuges.

Also provides the rollout loop (frames + metrics + per-step targets),
the farthest-point fire picker, the n-agent coordination (split) report,
and a fast GIF path that pre-renders the static map background once --
required for 1000+ building maps.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
import numpy as np

# Original RCRS viewer palette (sampled from the project's reference GIFs).
BG = "#7f7f7f"
ROAD_FILL = "#d4d4d4"
ROAD_LINE = "#2b4bd8"
BLDG_FILL = "#a6a6a6"
BLDG_EDGE = "#3d3d3d"

# Surrogate (abstract map) palette.
DARK_BG = "#23262b"


# ------------------------------------------------------------------ #
# Rollout
# ------------------------------------------------------------------ #


def snapshot(env, targets, cum_reward: float) -> dict:
    """Copy everything the renderer needs (env state mutates in place)."""
    s = env._state
    return {
        "building_pos": s.building_pos.copy(),
        "fieryness": s.fieryness.copy(),
        "ever_burned": s.ever_burned.copy(),
        "agent_pos": s.agent_pos.copy(),
        "agent_water": s.agent_water.copy(),
        "refuge_pos": s.refuge_pos.copy(),
        "targets": None if targets is None else np.array(targets),
        "t": s.t,
        "cum_reward": cum_reward,
        "n_burning": int((s.fieryness > 0).sum()),
        "n_saved": int((~s.ever_burned).sum()),
    }


def rollout(env, policy_fn, seed: int, max_steps: int, max_frames: int):
    """Run one episode.

    Steps run to ``max_steps`` (or env termination); only the first
    ``max_frames`` snapshots are kept for the GIF. Returns
    (frames, metrics, targets_hist).
    """
    obs = env.reset(seed=seed)
    frames = [snapshot(env, None, 0.0)]
    targets_hist = []
    cum, ext_total, max_burning = 0.0, 0, 0
    done, steps = False, 0
    while not done and steps < max_steps:
        acts = policy_fn(env, obs)
        targets = np.array(
            [env._resolve_action(i, acts[i]) for i in range(env.n_agents)]
        )
        targets_hist.append(targets.copy())
        obs, rewards, dones, info = env.step(acts)
        cum += info["team_reward"]
        ext_total += info["newly_extinguished"]
        max_burning = max(max_burning, int((env._state.fieryness > 0).sum()))
        if len(frames) < max_frames:
            frames.append(snapshot(env, targets, cum))
        done = all(dones.values())
        steps += 1
    s = env._state
    metrics = {
        "team_reward": cum,
        "n_saved": int((~s.ever_burned).sum()),
        "n_buildings": len(s.fieryness),
        "saved_frac": float((~s.ever_burned).mean()),
        "total_extinguished": ext_total,
        "n_burning_end": int((s.fieryness > 0).sum()),
        "max_burning": max_burning,
        "episode_steps": steps,
    }
    return frames, metrics, np.array(targets_hist)


# ------------------------------------------------------------------ #
# Coordination analysis
# ------------------------------------------------------------------ #


def split_report(t: np.ndarray) -> dict:
    """How distinct are the agents' targets? (coordination proxy)

    Works for any team size. ``split_frac`` = mean over steps of
    (# unique targets / # agents); ``strict`` = fraction of steps where
    every agent targets something different; REFILL (-1) counts as a
    target, so the fire-only variant is also reported.
    """
    if len(t) == 0:
        return {"split_frac": 0.0, "split_frac_fire": 0.0,
                "strict_split_frac": 0.0, "per_agent_top": []}
    n_agents = t.shape[1]
    uniq = np.array([len(np.unique(t[s])) for s in range(len(t))])
    no_refill = (t != -1).all(axis=1)
    per_agent = []
    for i in range(n_agents):
        vals, counts = np.unique(t[:, i], return_counts=True)
        order = np.argsort(-counts)[:3]
        per_agent.append([(int(vals[j]), int(counts[j])) for j in order])
    return {
        "split_frac": float((uniq / n_agents).mean()),
        "split_frac_fire": float((uniq[no_refill] / n_agents).mean())
        if no_refill.any() else 0.0,
        "strict_split_frac": float((uniq == n_agents).mean()),
        "per_agent_top": per_agent,  # (building_idx|-1=refill, count)
    }


def pick_spread_fires(
    centroids: np.ndarray, exclude: set[int], k: int
) -> list[int]:
    """Farthest-point selection: k buildings maximizing pairwise distance.

    ``exclude`` (e.g. refuge buildings) is never chosen. Spreading the
    initial fires across the map forces the coordination problem --
    agents must split up to cover them.
    """
    n = len(centroids)
    candidates = [i for i in range(n) if i not in exclude]
    start = min(
        candidates,
        key=lambda i: float(centroids[i][0] ** 2 + (centroids[i][1] - 1.0) ** 2),
    )
    chosen = [start]
    while len(chosen) < k:
        best, best_d = None, -1.0
        for i in candidates:
            if i in chosen:
                continue
            d = min(float(np.linalg.norm(centroids[i] - centroids[j])) for j in chosen)
            if d > best_d:
                best, best_d = i, d
        chosen.append(best)
    return chosen


# ------------------------------------------------------------------ #
# Drawing
# ------------------------------------------------------------------ #


def map_extent(geo: dict, pad: float = 0.03) -> tuple[float, float, float, float]:
    """Tight data extent from building centroids (big maps don't fill [0,1])."""
    c = geo["centroids"]
    return (
        float(c[:, 0].min() - pad), float(c[:, 0].max() + pad),
        float(c[:, 1].min() - pad), float(c[:, 1].max() + pad),
    )


def _fire_colors(fz: np.ndarray) -> np.ndarray:
    """Yellow -> red by fieryness (0..1)."""
    return np.stack(
        [np.ones_like(fz), 0.9 * (1 - fz), np.zeros_like(fz)], axis=1
    )


def _draw_agents_water(ax, fr: dict, size: float = 0.044) -> None:
    ap = fr["agent_pos"]
    for i in range(len(ap)):
        x, y, w = ap[i, 0], ap[i, 1], float(fr["agent_water"][i])
        h = size * 0.27
        ax.add_patch(Rectangle(
            (x - size / 2, y + size * 0.68), size, h,
            facecolor="#222222", edgecolor="white", lw=0.5, zorder=9))
        ax.add_patch(Rectangle(
            (x - size / 2, y + size * 0.68), size * w, h,
            facecolor="#2ecc71" if w > 0.3 else "#e67e22",
            edgecolor="none", zorder=10))


def _draw_target_lines(ax, fr: dict, geo: dict) -> None:
    if fr["targets"] is None:
        return
    bp = geo.get("centroids", fr["building_pos"])
    ap = fr["agent_pos"]
    for i, tgt in enumerate(fr["targets"]):
        axp = ap[i]
        if int(tgt) == -1:
            j = int(np.argmin(np.linalg.norm(fr["refuge_pos"] - axp, axis=1)))
            dest = fr["refuge_pos"][j]
            ax.plot([axp[0], dest[0]], [axp[1], dest[1]], color="#1e8449",
                    lw=0.9, ls="--", alpha=0.7, zorder=5)
        else:
            dest = bp[int(tgt)]
            ax.plot([axp[0], dest[0]], [axp[1], dest[1]], color="0.25",
                    lw=0.9, alpha=0.6, zorder=5)


def _draw_viewer_frame(ax, fr: dict, geo: dict, map_name: str,
                       extent, draw_road_lines: bool = True) -> None:
    """Original RCRS viewer style on real GML geometry."""
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor(BG)

    fz = fr["fieryness"]
    burning = fz > 0
    burnt = fr["ever_burned"] & ~burning
    polys = list(geo["building_polys"])

    if geo.get("road_polys") is not None and len(geo["road_polys"]):
        ax.add_collection(PolyCollection(
            list(geo["road_polys"]), facecolor=ROAD_FILL,
            edgecolor="none", zorder=1))
    if draw_road_lines and geo.get("road_lines") is not None \
            and len(geo["road_lines"]):
        segs = geo["road_lines"]
        ax.plot(segs[:, :, 0].T, segs[:, :, 1].T, color=ROAD_LINE,
                lw=0.5, alpha=0.55, zorder=2)

    colors = np.full((len(polys), 3), 0.65)
    colors[:] = np.array([0xA6, 0xA6, 0xA6]) / 255.0
    if burning.any():
        colors[burning] = _fire_colors(fz[burning])
    colors[burnt] = (0.05, 0.05, 0.05)
    if burning.any():
        bp = geo["centroids"][burning]
        ax.scatter(bp[:, 0], bp[:, 1], s=900, c="#ff5500", alpha=0.20, zorder=3)
    ax.add_collection(PolyCollection(
        polys, facecolor=colors, edgecolor=BLDG_EDGE,
        linewidths=0.5, zorder=4))

    for rp in fr["refuge_pos"]:
        ax.scatter([rp[0]], [rp[1]], s=420, c="white",
                   edgecolors="#d02020", linewidths=2.5, zorder=6)
        ax.scatter([rp[0]], [rp[1]], s=60, c="#d02020", zorder=7)

    ap = fr["agent_pos"]
    ax.scatter(ap[:, 0], ap[:, 1], s=150, c="#e02020",
               edgecolors="white", linewidths=1.2, zorder=8)
    _draw_agents_water(ax, fr)
    _draw_target_lines(ax, fr, geo)

    ax.set_title(
        f"{map_name}   t={fr['t']}   team reward={fr['cum_reward']:.1f}   "
        f"burning={fr['n_burning']}   saved={fr['n_saved']}",
        color="#1a1a1a", fontsize=10, loc="left",
    )


def _draw_surrogate_frame(ax, fr: dict, geo: dict, map_name: str) -> None:
    """Dark abstract style for surrogate (non-GML) layouts."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor(DARK_BG)

    bp = fr["building_pos"]
    fz = fr["fieryness"]
    burning = fz > 0
    burnt = fr["ever_burned"] & ~burning

    colors = np.full((len(bp), 3), 0.72)
    if burning.any():
        colors[burning] = _fire_colors(fz[burning])
    colors[burnt] = (0.12, 0.12, 0.12)
    if burning.any():
        ax.scatter(bp[burning, 0], bp[burning, 1], s=380, c="#ff5500",
                   alpha=0.22, zorder=1)
    ax.scatter(bp[:, 0], bp[:, 1], s=110, c=colors, marker="s",
               edgecolors="black", linewidths=0.4, zorder=2)

    rp = fr["refuge_pos"]
    ax.scatter(rp[:, 0], rp[:, 1], s=230, c="#2ecc71", marker="s",
               edgecolors="#1e8449", linewidths=1.2, zorder=3)

    _draw_target_lines(ax, fr, geo)

    ap = fr["agent_pos"]
    ax.scatter(ap[:, 0], ap[:, 1], s=170, c="#3498db",
               edgecolors="white", linewidths=1.0, zorder=4)
    _draw_agents_water(ax, fr)

    ax.set_title(
        f"{map_name}   t={fr['t']}   team reward={fr['cum_reward']:.1f}   "
        f"burning={fr['n_burning']}   saved={fr['n_saved']}",
        color="white", fontsize=10, loc="left",
    )


def draw_frame(ax, fr: dict, geo: dict, map_name: str = "",
               draw_road_lines: bool = True) -> None:
    """Dispatch to the viewer or surrogate style based on geometry."""
    ax.clear()
    if geo.get("building_polys") is not None:
        extent = map_extent(geo)
        _draw_viewer_frame(ax, fr, geo, map_name, extent, draw_road_lines)
    else:
        _draw_surrogate_frame(ax, fr, geo, map_name)


# ------------------------------------------------------------------ #
# Fast path for big maps: pre-render the static background once
# ------------------------------------------------------------------ #


def render_background(geo: dict, extent, figsize: tuple[float, float],
                      dpi: int) -> np.ndarray:
    """Pre-render static map (roads + intact buildings) to an RGB array."""
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(BG)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor(BG)
    if geo.get("road_polys") is not None and len(geo["road_polys"]):
        ax.add_collection(PolyCollection(
            list(geo["road_polys"]), facecolor=ROAD_FILL,
            edgecolor="none", zorder=1))
    # NOTE: blue road-graph lines are skipped in fast mode -- thousands of
    # segments at alpha tint the whole city blue.
    ax.add_collection(PolyCollection(
        list(geo["building_polys"]), facecolor=BLDG_FILL,
        edgecolor=BLDG_EDGE, linewidths=0.3, zorder=4))
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return buf


def _draw_fast_frame(ax, fr: dict, geo: dict, bg: np.ndarray, extent,
                     map_name: str) -> None:
    ax.clear()
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.imshow(bg, extent=extent, aspect="auto", zorder=0)

    fz = fr["fieryness"]
    burning = fz > 0
    burnt = fr["ever_burned"] & ~burning
    polys = geo["building_polys"]

    if burning.any():
        idx = np.where(burning)[0]
        ax.add_collection(PolyCollection(
            [polys[i] for i in idx], facecolor=_fire_colors(fz[idx]),
            edgecolor=BLDG_EDGE, linewidths=0.3, zorder=4))
        bp = geo["centroids"][idx]
        ax.scatter(bp[:, 0], bp[:, 1], s=700, c="#ff5500", alpha=0.22, zorder=3)
    if burnt.any():
        idx = np.where(burnt)[0]
        ax.add_collection(PolyCollection(
            [polys[i] for i in idx], facecolor=(0.05, 0.05, 0.05),
            edgecolor=BLDG_EDGE, linewidths=0.3, zorder=4))

    for rp in fr["refuge_pos"]:
        ax.scatter([rp[0]], [rp[1]], s=420, c="white",
                   edgecolors="#d02020", linewidths=2.5, zorder=6)
        ax.scatter([rp[0]], [rp[1]], s=60, c="#d02020", zorder=7)

    ap = fr["agent_pos"]
    ax.scatter(ap[:, 0], ap[:, 1], s=150, c="#e02020",
               edgecolors="white", linewidths=1.2, zorder=8)
    _draw_agents_water(ax, fr)
    _draw_target_lines(ax, fr, geo)

    ax.set_title(
        f"{map_name}   t={fr['t']}   team reward={fr['cum_reward']:.1f}   "
        f"burning={fr['n_burning']}   saved={fr['n_saved']}",
        color="#1a1a1a", fontsize=10, loc="left",
    )


def save_gif(frames: list[dict], geo: dict, path: Path, map_name: str = "",
             fps: int = 6, figsize: tuple[float, float] = (6.5, 6.0),
             dpi: int = 80, fast: bool = False) -> None:
    """Write frames to an animated GIF.

    ``fast=True`` pre-renders the static background once (viewer style
    only) -- required for 1000+ building maps.
    """
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(
        BG if geo.get("building_polys") is not None else DARK_BG)
    writer = PillowWriter(fps=fps)
    if fast and geo.get("building_polys") is not None:
        extent = map_extent(geo)
        bg = render_background(geo, extent, figsize, dpi)
        draw = lambda fr: _draw_fast_frame(ax, fr, geo, bg, extent, map_name)
    else:
        draw = lambda fr: draw_frame(  # noqa: E731
            ax, fr, geo, map_name, draw_road_lines=not fast)
    with writer.saving(fig, str(path), dpi=dpi):
        for fr in frames:
            draw(fr)
            writer.grab_frame()
    plt.close(fig)
