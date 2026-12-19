"""Config loading: YAML files + ``--section.key value`` argparse overrides."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _coerce(value: str) -> Any:
    low = value.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def apply_overrides(cfg: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``['env.n_buildings=80', ...]`` onto a nested dict."""
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must look like a.b=c, got {item!r}")
        key, raw = item.split("=", 1)
        parts = key.split(".")
        node = cfg
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _coerce(raw)
    return cfg


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--config-dir", default="configs")
    p.add_argument("--env-config", default="env.yaml")
    p.add_argument("--algo-config", default="algo.yaml")
    p.add_argument("--train-config", default="train.yaml")
    p.add_argument("--set", nargs="*", default=[], help="overrides like env.n_buildings=80")
    p.add_argument("--checkpoint", default=None, help="path to .pt checkpoint")
    p.add_argument("--out-dir", default="runs")
    return p


def load_all(args: argparse.Namespace) -> dict[str, Any]:
    d = Path(args.config_dir)
    cfg = {
        "env": load_yaml(d / args.env_config),
        "algo": load_yaml(d / args.algo_config),
        "train": load_yaml(d / args.train_config),
    }
    return apply_overrides(cfg, args.set)
