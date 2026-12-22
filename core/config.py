"""Configuration loading, merging and hashing."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    validate(cfg)
    return cfg


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def validate(cfg: dict) -> None:
    sectors = list(cfg["sectors"].keys())
    for key in ("capital_goods_sector", "intermediate_sector"):
        if cfg[key] not in sectors:
            raise ValueError(f"{key}={cfg[key]!r} is not a configured sector")
    seen = set()
    for t in cfg["technologies"]:
        if t["sector"] not in sectors:
            raise ValueError(f"technology {t} references unknown sector")
        name = f'{t["sector"]}.{t["key"]}'
        if name in seen:
            raise ValueError(f"duplicate technology {name}")
        seen.add(name)
        if not 0.0 <= t["theta"] < 1.0:
            raise ValueError(f"theta out of range for {name}")
    for name in cfg["initial"]["occupation_shares"]:
        if name not in seen:
            raise ValueError(f"initial occupation {name} not a technology")
    if sum(cfg["initial"]["occupation_shares"].values()) > 1.0:
        raise ValueError("initial occupation shares exceed 1")
    if sum(cfg["initial"]["firms"].values()) > cfg["scale"]["owners"]:
        raise ValueError("more initial firms than owners")
    inet = cfg.get("channels", {}).get("internet", {})
    if inet.get("enabled"):
        for key in ("reach_start", "reach_end", "p_fact", "echo_strength"):
            if key in inet and not (0.0 <= float(inet[key]) <= 1.0):
                raise ValueError(f"channels.internet.{key} must be in [0, 1]")
        for key in ("w_emotion", "algo_amp", "distortion"):
            if key in inet and float(inet[key]) < 0.0:
                raise ValueError(f"channels.internet.{key} must be >= 0")
