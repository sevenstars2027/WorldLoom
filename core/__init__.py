"""WorldLoom core simulation engine (pure rule-based, deterministic, integer-conserving)."""
from .config import config_hash, deep_merge, load_config
from .ledger import ConservationError
from .metrics import save_duckdb
from .scheduler import run, step
from .world import World

__all__ = [
    "ConservationError",
    "World",
    "config_hash",
    "deep_merge",
    "load_config",
    "run",
    "save_duckdb",
    "step",
]
