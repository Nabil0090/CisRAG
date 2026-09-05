from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = PROJECT_ROOT / "configs"

PATH_KEYS = {
    "data_raw", "data_processed", "data_eval", "vectorstore", "vectorstore_dir",
    "models", "results", "logs", "promoter_checkpoint", "enhancer_checkpoint",
}


def _resolve_paths(cfg):
    for key, value in cfg.items():
        if isinstance(value, dict):
            _resolve_paths(value)
        elif key in PATH_KEYS and isinstance(value, str):
            cfg[key] = str(PROJECT_ROOT / value)
    return cfg


def load_config(name: str = "config") -> dict[str, Any]:
    load_dotenv(PROJECT_ROOT / ".env")
    path = CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path) as f:
        return yaml.safe_load(f)


def load_all() -> dict[str, Any]:
    cfg = load_config("config")
    for group in cfg.pop("defaults", []):
        for key, val in group.items():
            cfg[key] = load_config(f"{key}/{val}")
    return _resolve_paths(cfg)