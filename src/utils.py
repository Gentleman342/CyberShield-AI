"""Small shared helpers: seeding, directories, JSON I/O, logging."""
import json
import logging
import os
import random
from pathlib import Path

import numpy as np

from src import config


def set_seed(seed: int = config.SEED) -> None:
    """Seed Python, NumPy and (if installed) TensorFlow for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import keras
        keras.utils.set_random_seed(seed)
    except ImportError:
        pass


def ensure_dirs() -> None:
    """Create all output directories if missing."""
    for d in (config.DATA_PROCESSED_DIR, config.MODELS_DIR, config.PLOTS_DIR,
              config.REPORTS_DIR, config.PREDICTIONS_DIR):
        Path(d).mkdir(parents=True, exist_ok=True)


def save_json(obj, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
