"""Central configuration: paths and hyperparameters (loaded from config.yaml)."""
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
PREDICTIONS_DIR = PROJECT_ROOT / "outputs" / "predictions"
CONFIG_FILE = PROJECT_ROOT / "config.yaml"

MODEL_FILE = MODELS_DIR / "cyber_shield_bilstm.keras"
TOKENIZER_FILE = MODELS_DIR / "tokenizer.json"
THRESHOLDS_FILE = MODELS_DIR / "thresholds.json"
LABEL_MAPPING_FILE = MODELS_DIR / "label_mapping.json"


def load_config(path: Path = CONFIG_FILE) -> dict:
    """Read config.yaml and return it as a dict."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


CFG = load_config()
SEED = CFG["seed"]
RAW_FILE = DATA_RAW_DIR / CFG["data"]["raw_file"]
TEXT_COLUMN = CFG["data"]["text_column"]
ID_COLUMN = CFG["data"]["id_column"]
LABEL_COLUMNS = list(CFG["data"]["label_columns"])
EXPECTED_COLUMNS = [ID_COLUMN, TEXT_COLUMN] + LABEL_COLUMNS

# File names (joined with a directory at call time so tests/tools can redirect output)
MODEL_FILENAME = "cyber_shield_bilstm.keras"
TOKENIZER_FILENAME = "tokenizer.json"
THRESHOLDS_FILENAME = "thresholds.json"
LABEL_MAPPING_FILENAME = "label_mapping.json"
BASELINE_FILENAME = "baseline_tfidf_lr.joblib"
SPLIT_NAMES = ("train", "val", "test")
