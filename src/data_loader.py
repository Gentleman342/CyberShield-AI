"""Load, validate and clean the Jigsaw train.csv. The raw file is never modified."""
from pathlib import Path

import pandas as pd

from src import config
from src.utils import get_logger

log = get_logger(__name__)


class DatasetError(Exception):
    """Raised when the dataset is missing or has an invalid schema."""


DOWNLOAD_HELP = (
    "Dataset not found at '{path}'.\n"
    "1. Open https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data\n"
    "2. Log in, accept the competition rules, download 'train.csv' (or the full zip and extract it).\n"
    "3. Place train.csv in data/raw/ so the path is data/raw/train.csv"
)


def validate_schema(df: pd.DataFrame, required=None) -> None:
    """Raise DatasetError if required columns are missing or labels are not binary."""
    required = list(required or config.EXPECTED_COLUMNS)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DatasetError(f"Missing required columns: {missing}. Found: {list(df.columns)}")
    for col in config.LABEL_COLUMNS:
        if col in df.columns:
            values = set(pd.to_numeric(df[col], errors="coerce").dropna().unique())
            if not values <= {0, 1}:
                raise DatasetError(f"Label column '{col}' must be binary (0/1); found {sorted(values)}")


def load_raw(path: Path = config.RAW_FILE) -> pd.DataFrame:
    """Read the raw CSV and validate its schema. Returns an untouched DataFrame."""
    path = Path(path)
    if not path.exists():
        raise DatasetError(DOWNLOAD_HELP.format(path=path))
    df = pd.read_csv(path)
    validate_schema(df)
    log.info("Loaded %d rows, %d columns from %s", len(df), df.shape[1], path.name)
    return df


def clean_dataset(df: pd.DataFrame):
    """Return (clean_df, report). Works on a copy; the input is not modified.

    - Rows with missing/blank comment text are dropped.
    - Rows with missing labels are dropped.
    - Duplicate ids are dropped (keep first).
    - Rows with identical text AND identical labels are dropped (keep first).
      Identical text with conflicting labels is kept and counted in the report.
    """
    out = df.copy()
    report = {"rows_in": len(out)}

    text = out[config.TEXT_COLUMN]
    bad_text = text.isna() | (text.astype(str).str.strip() == "")
    report["dropped_missing_text"] = int(bad_text.sum())
    out = out[~bad_text]

    bad_labels = out[config.LABEL_COLUMNS].isna().any(axis=1)
    report["dropped_missing_labels"] = int(bad_labels.sum())
    out = out[~bad_labels]

    dup_id = out.duplicated(subset=[config.ID_COLUMN])
    report["dropped_duplicate_ids"] = int(dup_id.sum())
    out = out[~dup_id]

    dup_row = out.duplicated(subset=[config.TEXT_COLUMN] + config.LABEL_COLUMNS)
    report["dropped_duplicate_text_and_labels"] = int(dup_row.sum())
    out = out[~dup_row]

    conflicts = out.duplicated(subset=[config.TEXT_COLUMN], keep=False).sum()
    report["remaining_same_text_conflicting_labels"] = int(conflicts)

    out[config.LABEL_COLUMNS] = out[config.LABEL_COLUMNS].astype(int)
    out = out.reset_index(drop=True)
    report["rows_out"] = len(out)
    return out, report


if __name__ == "__main__":
    # Quick sanity check: python -m src.data_loader
    try:
        raw = load_raw()
    except DatasetError as e:
        print(e)
        raise SystemExit(1)
    _, rep = clean_dataset(raw)
    for k, v in rep.items():
        print(f"{k:45s} {v}")
