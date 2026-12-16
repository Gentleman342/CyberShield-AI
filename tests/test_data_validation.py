import pandas as pd
import pytest

from src import config
from src.data_loader import DatasetError, clean_dataset, load_raw, validate_schema


def make_df(rows=None):
    rows = rows or [
        ["a1", "hello there", 0, 0, 0, 0, 0, 0],
        ["a2", "you are awful", 1, 0, 0, 0, 1, 0],
        ["a3", "another comment", 0, 0, 0, 0, 0, 0],
    ]
    return pd.DataFrame(rows, columns=config.EXPECTED_COLUMNS)


def test_valid_schema_passes():
    validate_schema(make_df())


def test_missing_column_raises():
    with pytest.raises(DatasetError):
        validate_schema(make_df().drop(columns=["insult"]))


def test_non_binary_label_raises():
    df = make_df()
    df.loc[0, "toxic"] = 3
    with pytest.raises(DatasetError):
        validate_schema(df)


def test_missing_file_gives_download_help(tmp_path):
    with pytest.raises(DatasetError, match="kaggle"):
        load_raw(tmp_path / "nope.csv")


def test_load_raw_roundtrip(tmp_path):
    p = tmp_path / "train.csv"
    make_df().to_csv(p, index=False)
    assert len(load_raw(p)) == 3


def test_clean_handles_missing_and_duplicates_without_mutating_input():
    df = make_df([
        ["a1", "hello", 0, 0, 0, 0, 0, 0],
        ["a2", None, 0, 0, 0, 0, 0, 0],
        ["a3", "   ", 0, 0, 0, 0, 0, 0],
        ["a1", "dup id", 0, 0, 0, 0, 0, 0],
        ["a4", "hello", 0, 0, 0, 0, 0, 0],
        ["a5", "same text", 1, 0, 0, 0, 0, 0],
        ["a6", "same text", 0, 0, 0, 0, 0, 0],
    ])
    before = df.copy()
    out, rep = clean_dataset(df)
    pd.testing.assert_frame_equal(df, before)
    assert rep["dropped_missing_text"] == 2
    assert rep["dropped_duplicate_ids"] == 1
    assert rep["dropped_duplicate_text_and_labels"] == 1
    assert rep["remaining_same_text_conflicting_labels"] == 2
    assert len(out) == 3


# ---- CSV upload validation (used by the Streamlit batch page) ----
from app.components import validate_upload  # noqa: E402


def test_upload_validation_ok_and_candidates():
    df = pd.DataFrame({"id": [1, 2], "comment_text": ["a", "b"]})
    ok, msg, cands = validate_upload(df)
    assert ok and cands[0] == "comment_text"


def test_upload_validation_rejects_empty_and_no_text_columns():
    assert validate_upload(pd.DataFrame())[0] is False
    assert validate_upload(pd.DataFrame({"a": [1, 2]}))[0] is False
    assert validate_upload(pd.DataFrame({"comment_text": []}))[0] is False
