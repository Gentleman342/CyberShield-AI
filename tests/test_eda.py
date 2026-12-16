import numpy as np
import pandas as pd
import pytest

from src import config, eda


@pytest.fixture()
def df():
    rng = np.random.default_rng(0)
    n = 200
    labels = (rng.random((n, 6)) < [0.3, 0.05, 0.2, 0.02, 0.2, 0.05]).astype(int)
    labels[0] = 0; labels[1] = 1   # guarantee a clean row and a multi-label row
    words = ["hello", "you", "idiot", "not", "great", "stupid", "thanks", "never", "page"]
    texts = [" ".join(rng.choice(words, rng.integers(2, 15))) for _ in range(n)]
    d = pd.DataFrame(labels, columns=config.LABEL_COLUMNS)
    d.insert(0, config.TEXT_COLUMN, texts)
    d.insert(0, config.ID_COLUMN, [f"id{i}" for i in range(n)])
    return d


def test_overview(df):
    o = eda.dataset_overview(df)
    assert o["n_records"] == 200 and o["n_columns"] == 8 and o["duplicate_ids"] == 0


def test_label_tables(df):
    assert eda.toxic_vs_clean(df).sum() == len(df)
    assert (np.diag(eda.cooccurrence_matrix(df)) == df[config.LABEL_COLUMNS].sum().values).all()
    assert eda.label_combinations(df)["count"].sum() <= len(df)
    assert eda.labels_per_comment(df).sum() == len(df)


def test_top_words_keeps_negations():
    d = eda.top_words(["not good", "not bad", "the the the"], 5)
    assert "not" in set(d["word"]) and "the" not in set(d["word"])


def test_run_eda_writes_outputs(df, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PLOTS_DIR", tmp_path / "plots")
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(config, "DATA_PROCESSED_DIR", tmp_path / "p")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "m")
    monkeypatch.setattr(config, "PREDICTIONS_DIR", tmp_path / "pr")
    eda.run_eda(df)
    assert len(list((tmp_path / "plots").glob("*.png"))) >= 10
    assert (tmp_path / "reports" / "eda_summary.json").exists()
