"""Shared fixtures: a synthetic Jigsaw-like dataset and a tiny trained model (no real data needed)."""
import numpy as np
import pandas as pd
import pytest

from src import config

TOXIC_WORDS = {"toxic": ["idiot", "stupid"], "severe_toxic": ["die", "scum"], "obscene": ["damn", "crap"],
               "threat": ["kill", "hurt"], "insult": ["moron", "loser"], "identity_hate": ["hateful", "bigot"]}
NEUTRAL = "hello thanks page article edit please great not never good source reference talk".split()
RATES = [0.25, 0.08, 0.15, 0.06, 0.18, 0.07]


def make_synthetic(n=1200, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    labels = (rng.random((n, 6)) < RATES).astype(int)
    texts = []
    for row in labels:
        words = list(rng.choice(NEUTRAL, rng.integers(3, 25)))
        for j, l in enumerate(config.LABEL_COLUMNS):
            if row[j]:
                words += list(rng.choice(TOXIC_WORDS[l], 2))
        rng.shuffle(words)
        texts.append(" ".join(words))
    df = pd.DataFrame(labels, columns=config.LABEL_COLUMNS)
    df.insert(0, config.TEXT_COLUMN, texts)
    df.insert(0, config.ID_COLUMN, [f"id{i:05d}" for i in range(n)])
    return df


@pytest.fixture(scope="session")
def synthetic_df():
    return make_synthetic()


@pytest.fixture(scope="session")
def tiny_cfg():
    import copy
    cfg = copy.deepcopy(config.CFG)
    cfg["preprocessing"].update(max_vocab_size=500, max_sequence_length=30)
    cfg["lstm"].update(embedding_dim=16, lstm_units=8, dense_units=8, batch_size=64, epochs=3, patience=2)
    return cfg


@pytest.fixture(scope="session")
def trained(tmp_path_factory, synthetic_df, tiny_cfg):
    """Runs train -> baseline -> evaluate on synthetic data in a temp dir."""
    from src import baseline_model, evaluate, train
    root = tmp_path_factory.mktemp("cybershield")
    dirs = dict(models_dir=root / "models", processed_dir=root / "processed", reports_dir=root / "reports")
    train.run_training(synthetic_df, cfg=tiny_cfg, verbose=0, **dirs)
    baseline_model.run_baseline(tiny_cfg, **dirs)
    evaluate.run_evaluation(plots_dir=root / "plots", **dirs)
    return {"root": root, **dirs, "plots_dir": root / "plots"}
