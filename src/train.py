"""Train the Bidirectional LSTM: python -m src.train [--sample N] [--epochs N]"""
import argparse
import copy
from pathlib import Path

import numpy as np
import keras

from src import config
from src.data_loader import clean_dataset, load_raw
from src.lstm_model import build_bilstm, compute_pos_weights
from src.preprocessing import (SimpleTokenizer, pad_sequences, sequence_length_stats, coverage_at,
                               save_splits, split_data)
from src.utils import ensure_dirs, get_logger, save_json, set_seed

log = get_logger(__name__)
LABELS = config.LABEL_COLUMNS


def run_training(df=None, cfg: dict = None, sample: int = None, epochs: int = None,
                 models_dir=None, processed_dir=None, reports_dir=None, verbose: int = 1) -> dict:
    cfg = copy.deepcopy(cfg or config.CFG)
    if epochs:
        cfg["lstm"]["epochs"] = epochs
    models_dir = Path(models_dir or config.MODELS_DIR)
    reports_dir = Path(reports_dir or config.REPORTS_DIR)
    ensure_dirs(); models_dir.mkdir(parents=True, exist_ok=True); reports_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])

    # 1. data
    if df is None:
        df = load_raw()
    df, clean_report = clean_dataset(df)
    if sample and sample < len(df):
        df = df.sample(sample, random_state=cfg["seed"]).reset_index(drop=True)
    log.info("Cleaning report: %s", clean_report)

    # 2. split (test untouched until evaluate.py)
    d = cfg["data"]
    splits = split_data(df, d["val_size"], d["test_size"], cfg["seed"])
    save_splits(splits, processed_dir)
    log.info("Split sizes: %s", {k: len(v) for k, v in splits.items()})

    # 3. tokenizer fitted on TRAIN only
    p = cfg["preprocessing"]
    tok = SimpleTokenizer(p["max_vocab_size"], p["oov_token"]).fit(splits["train"][config.TEXT_COLUMN])
    max_len = p["max_sequence_length"]
    seqs = {k: tok.texts_to_sequences(v[config.TEXT_COLUMN]) for k, v in splits.items()}
    log.info("Train length stats: %s | coverage at %d: %.1f%%", sequence_length_stats(seqs["train"]),
             max_len, 100 * coverage_at(seqs["train"], max_len))
    X = {k: pad_sequences(v, max_len) for k, v in seqs.items()}
    Y = {k: splits[k][LABELS].values.astype("float32") for k in splits}

    # 4. model
    pos_w = compute_pos_weights(Y["train"], cfg["lstm"]["max_pos_weight"])
    log.info("Positive-class loss weights: %s", dict(zip(LABELS, np.round(pos_w, 2))))
    model = build_bilstm(tok.vocab_size, max_len, cfg, pos_w)
    if verbose:
        model.summary()

    model_path = models_dir / config.MODEL_FILENAME
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=cfg["lstm"]["patience"],
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(str(model_path), monitor="val_pr_auc", mode="max", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-5, verbose=1),
    ]
    hist = model.fit(X["train"], Y["train"], validation_data=(X["val"], Y["val"]),
                     epochs=cfg["lstm"]["epochs"], batch_size=cfg["lstm"]["batch_size"],
                     callbacks=callbacks, verbose=verbose)
    model.save(model_path)  # best weights (restored by EarlyStopping)

    # 5. artifacts
    tok.save(models_dir / config.TOKENIZER_FILENAME)
    save_json({"labels": LABELS, "index_to_label": {str(i): l for i, l in enumerate(LABELS)},
               "max_sequence_length": max_len, "vocab_size": tok.vocab_size,
               "pos_weights": dict(zip(LABELS, pos_w))}, models_dir / config.LABEL_MAPPING_FILENAME)
    thr_path = models_dir / config.THRESHOLDS_FILENAME
    if not thr_path.exists():  # provisional defaults; src.evaluate replaces them with val-tuned values
        save_json({l: 0.5 for l in LABELS}, thr_path)
    history = {k: [float(x) for x in v] for k, v in hist.history.items()}
    save_json(history, reports_dir / "training_history.json")
    log.info("Saved model + artifacts to %s", models_dir)
    return {"history": history, "clean_report": clean_report, "n_epochs_run": len(history["loss"])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train CyberShield BiLSTM")
    ap.add_argument("--sample", type=int, default=None, help="use only N rows (quick CPU test)")
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()
    run_training(sample=a.sample, epochs=a.epochs)
