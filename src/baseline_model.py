"""Baseline: TF-IDF + One-vs-Rest Logistic Regression (class-balanced)."""
import copy
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from src import config
from src.preprocessing import TOKEN_PATTERN, clean_text, load_splits
from src.utils import ensure_dirs, get_logger, save_json

log = get_logger(__name__)
LABELS = config.LABEL_COLUMNS


def build_baseline(cfg: dict = None) -> Pipeline:
    b = (cfg or config.CFG)["baseline"]
    vec = TfidfVectorizer(preprocessor=clean_text, token_pattern=TOKEN_PATTERN, lowercase=False,
                          ngram_range=tuple(b["ngram_range"]), max_features=b["tfidf_max_features"],
                          sublinear_tf=True, min_df=2, dtype=np.float32)
    clf = OneVsRestClassifier(LogisticRegression(C=b["C"], solver="liblinear", class_weight="balanced",
                                                 max_iter=200, random_state=config.SEED))
    return Pipeline([("tfidf", vec), ("clf", clf)])


def run_baseline(cfg: dict = None, models_dir=None, processed_dir=None, reports_dir=None) -> dict:
    """Fit on the train split, tune thresholds on val, report on test."""
    from src import evaluate  # lazy: evaluate imports this module

    cfg = cfg or config.CFG
    models_dir = Path(models_dir or config.MODELS_DIR)
    reports_dir = Path(reports_dir or config.REPORTS_DIR)
    ensure_dirs(); models_dir.mkdir(parents=True, exist_ok=True); reports_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(processed_dir)
    tr, va, te = splits["train"], splits["val"], splits["test"]
    empty = [l for l in LABELS if tr[l].sum() == 0 or tr[l].sum() == len(tr)]
    if empty:
        raise ValueError(f"Labels with a single class in the train split cannot be learned: {empty}")

    model = build_baseline(cfg)
    log.info("Fitting TF-IDF + Logistic Regression on %d rows ...", len(tr))
    model.fit(tr[config.TEXT_COLUMN], tr[LABELS].values)
    joblib.dump(model, models_dir / config.BASELINE_FILENAME)

    p_val = model.predict_proba(va[config.TEXT_COLUMN])
    p_test = model.predict_proba(te[config.TEXT_COLUMN])
    thr = evaluate.tune_thresholds(va[LABELS].values, p_val)
    metrics = evaluate.compute_metrics(te[LABELS].values, p_test, thr)
    save_json(metrics, reports_dir / "baseline_metrics.json")
    save_json(thr, reports_dir / "baseline_thresholds.json")
    (reports_dir / "baseline_classification_report.txt").write_text(
        evaluate.format_report("TF-IDF + Logistic Regression (test set)", metrics), encoding="utf-8")
    log.info("Baseline macro F1 (test): %.4f", metrics["overall"]["macro_f1"])
    return metrics


if __name__ == "__main__":
    run_baseline()
