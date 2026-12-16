"""Evaluation, threshold tuning, plots and baseline-vs-BiLSTM comparison.

Run: python -m src.evaluate
Thresholds are tuned on the VALIDATION split only; the TEST split is used once for reporting.
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score)

from src import config
from src.preprocessing import SimpleTokenizer, load_splits, pad_sequences
from src.utils import ensure_dirs, get_logger, load_json, save_json

log = get_logger(__name__)
LABELS = config.LABEL_COLUMNS


# ---------------- thresholds & metrics ----------------
def tune_thresholds(y_val: np.ndarray, p_val: np.ndarray, grid=None) -> dict:
    """Per-label threshold maximising F1 on validation data (ties -> closest to 0.5).
    Labels with no positives in validation fall back to 0.5."""
    grid = np.linspace(0.02, 0.98, 97) if grid is None else grid
    out = {}
    for j, label in enumerate(LABELS):
        y = y_val[:, j]
        if y.sum() == 0:
            out[label] = 0.5
            continue
        best_t, best_f = 0.5, -1.0
        for t in grid:
            pred = p_val[:, j] >= t
            tp = float((pred & (y == 1)).sum())
            denom = 2 * tp + float((pred & (y == 0)).sum()) + float((~pred & (y == 1)).sum())
            f = 2 * tp / denom if denom else 0.0
            if f > best_f + 1e-12 or (abs(f - best_f) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)):
                best_t, best_f = float(t), f
        out[label] = round(best_t, 3)
    return out


def _safe(fn, *a):
    try:
        return float(fn(*a))
    except ValueError:  # only one class present
        return None


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, thresholds: dict) -> dict:
    thr = np.array([thresholds[l] for l in LABELS])
    pred = (probs >= thr).astype(int)
    P, R, F, S = precision_recall_fscore_support(y_true, pred, average=None, zero_division=0)
    per = {}
    for j, l in enumerate(LABELS):
        tn, fp, fn, tp = confusion_matrix(y_true[:, j], pred[:, j], labels=[0, 1]).ravel()
        per[l] = {"precision": float(P[j]), "recall": float(R[j]), "f1": float(F[j]), "support": int(S[j]),
                  "threshold": float(thr[j]),
                  "pr_auc": _safe(average_precision_score, y_true[:, j], probs[:, j]) if S[j] else None,
                  "roc_auc": _safe(roc_auc_score, y_true[:, j], probs[:, j]),
                  "accuracy": float((pred[:, j] == y_true[:, j]).mean()),
                  "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, pred, average="micro", zero_division=0)
    _, _, maf, _ = precision_recall_fscore_support(y_true, pred, average="macro", zero_division=0)
    _, _, wf, _ = precision_recall_fscore_support(y_true, pred, average="weighted", zero_division=0)
    mean = lambda k: float(np.mean([v[k] for v in per.values() if v[k] is not None])) if any(
        v[k] is not None for v in per.values()) else None
    overall = {"micro_precision": float(mp), "micro_recall": float(mr), "micro_f1": float(mf),
               "macro_f1": float(maf), "weighted_f1": float(wf),
               "macro_pr_auc": mean("pr_auc"), "macro_roc_auc": mean("roc_auc"),
               "subset_accuracy": float((pred == y_true).all(axis=1).mean()),
               "mean_label_accuracy": float((pred == y_true).mean())}
    return {"per_label": per, "overall": overall, "n_samples": int(len(y_true))}


def format_report(title: str, m: dict) -> str:
    lines = [title, "=" * len(title), f"{'label':14s}{'prec':>8s}{'recall':>8s}{'f1':>8s}{'support':>9s}{'thr':>7s}{'PR-AUC':>9s}{'ROC-AUC':>9s}"]
    f = lambda v: "   n/a" if v is None else f"{v:9.4f}"
    for l, v in m["per_label"].items():
        lines.append(f"{l:14s}{v['precision']:8.4f}{v['recall']:8.4f}{v['f1']:8.4f}{v['support']:9d}{v['threshold']:7.2f}{f(v['pr_auc'])}{f(v['roc_auc'])}")
    o = m["overall"]
    lines += ["", f"micro F1 {o['micro_f1']:.4f} | macro F1 {o['macro_f1']:.4f} | weighted F1 {o['weighted_f1']:.4f}",
              f"subset (exact-match) accuracy {o['subset_accuracy']:.4f} | mean per-label accuracy {o['mean_label_accuracy']:.4f}",
              "Note: accuracy is inflated by the majority 'clean' class; rely on F1 / PR-AUC for rare labels."]
    return "\n".join(lines)


# ---------------- plots ----------------
def _save(fig, plots_dir, name):
    Path(plots_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(plots_dir) / name, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_history(hist: dict, plots_dir):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, (k, title) in zip(ax, [("loss", "Weighted BCE loss"), ("pr_auc", "PR-AUC (macro)"), ("roc_auc", "ROC-AUC (macro)")]):
        if k in hist:
            a.plot(range(1, len(hist[k]) + 1), hist[k], marker="o", label="train")
        if f"val_{k}" in hist:
            a.plot(range(1, len(hist[f"val_{k}"]) + 1), hist[f"val_{k}"], marker="o", label="validation")
        a.set_title(title); a.set_xlabel("epoch"); a.legend()
    _save(fig, plots_dir, "training_history.png")


def plot_confusion_matrices(m: dict, plots_dir, name="confusion_matrices_bilstm.png", title="BiLSTM"):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for a, l in zip(axes.ravel(), LABELS):
        v = m["per_label"][l]
        cm = np.array([[v["tn"], v["fp"]], [v["fn"], v["tp"]]])
        a.imshow(cm, cmap="Blues")
        for (i, j), c in np.ndenumerate(cm):
            a.text(j, i, f"{c:,}", ha="center", va="center", color="white" if c > cm.max() / 2 else "black")
        a.set_xticks([0, 1], ["pred 0", "pred 1"]); a.set_yticks([0, 1], ["true 0", "true 1"])
        a.set_title(f"{l} (thr={v['threshold']:.2f})")
    fig.suptitle(f"Confusion matrices - {title} (test set)")
    _save(fig, plots_dir, name)


def plot_pr_curves(y, curves: dict, plots_dir):
    """curves: model name -> probs array."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for a, (j, l) in zip(axes.ravel(), enumerate(LABELS)):
        for name, p in curves.items():
            if y[:, j].sum() == 0:
                continue
            pr, rc, _ = precision_recall_curve(y[:, j], p[:, j])
            a.plot(rc, pr, label=f"{name} (AP={average_precision_score(y[:, j], p[:, j]):.3f})")
        a.set_title(l); a.set_xlabel("recall"); a.set_ylabel("precision"); a.legend(fontsize=8)
    fig.suptitle("Precision-Recall curves (test set)")
    _save(fig, plots_dir, "pr_curves.png")


def plot_f1_comparison(metrics: dict, plots_dir):
    """metrics: model name -> metrics dict."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    x = np.arange(len(LABELS)); w = 0.8 / max(len(metrics), 1)
    for k, (name, m) in enumerate(metrics.items()):
        axes[0].bar(x + k * w, [m["per_label"][l]["f1"] for l in LABELS], w, label=name)
    axes[0].set_xticks(x + w * (len(metrics) - 1) / 2, LABELS, rotation=25); axes[0].set_ylim(0, 1)
    axes[0].set_title("F1 per label"); axes[0].legend()
    main = list(metrics.values())[-1]
    for k, key in enumerate(("precision", "recall", "f1")):
        axes[1].bar(x + k * 0.27, [main["per_label"][l][key] for l in LABELS], 0.27, label=key)
    axes[1].set_xticks(x + 0.27, LABELS, rotation=25); axes[1].set_ylim(0, 1)
    axes[1].set_title(f"Precision / Recall / F1 - {list(metrics)[-1]}"); axes[1].legend()
    _save(fig, plots_dir, "precision_recall_f1.png")


# ---------------- comparison ----------------
def comparison_table(metrics: dict) -> pd.DataFrame:
    keys = [("micro_f1", "Micro F1"), ("macro_f1", "Macro F1"), ("weighted_f1", "Weighted F1"),
            ("macro_pr_auc", "Macro PR-AUC"), ("macro_roc_auc", "Macro ROC-AUC"),
            ("subset_accuracy", "Exact-match accuracy"), ("mean_label_accuracy", "Mean per-label accuracy")]
    return pd.DataFrame({name: [m["overall"][k] for k, _ in keys] for name, m in metrics.items()},
                        index=[lab for _, lab in keys]).round(4)


def comparison_text(metrics: dict) -> str:
    """Auto-generated from the actual numbers; nothing is hard-coded."""
    if len(metrics) < 2:
        return "Only one model evaluated; run `python -m src.baseline_model` for a comparison."
    (bn, b), (ln, l) = list(metrics.items())[0], list(metrics.items())[-1]
    d = l["overall"]["macro_f1"] - b["overall"]["macro_f1"]
    winner = ln if d > 0 else bn
    lines = [f"**{winner}** has the higher macro F1 on the test set "
             f"({ln}: {l['overall']['macro_f1']:.4f} vs {bn}: {b['overall']['macro_f1']:.4f}, difference {abs(d):.4f})."]
    better = [x for x in LABELS if l["per_label"][x]["f1"] > b["per_label"][x]["f1"]]
    lines.append(f"{ln} is better on {len(better)}/6 labels" + (f": {', '.join(better)}." if better else "."))
    lines.append("Interpretation guide: a BiLSTM can use word order and context (e.g. negation, sarcasm-like "
                 "phrasing), while TF-IDF + Logistic Regression relies on word/phrase presence and is a very strong "
                 "baseline for keyword-driven toxicity. Small gaps are within normal run-to-run variance (single seed); "
                 "rare labels (few test positives) have noisy F1.")
    return "\n\n".join(lines)


# ---------------- orchestration ----------------
def _lstm_probs(models_dir: Path, splits: dict):
    import keras
    from src import lstm_model  # noqa: F401
    model = keras.models.load_model(models_dir / config.MODEL_FILENAME, compile=False)
    tok = SimpleTokenizer.load(models_dir / config.TOKENIZER_FILENAME)
    max_len = load_json(models_dir / config.LABEL_MAPPING_FILENAME)["max_sequence_length"]
    out = {}
    for k in ("val", "test"):
        X = pad_sequences(tok.texts_to_sequences(splits[k][config.TEXT_COLUMN]), max_len)
        out[k] = model.predict(X, batch_size=512, verbose=0)
    return out


def run_evaluation(models_dir=None, processed_dir=None, reports_dir=None, plots_dir=None) -> dict:
    models_dir = Path(models_dir or config.MODELS_DIR)
    reports_dir = Path(reports_dir or config.REPORTS_DIR)
    plots_dir = Path(plots_dir or config.PLOTS_DIR)
    ensure_dirs(); reports_dir.mkdir(parents=True, exist_ok=True); plots_dir.mkdir(parents=True, exist_ok=True)

    splits = load_splits(processed_dir)
    y_val, y_test = splits["val"][LABELS].values, splits["test"][LABELS].values

    probs = _lstm_probs(models_dir, splits)
    thr = tune_thresholds(y_val, probs["val"])                 # validation only
    save_json(thr, models_dir / config.THRESHOLDS_FILENAME)
    m_lstm = compute_metrics(y_test, probs["test"], thr)       # test used once
    m_default = compute_metrics(y_test, probs["test"], {l: 0.5 for l in LABELS})
    save_json(m_lstm, reports_dir / "bilstm_metrics.json")
    save_json({"tuned_thresholds": m_lstm["overall"], "fixed_0.5": m_default["overall"]},
              reports_dir / "bilstm_threshold_effect.json")
    (reports_dir / "bilstm_classification_report.txt").write_text(
        format_report("Bidirectional LSTM (test set, tuned thresholds)", m_lstm) + "\n\n" +
        format_report("Bidirectional LSTM (test set, fixed 0.5 for reference)", m_default), encoding="utf-8")

    all_metrics = {}
    curves = {"BiLSTM": probs["test"]}
    base_path = models_dir / config.BASELINE_FILENAME
    if base_path.exists():
        base = joblib.load(base_path)
        bp_val = base.predict_proba(splits["val"][config.TEXT_COLUMN])
        bp_test = base.predict_proba(splits["test"][config.TEXT_COLUMN])
        b_thr = tune_thresholds(y_val, bp_val)
        all_metrics["TF-IDF + LogReg"] = compute_metrics(y_test, bp_test, b_thr)
        curves["TF-IDF + LogReg"] = bp_test
    else:
        log.warning("Baseline model not found; run `python -m src.baseline_model` for the comparison.")
    all_metrics["BiLSTM"] = m_lstm

    table = comparison_table(all_metrics)
    table.to_csv(reports_dir / "model_comparison.csv")
    (reports_dir / "comparison.md").write_text(
        "# Model comparison (test set)\n\n" + table.to_markdown() + "\n\n" + comparison_text(all_metrics) + "\n",
        encoding="utf-8") if _has_tabulate() else (reports_dir / "comparison.md").write_text(
        "# Model comparison (test set)\n\n```\n" + table.to_string() + "\n```\n\n" + comparison_text(all_metrics) + "\n",
        encoding="utf-8")

    hist_path = reports_dir / "training_history.json"
    if hist_path.exists():
        plot_history(load_json(hist_path), plots_dir)
    plot_confusion_matrices(m_lstm, plots_dir)
    plot_pr_curves(y_test, curves, plots_dir)
    plot_f1_comparison(all_metrics, plots_dir)
    log.info("\n%s", format_report("BiLSTM (test)", m_lstm))
    log.info("\n%s", table.to_string())
    return {"metrics": all_metrics, "thresholds": thr}


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    run_evaluation()
