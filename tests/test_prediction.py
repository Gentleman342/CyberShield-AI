import numpy as np
import pandas as pd
import pytest

from src import config, evaluate
from src.lstm_model import WeightedBCE, build_bilstm, compute_pos_weights
from src.predict import ArtifactsMissing, CyberShieldPredictor
from src.utils import load_json

LABELS = config.LABEL_COLUMNS


@pytest.fixture(scope="module")
def predictor(trained):
    return CyberShieldPredictor(trained["models_dir"])


def test_artifacts_created(trained):
    for n in (config.MODEL_FILENAME, config.TOKENIZER_FILENAME, config.THRESHOLDS_FILENAME,
              config.LABEL_MAPPING_FILENAME):
        assert (trained["models_dir"] / n).exists()
    thr = load_json(trained["models_dir"] / config.THRESHOLDS_FILENAME)
    assert set(thr) == set(LABELS) and all(0 < v < 1 for v in thr.values())


def test_missing_artifacts_raise(tmp_path):
    with pytest.raises(ArtifactsMissing):
        CyberShieldPredictor(tmp_path)


def test_output_structure(predictor):
    r = predictor.predict("you are a stupid idiot")
    assert set(r) >= {"comment", "probabilities", "predictions", "overall_status", "flagged_labels"}
    assert list(r["probabilities"]) == LABELS and list(r["predictions"]) == LABELS
    assert all(0.0 <= p <= 1.0 for p in r["probabilities"].values())
    assert all(v in (0, 1) for v in r["predictions"].values())
    assert r["comment"] == "you are a stupid idiot"


def test_predictions_follow_saved_thresholds(predictor):
    r = predictor.predict("kill you moron hateful scum")
    for l in LABELS:
        assert r["predictions"][l] == int(r["probabilities"][l] >= predictor.thresholds[l])
    assert r["is_toxic"] == bool(r["flagged_labels"])
    assert r["overall_status"] == ("Potentially toxic" if r["flagged_labels"] else "Non-toxic")


@pytest.mark.parametrize("text", ["", "   ", None])
def test_empty_text(predictor, text):
    r = predictor.predict(text)
    assert r["overall_status"] == "Empty input" and not r["is_toxic"]
    assert all(p == 0.0 for p in r["probabilities"].values())


@pytest.mark.parametrize("text", ["hi", "Thanks for the edit, great article.", "word " * 5000,
                                  "kill idiot " * 300, "ünïcödé 😀 <b>html</b> http://x.y"])
def test_short_long_normal_weird_text(predictor, text):
    r = predictor.predict(text)
    assert np.isfinite(list(r["probabilities"].values())).all()


def test_multiple_categories_possible(predictor):
    """Multi-label: probabilities are independent sigmoids (they need not sum to 1)."""
    r = predictor.predict("idiot moron kill die damn hateful")
    assert sum(r["probabilities"].values()) != pytest.approx(1.0)


def test_batch_matches_single(predictor):
    texts = ["good page thanks", "", "stupid idiot loser", "never not hello"]
    batch = predictor.predict_batch(texts)
    assert len(batch) == 4 and batch[1]["overall_status"] == "Empty input"
    for t, b in zip(texts, batch):
        assert predictor.predict(t)["probabilities"] == pytest.approx(b["probabilities"], abs=1e-5)


def test_predict_dataframe(predictor):
    df = pd.DataFrame({"txt": ["nice", "you moron", None], "other": [1, 2, 3]})
    out = predictor.predict_dataframe(df, "txt")
    assert len(out) == 3 and "other" in out
    for l in LABELS:
        assert f"{l}_prob" in out and f"{l}_pred" in out
    assert out["overall_status"].iloc[2] == "Empty input"


def test_loaded_model_is_deterministic(trained):
    a = CyberShieldPredictor(trained["models_dir"]).predict("idiot page")
    b = CyberShieldPredictor(trained["models_dir"]).predict("idiot page")
    assert a["probabilities"] == b["probabilities"]


# ---- model / loss ----
def test_model_shape_and_sigmoid_range(tiny_cfg):
    m = build_bilstm(100, 30, tiny_cfg)
    out = m.predict(np.random.randint(0, 100, (5, 30)), verbose=0)
    assert out.shape == (5, 6) and (out >= 0).all() and (out <= 1).all()


def test_pos_weights_rare_labels_higher():
    y = np.zeros((1000, 6)); y[:500, 0] = 1; y[:5, 3] = 1
    w = compute_pos_weights(y, max_weight=10)
    assert w[3] > w[0] >= 1.0 and max(w) <= 10


def test_weighted_loss_penalises_missed_positives_more():
    import keras
    y = np.array([[1.0, 0, 0, 0, 0, 0]], dtype="float32"); p = np.full((1, 6), 0.1, dtype="float32")
    plain = float(WeightedBCE(None)(y, p)); weighted = float(WeightedBCE([5] * 6)(y, p))
    assert weighted > plain


# ---- evaluation ----
def test_threshold_tuning_is_per_label_and_valid():
    rng = np.random.default_rng(0)
    y = (rng.random((500, 6)) < 0.1).astype(int)
    p = np.clip(y * 0.6 + rng.random((500, 6)) * 0.4, 0, 1)
    thr = evaluate.tune_thresholds(y, p)
    assert set(thr) == set(LABELS) and all(0 < v < 1 for v in thr.values())
    assert evaluate.tune_thresholds(np.zeros((10, 6), int), rng.random((10, 6)))["toxic"] == 0.5


def test_metrics_perfect_prediction():
    y = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]] * 5)
    m = evaluate.compute_metrics(y, y.astype(float), {l: 0.5 for l in LABELS})
    assert m["overall"]["micro_f1"] == 1.0 and m["overall"]["subset_accuracy"] == 1.0
    assert m["per_label"]["threat"]["support"] == 0 and m["per_label"]["threat"]["pr_auc"] is None


def test_evaluation_outputs(trained):
    for n in ("bilstm_metrics.json", "baseline_metrics.json", "model_comparison.csv", "comparison.md",
              "bilstm_classification_report.txt", "training_history.json"):
        assert (trained["reports_dir"] / n).exists(), n
    for n in ("confusion_matrices_bilstm.png", "pr_curves.png", "precision_recall_f1.png", "training_history.png"):
        assert (trained["plots_dir"] / n).exists(), n
