"""Bidirectional LSTM architecture (TensorFlow/Keras 3) and the weighted loss."""
import warnings

import numpy as np
import keras
from keras import layers, ops

from src import config

N_LABELS = len(config.LABEL_COLUMNS)

# Keras 3.x prints a misleading "layer does not support masking" warning for LSTM/Bidirectional even
# though the mask IS applied (verified: output is identical for 10 vs 20 padded positions).
warnings.filterwarnings("ignore", message=".*was passed an input with a mask attached.*")


@keras.saving.register_keras_serializable(package="cybershield")
class WeightedBCE(keras.losses.Loss):
    """Binary cross-entropy with a per-label weight on the POSITIVE term.

    Keras' `class_weight` does not support multi-label outputs, so rare labels
    (threat, identity_hate, severe_toxic) are up-weighted here instead.
    """

    def __init__(self, pos_weight=None, name="weighted_bce", **kwargs):
        super().__init__(name=name, **kwargs)
        self.pos_weight = [float(w) for w in pos_weight] if pos_weight is not None else None

    def call(self, y_true, y_pred):
        y_true = ops.cast(y_true, y_pred.dtype)
        p = ops.clip(y_pred, 1e-7, 1 - 1e-7)
        w = ops.convert_to_tensor(self.pos_weight, dtype=p.dtype) if self.pos_weight else 1.0
        loss = -(w * y_true * ops.log(p) + (1.0 - y_true) * ops.log(1.0 - p))
        return ops.mean(loss, axis=-1)

    def get_config(self):
        cfg = super().get_config()
        cfg["pos_weight"] = self.pos_weight
        return cfg


def compute_pos_weights(y: np.ndarray, max_weight: float = 10.0) -> list:
    """sqrt(negatives / positives), clipped to [1, max_weight].

    The raw ratio is ~100x+ for the rarest labels, which destabilises training; the square
    root is a common softening. Per-label thresholds (tuned later) handle residual calibration.
    """
    pos = y.sum(axis=0).astype(float)
    neg = len(y) - pos
    w = np.sqrt(neg / np.maximum(pos, 1.0))
    return [float(x) for x in np.clip(w, 1.0, max_weight)]


def build_bilstm(vocab_size: int, max_len: int, cfg: dict = None, pos_weight=None) -> keras.Model:
    """Input -> Embedding(mask) -> BiLSTM -> Dropout -> Dense(ReLU) -> Dropout -> Dense(6, sigmoid).

    * Embedding: learns dense word vectors from scratch (no external download; offline).
      mask_zero=True makes the LSTM skip padding positions.
    * Bidirectional LSTM: reads the comment left-to-right and right-to-left, so each position
      sees context on both sides (e.g. negations before and objects after an insult).
    * Dropout + Dense: regularisation and a small non-linear head.
    * 6 sigmoids: independent probabilities -> multi-label.
    """
    c = (cfg or config.CFG)["lstm"]
    inp = layers.Input(shape=(max_len,), dtype="int32", name="tokens")
    x = layers.Embedding(vocab_size, c["embedding_dim"], mask_zero=True, name="embedding")(inp)
    x = layers.Bidirectional(layers.LSTM(c["lstm_units"]), name="bilstm")(x)
    x = layers.Dropout(c["dropout"], name="dropout_1")(x)
    x = layers.Dense(c["dense_units"], activation="relu", name="dense_relu")(x)
    x = layers.Dropout(c["dropout"], name="dropout_2")(x)
    out = layers.Dense(N_LABELS, activation="sigmoid", name="labels")(x)
    model = keras.Model(inp, out, name="cybershield_bilstm")
    model.compile(
        optimizer=keras.optimizers.Adam(c["learning_rate"]),
        loss=WeightedBCE(pos_weight),
        metrics=[keras.metrics.AUC(curve="PR", multi_label=True, name="pr_auc"),
                 keras.metrics.AUC(curve="ROC", multi_label=True, name="roc_auc")],
    )
    return model
