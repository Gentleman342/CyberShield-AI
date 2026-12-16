"""Inference: load saved artifacts once and score comments. Fully offline."""
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.preprocessing import SimpleTokenizer, clean_text, pad_sequences
from src.utils import load_json

LABELS = config.LABEL_COLUMNS


class ArtifactsMissing(FileNotFoundError):
    pass


class CyberShieldPredictor:
    """Wraps model + tokenizer + thresholds. Uses the same cleaning/tokenising/padding as training."""

    def __init__(self, models_dir=None):
        import keras
        from src import lstm_model  # noqa: F401  (registers the custom loss)

        d = Path(models_dir or config.MODELS_DIR)
        needed = [config.MODEL_FILENAME, config.TOKENIZER_FILENAME, config.THRESHOLDS_FILENAME,
                  config.LABEL_MAPPING_FILENAME]
        missing = [n for n in needed if not (d / n).exists()]
        if missing:
            raise ArtifactsMissing(f"Missing model artifacts {missing} in {d}. Train first: python -m src.train")
        self.model = keras.models.load_model(d / config.MODEL_FILENAME, compile=False)
        self.tokenizer = SimpleTokenizer.load(d / config.TOKENIZER_FILENAME)
        self.thresholds = {k: float(v) for k, v in load_json(d / config.THRESHOLDS_FILENAME).items()}
        mapping = load_json(d / config.LABEL_MAPPING_FILENAME)
        self.labels = mapping["labels"]
        self.max_len = int(mapping["max_sequence_length"])

    # ---- core ----
    def _probs(self, texts, batch_size=512) -> np.ndarray:
        """Probabilities (n, 6). Blank inputs get zeros without calling the model."""
        out = np.zeros((len(texts), len(self.labels)), dtype=np.float32)
        idx = [i for i, t in enumerate(texts) if clean_text(t)]
        if idx:
            X = pad_sequences(self.tokenizer.texts_to_sequences([texts[i] for i in idx]), self.max_len)
            out[idx] = self.model.predict(X, batch_size=batch_size, verbose=0)
        return out

    def _result(self, text, probs) -> dict:
        blank = not clean_text(text)
        preds = {l: int(probs[i] >= self.thresholds.get(l, 0.5)) for i, l in enumerate(self.labels)}
        flagged = [l for l, v in preds.items() if v]
        status = "Empty input" if blank else ("Potentially toxic" if flagged else "Non-toxic")
        return {"comment": "" if text is None else str(text),
                "probabilities": {l: float(probs[i]) for i, l in enumerate(self.labels)},
                "predictions": preds, "flagged_labels": flagged,
                "overall_status": status, "is_toxic": bool(flagged),
                "max_probability": float(probs.max()) if not blank else 0.0}

    def predict(self, text) -> dict:
        return self._result(text, self._probs([text])[0])

    def predict_batch(self, texts, batch_size=512) -> list:
        texts = list(texts)
        probs = self._probs(texts, batch_size)
        return [self._result(t, probs[i]) for i, t in enumerate(texts)]

    def predict_dataframe(self, df: pd.DataFrame, text_column: str, batch_size=512, progress=None) -> pd.DataFrame:
        """Original columns + <label>_prob + <label>_pred + overall_status."""
        texts = df[text_column].tolist()
        chunks = []
        for s in range(0, len(texts), batch_size * 4):
            chunks.append(self._probs(texts[s:s + batch_size * 4], batch_size))
            if progress:
                progress(min(1.0, (s + batch_size * 4) / max(len(texts), 1)))
        probs = np.vstack(chunks) if chunks else np.zeros((0, len(self.labels)))
        out = df.copy()
        blank = np.array([not clean_text(t) for t in texts], dtype=bool)
        for i, l in enumerate(self.labels):
            out[f"{l}_prob"] = probs[:, i].round(4)
            out[f"{l}_pred"] = (probs[:, i] >= self.thresholds.get(l, 0.5)).astype(int)
        pred_cols = [f"{l}_pred" for l in self.labels]
        out["overall_status"] = np.where(blank, "Empty input",
                                         np.where(out[pred_cols].sum(axis=1) > 0, "Potentially toxic", "Non-toxic"))
        return out


def load_predictor(models_dir=None) -> CyberShieldPredictor:
    return CyberShieldPredictor(models_dir)


if __name__ == "__main__":
    import sys
    p = load_predictor()
    r = p.predict(" ".join(sys.argv[1:]) or "You are a wonderful person")
    print(r["overall_status"], {k: round(v, 3) for k, v in r["probabilities"].items()})
