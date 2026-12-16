"""Text cleaning, tokenizer, padding and leakage-free train/val/test splitting."""
import html
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.utils import get_logger, load_json, save_json

log = get_logger(__name__)
LABELS = config.LABEL_COLUMNS

PAD_INDEX, OOV_INDEX = 0, 1

_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.I)
_REPEAT_RE = re.compile(r"(.)\1{3,}")
_WS_RE = re.compile(r"\s+")
# words (keeping apostrophes so "don't" stays one token and negation is preserved),
# censored words like "f***", and the emphasis marks ! and ?
_TOKEN_RE = re.compile(r"[a-z0-9'*]+|[!?]")
TOKEN_PATTERN = r"[a-z0-9'*]+|[!?]"


# ---------------- cleaning ----------------
def clean_text(text) -> str:
    """Normalise a comment. Missing / non-string input becomes ''.

    Keeps stop words and negations. Replaces URLs with 'url', strips HTML tags,
    lowercases, collapses runs of 4+ identical characters to 3 ('sooooo' -> 'sooo'),
    and normalises whitespace.
    """
    if text is None or (not isinstance(text, str) and pd.isna(text)):
        return ""
    s = html.unescape(str(text))
    s = _TAG_RE.sub(" ", s)
    s = _URL_RE.sub(" url ", s)
    s = s.replace("’", "'").replace("‘", "'")
    s = s.lower()
    s = _REPEAT_RE.sub(r"\1\1\1", s)
    return _WS_RE.sub(" ", s).strip()


def tokenize_text(text) -> list:
    """clean_text followed by regex tokenisation."""
    out = []
    for tok in _TOKEN_RE.findall(clean_text(text)):
        tok = tok.strip("'")
        if tok and set(tok) != {"*"}:
            out.append(tok)
    return out


# ---------------- tokenizer ----------------
class SimpleTokenizer:
    """Word-index tokenizer. 0 = padding, 1 = out-of-vocabulary, words start at 2.

    Fit on TRAINING text only (no leakage). Serialises to plain JSON so the exact same
    mapping is used at inference, independent of the Keras version.
    """

    def __init__(self, max_vocab_size: int = 30000, oov_token: str = "<OOV>"):
        self.max_vocab_size = int(max_vocab_size)
        self.oov_token = oov_token
        self.word_index = {}

    def fit(self, texts) -> "SimpleTokenizer":
        counter = Counter()
        for t in texts:
            counter.update(tokenize_text(t))
        keep = counter.most_common(max(self.max_vocab_size - 2, 0))
        self.word_index = {w: i + 2 for i, (w, _) in enumerate(keep)}
        return self

    @property
    def vocab_size(self) -> int:
        """Embedding input size: words + padding + OOV."""
        return len(self.word_index) + 2

    def texts_to_sequences(self, texts) -> list:
        wi = self.word_index
        return [[wi.get(tok, OOV_INDEX) for tok in tokenize_text(t)] for t in texts]

    def to_dict(self) -> dict:
        return {"max_vocab_size": self.max_vocab_size, "oov_token": self.oov_token,
                "pad_index": PAD_INDEX, "oov_index": OOV_INDEX, "word_index": self.word_index}

    @classmethod
    def from_dict(cls, d: dict) -> "SimpleTokenizer":
        tok = cls(d["max_vocab_size"], d.get("oov_token", "<OOV>"))
        tok.word_index = {k: int(v) for k, v in d["word_index"].items()}
        return tok

    def save(self, path) -> None:
        save_json(self.to_dict(), path)

    @classmethod
    def load(cls, path) -> "SimpleTokenizer":
        return cls.from_dict(load_json(path))


def pad_sequences(seqs, maxlen: int, padding: str = "post", truncating: str = "post") -> np.ndarray:
    """Pad/truncate to a fixed length with 0. Post-padding pairs with Embedding(mask_zero=True)."""
    out = np.zeros((len(seqs), maxlen), dtype=np.int32)
    for i, s in enumerate(seqs):
        if not s:
            continue
        s = s[:maxlen] if truncating == "post" else s[-maxlen:]
        if padding == "post":
            out[i, :len(s)] = s
        else:
            out[i, maxlen - len(s):] = s
    return out


def sequence_length_stats(seqs) -> dict:
    """Length percentiles used to choose max_sequence_length."""
    lens = np.array([len(s) for s in seqs])
    if len(lens) == 0:
        return {}
    q = {f"p{p}": float(np.percentile(lens, p)) for p in (50, 75, 90, 95, 99)}
    return {"min": int(lens.min()), "mean": round(float(lens.mean()), 2), "max": int(lens.max()), **q}


def coverage_at(seqs, maxlen: int) -> float:
    """Share of comments that fit entirely within maxlen tokens."""
    lens = np.array([len(s) for s in seqs])
    return float((lens <= maxlen).mean()) if len(lens) else 0.0


# ---------------- splitting ----------------
def _stratify_key(df: pd.DataFrame) -> pd.Series:
    """Single-label key for multi-label stratification: each comment is keyed by its RAREST
    positive label ('none' if clean). Keys with <3 members are merged so every split can
    receive them. Rare labels are therefore spread across the splits."""
    L = df[LABELS].values
    freq = L.sum(axis=0)
    key = np.full(len(df), "none", dtype=object)
    for j in np.argsort(-freq):           # most frequent first -> rarest overwrites last
        key[L[:, j] == 1] = LABELS[j]
    s = pd.Series(key, index=df.index)
    small = s.map(s.value_counts()) < 3
    s[small] = "rare_other"
    if (s == "rare_other").sum() < 3:
        s[s == "rare_other"] = s.mode().iloc[0]
    return s


def split_data(df: pd.DataFrame, val_size: float = 0.15, test_size: float = 0.15, seed: int = config.SEED) -> dict:
    """Reproducible, mutually exclusive train/val/test split stratified on the rarest label.
    The test set is carved off first and is never used for tuning."""
    key = _stratify_key(df)
    trainval, test = train_test_split(df, test_size=test_size, random_state=seed, stratify=key)
    key_tv = _stratify_key(trainval)
    train, val = train_test_split(trainval, test_size=val_size / (1 - test_size),
                                  random_state=seed, stratify=key_tv)
    splits = {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True),
              "test": test.reset_index(drop=True)}
    assert_disjoint(splits)
    return splits


def assert_disjoint(splits: dict) -> None:
    ids = {k: set(v[config.ID_COLUMN]) for k, v in splits.items()}
    names = list(ids)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if ids[names[i]] & ids[names[j]]:
                raise AssertionError(f"Data leakage: ids shared between {names[i]} and {names[j]}")


def save_splits(splits: dict, processed_dir=None) -> None:
    d = Path(processed_dir or config.DATA_PROCESSED_DIR)
    d.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part.to_csv(d / f"{name}.csv", index=False)


def load_splits(processed_dir=None) -> dict:
    d = Path(processed_dir or config.DATA_PROCESSED_DIR)
    missing = [n for n in config.SPLIT_NAMES if not (d / f"{n}.csv").exists()]
    if missing:
        raise FileNotFoundError(f"Missing split files {missing} in {d}. Run: python -m src.train")
    return {n: pd.read_csv(d / f"{n}.csv", keep_default_na=False, na_values=[]) for n in config.SPLIT_NAMES}


def split_summary(splits: dict) -> pd.DataFrame:
    rows = []
    for name, part in splits.items():
        row = {"split": name, "rows": len(part)}
        for l in LABELS:
            row[f"{l}_%"] = round(part[l].mean() * 100, 3)
        rows.append(row)
    return pd.DataFrame(rows)
