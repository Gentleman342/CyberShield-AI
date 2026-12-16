import numpy as np
import pandas as pd
import pytest

from src import config
from src.preprocessing import (SimpleTokenizer, assert_disjoint, clean_text, load_splits, pad_sequences,
                               save_splits, sequence_length_stats, split_data, tokenize_text)


def test_clean_text_basics():
    assert clean_text("Hello <b>World</b>!!") == "hello world !!"
    assert clean_text("see http://x.com/a?b=1 now") == "see url now"
    assert clean_text("sooooooo   good") == "sooo good"
    assert clean_text("&amp; it&#39;s") == "& it's"


@pytest.mark.parametrize("bad", [None, float("nan"), pd.NA, "", "   \n"])
def test_missing_values_become_empty(bad):
    assert clean_text(bad) == ""


def test_negations_and_stopwords_preserved():
    toks = tokenize_text("I do NOT like this, never and no way")
    for w in ("not", "never", "no", "this", "i"):
        assert w in toks
    assert "don't" in tokenize_text("I don't know")


def test_censored_words_kept_but_lone_asterisks_dropped():
    toks = tokenize_text("what the f*** *** ok")
    assert "f***" in toks and "***" not in toks


def test_tokenizer_fit_encode_oov_and_roundtrip(tmp_path):
    tok = SimpleTokenizer(max_vocab_size=10).fit(["good good bad", "good ugly"])
    seq = tok.texts_to_sequences(["good zzzunknown"])[0]
    assert seq[0] == tok.word_index["good"] >= 2 and seq[1] == 1
    assert tok.vocab_size == len(tok.word_index) + 2
    tok.save(tmp_path / "t.json")
    assert SimpleTokenizer.load(tmp_path / "t.json").texts_to_sequences(["good bad"]) == tok.texts_to_sequences(["good bad"])


def test_vocab_cap():
    tok = SimpleTokenizer(max_vocab_size=5).fit(["a1 b2 c3 d4 e5 f6 g7"])
    assert tok.vocab_size <= 5


def test_tokenizer_fit_uses_only_given_texts():
    tok = SimpleTokenizer().fit(["alpha beta"])
    assert "gamma" not in tok.word_index  # words from unseen splits are OOV, not leaked in


def test_padding_and_truncation():
    out = pad_sequences([[1, 2, 3], [4, 5, 6, 7, 8, 9], []], maxlen=4)
    assert out.shape == (3, 4)
    assert out[0].tolist() == [1, 2, 3, 0]
    assert out[1].tolist() == [4, 5, 6, 7]
    assert out[2].tolist() == [0, 0, 0, 0]
    assert pad_sequences([[1, 2]], 4, padding="pre")[0].tolist() == [0, 0, 1, 2]


def test_sequence_length_stats():
    s = sequence_length_stats([[1] * n for n in range(1, 101)])
    assert s["min"] == 1 and s["max"] == 100 and s["p50"] == pytest.approx(50.5)


def test_split_is_disjoint_reproducible_and_complete(synthetic_df):
    a = split_data(synthetic_df, 0.15, 0.15, seed=1)
    b = split_data(synthetic_df, 0.15, 0.15, seed=1)
    assert sum(len(v) for v in a.values()) == len(synthetic_df)
    assert_disjoint(a)
    assert a["test"][config.ID_COLUMN].tolist() == b["test"][config.ID_COLUMN].tolist()
    n = len(synthetic_df)
    assert abs(len(a["test"]) / n - 0.15) < 0.02 and abs(len(a["val"]) / n - 0.15) < 0.02


def test_split_preserves_label_rates(synthetic_df):
    s = split_data(synthetic_df)
    overall = synthetic_df[config.LABEL_COLUMNS].mean()
    for part in s.values():
        assert (part[config.LABEL_COLUMNS].mean() - overall).abs().max() < 0.04


def test_assert_disjoint_detects_leakage(synthetic_df):
    with pytest.raises(AssertionError):
        assert_disjoint({"train": synthetic_df.head(10), "test": synthetic_df.head(5)})


def test_save_load_splits(synthetic_df, tmp_path):
    s = split_data(synthetic_df)
    save_splits(s, tmp_path)
    back = load_splits(tmp_path)
    assert back["val"][config.ID_COLUMN].tolist() == s["val"][config.ID_COLUMN].tolist()
    with pytest.raises(FileNotFoundError):
        load_splits(tmp_path / "nope")
