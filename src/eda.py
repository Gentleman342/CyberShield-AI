"""Exploratory data analysis: summary tables and saved plots (outputs/plots/)."""
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # file output only; notebooks still display via plt.show()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config
from src.utils import ensure_dirs, get_logger, save_json

log = get_logger(__name__)
LABELS = config.LABEL_COLUMNS
TEXT = config.TEXT_COLUMN

# Small display-only list so frequency charts are readable. It is NOT used for modelling
# (negations like "not"/"no"/"never" are deliberately absent from it).
DISPLAY_STOPWORDS = frozenset(
    "the a an and or of to in on at for with is are was were be been it its this that these those "
    "i you he she we they me my your his her our their as by from but if so do does did have has had "
    "will would can could there what which who just than then them also about up out all one".split()
)
_WORD_RE = re.compile(r"[a-z']+")


def _save(fig, name: str) -> Path:
    ensure_dirs()
    path = config.PLOTS_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    return path


# ---------- A. overview ----------
def dataset_overview(df: pd.DataFrame) -> dict:
    """Rows, columns, dtypes, missing values, duplicates, unique comments."""
    return {
        "n_records": int(len(df)),
        "n_columns": int(df.shape[1]),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(v) for c, v in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": int(df[config.ID_COLUMN].duplicated().sum()),
        "unique_comments": int(df[TEXT].nunique()),
    }


# ---------- B. labels ----------
def label_distribution(df: pd.DataFrame) -> pd.DataFrame:
    counts = df[LABELS].sum()
    return pd.DataFrame({"count": counts.astype(int), "percent": (counts / len(df) * 100).round(3)})


def toxic_vs_clean(df: pd.DataFrame) -> pd.Series:
    """'Any toxic' = at least one of the six labels is 1."""
    any_toxic = df[LABELS].any(axis=1)
    return pd.Series({"non_toxic": int((~any_toxic).sum()), "any_toxic": int(any_toxic.sum())})


def label_combinations(df: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    """Most common label sets (e.g. 'toxic + insult'); 'none' = clean comments."""
    names = df[LABELS].apply(lambda r: " + ".join(l for l in LABELS if r[l]) or "none", axis=1)
    out = names.value_counts().head(top).rename_axis("combination").reset_index(name="count")
    out["percent"] = (out["count"] / len(df) * 100).round(3)
    return out


def labels_per_comment(df: pd.DataFrame) -> pd.Series:
    return df[LABELS].sum(axis=1).value_counts().sort_index().rename_axis("n_labels")


def cooccurrence_matrix(df: pd.DataFrame) -> pd.DataFrame:
    x = df[LABELS].values.astype(int)
    return pd.DataFrame(x.T @ x, index=LABELS, columns=LABELS)


def imbalance_table(df: pd.DataFrame) -> pd.DataFrame:
    """Positive rate, negative:positive ratio and the pos_weight a weighted loss could use."""
    pos = df[LABELS].sum()
    neg = len(df) - pos
    return pd.DataFrame({
        "positives": pos.astype(int),
        "positive_rate_%": (pos / len(df) * 100).round(3),
        "neg_to_pos_ratio": (neg / pos.replace(0, np.nan)).round(1),
    })


# ---------- C. text ----------
def text_length_stats(df: pd.DataFrame) -> pd.DataFrame:
    s = df[TEXT].fillna("").astype(str)
    return pd.DataFrame({
        "char_count": s.str.len(),
        "word_count": s.str.split().str.len(),
    })


def tokenize_for_eda(text: str) -> list:
    return _WORD_RE.findall(str(text).lower())


def top_words(texts, n: int = 20, remove_stopwords: bool = True) -> pd.DataFrame:
    counter = Counter()
    for t in texts:
        toks = tokenize_for_eda(t)
        counter.update(w for w in toks if len(w) > 1 and not (remove_stopwords and w in DISPLAY_STOPWORDS))
    return pd.DataFrame(counter.most_common(n), columns=["word", "count"])


# ---------- D. plots ----------
def plot_label_distribution(df):
    d = label_distribution(df)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(x=d.index, y=d["count"], ax=ax, color="#4C78A8")
    for i, (c, p) in enumerate(zip(d["count"], d["percent"])):
        ax.text(i, c, f"{c:,}\n({p:.1f}%)", ha="center", va="bottom", fontsize=8)
    ax.set_title("Label distribution"); ax.set_xlabel(""); ax.set_ylabel("Comments")
    plt.xticks(rotation=25)
    return _save(fig, "label_distribution.png")


def plot_toxic_vs_clean(df):
    s = toxic_vs_clean(df)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.barplot(x=s.index, y=s.values, ax=ax, hue=s.index, palette=["#59A14F", "#E15759"], legend=False)
    for i, v in enumerate(s.values):
        ax.text(i, v, f"{v:,}\n({v / s.sum() * 100:.1f}%)", ha="center", va="bottom")
    ax.set_title("Non-toxic vs any-toxic"); ax.set_xlabel(""); ax.set_ylabel("Comments")
    return _save(fig, "toxic_vs_nontoxic.png")


def plot_label_combinations(df):
    d = label_combinations(df, 10)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(y=d["combination"], x=d["count"], ax=ax, color="#F28E2B")
    ax.set_xscale("log"); ax.set_title("Top label combinations (log scale)")
    ax.set_xlabel("Comments"); ax.set_ylabel("")
    return _save(fig, "label_combinations.png")


def plot_correlation_heatmap(df):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(df[LABELS].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-0.2, vmax=1, ax=ax)
    ax.set_title("Label correlation (Pearson / phi)")
    return _save(fig, "label_correlation_heatmap.png")


def plot_cooccurrence(df):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(cooccurrence_matrix(df), annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("Label co-occurrence counts (diagonal = label totals)")
    return _save(fig, "label_cooccurrence.png")


def plot_length_histograms(df):
    ls = text_length_stats(df)
    paths = []
    for col, name, clip in (("char_count", "char_count_hist.png", 0.99), ("word_count", "word_count_hist.png", 0.99)):
        fig, ax = plt.subplots(figsize=(7, 4))
        data = ls[col]
        cap = data.quantile(clip)
        ax.hist(data[data <= cap], bins=50, color="#76B7B2")
        ax.axvline(data.median(), color="k", ls="--", label=f"median={data.median():.0f}")
        ax.axvline(data.quantile(0.95), color="r", ls=":", label=f"95th pct={data.quantile(0.95):.0f}")
        ax.set_title(f"{col.replace('_', ' ').title()} distribution (clipped at 99th pct)")
        ax.set_xlabel(col); ax.set_ylabel("Comments"); ax.legend()
        paths.append(_save(fig, name))
    return paths


def plot_length_by_class(df):
    ls = text_length_stats(df)
    tox = df[LABELS].any(axis=1).map({True: "any_toxic", False: "non_toxic"})
    fig, ax = plt.subplots(figsize=(6, 4))
    cap = ls["word_count"].quantile(0.99)
    sns.boxplot(x=tox, y=ls["word_count"].clip(upper=cap), ax=ax, hue=tox, palette=["#59A14F", "#E15759"], legend=False)
    ax.set_title("Word count by class (clipped at 99th pct)"); ax.set_xlabel("")
    return _save(fig, "word_count_by_class.png")


def plot_top_words(df):
    any_toxic = df[LABELS].any(axis=1)
    groups = {"all": df[TEXT], "toxic": df.loc[any_toxic, TEXT], "non_toxic": df.loc[~any_toxic, TEXT]}
    paths = []
    for name, texts in groups.items():
        if len(texts) == 0:
            continue
        d = top_words(texts, 20)
        fig, ax = plt.subplots(figsize=(7, 5.5))
        sns.barplot(y=d["word"], x=d["count"], ax=ax, color="#B07AA1")
        ax.set_title(f"Top 20 words - {name} comments (display stop words removed)")
        ax.set_xlabel("Frequency"); ax.set_ylabel("")
        paths.append(_save(fig, f"top_words_{name}.png"))
    return paths


# ---------- orchestration ----------
def run_eda(df: pd.DataFrame) -> dict:
    """Generate every plot and save a JSON summary. Returns the summary dict."""
    ensure_dirs()
    summary = {
        "overview": dataset_overview(df),
        "label_distribution": label_distribution(df).to_dict(),
        "toxic_vs_clean": toxic_vs_clean(df).to_dict(),
        "imbalance": imbalance_table(df).fillna(-1).to_dict(),
        "length_summary": text_length_stats(df).describe().round(2).to_dict(),
    }
    for fn in (plot_label_distribution, plot_toxic_vs_clean, plot_label_combinations,
               plot_correlation_heatmap, plot_cooccurrence, plot_length_histograms,
               plot_length_by_class, plot_top_words):
        fn(df)
        plt.close("all")
    save_json(summary, config.REPORTS_DIR / "eda_summary.json")
    log.info("EDA complete: plots in %s, summary in eda_summary.json", config.PLOTS_DIR)
    return summary


if __name__ == "__main__":
    from src.data_loader import load_raw
    run_eda(load_raw())
