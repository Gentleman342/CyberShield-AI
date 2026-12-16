"""CyberShield AI dashboard. Run: streamlit run app/streamlit_app.py

Loads the saved model once (st.cache_resource). Never trains. Works offline.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app import components as ui
from src import config
from src.predict import ArtifactsMissing, load_predictor
from src.utils import load_json

LABELS = config.LABEL_COLUMNS
PAGES = ["Dashboard", "Single Comment Analysis", "Batch Analysis", "Model Performance", "About Project"]

st.set_page_config(page_title="CyberShield AI", page_icon="🛡️", layout="wide")
ui.inject_css()


@st.cache_resource(show_spinner="Loading model...")
def get_predictor():
    return load_predictor()


@st.cache_data
def read_json(path: str, mtime: float):
    return load_json(path)


def report(name: str):
    p = config.REPORTS_DIR / name
    return read_json(str(p), p.stat().st_mtime) if p.exists() else None


def show_plot(name: str, caption: str = ""):
    p = config.PLOTS_DIR / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.info(f"`{name}` not found. Run `python -m src.evaluate` first.")


def load_or_stop():
    try:
        return get_predictor()
    except ArtifactsMissing as e:
        st.error(str(e))
        st.code("python -m src.train\npython -m src.baseline_model\npython -m src.evaluate", language="bash")
        st.stop()


# ------------------------------------------------------------------ pages
def page_dashboard():
    ui.hero("CyberShield AI", "Toxic comment detection with a Bidirectional LSTM - runs fully offline on CPU")
    st.write("Detects six categories of toxic language in text. A comment can belong to several at once "
             "(multi-label). Note: this flags **toxic language**, a proxy for cyberbullying, not bullying itself.")
    m = report("bilstm_metrics.json")
    mapping = config.MODELS_DIR / config.LABEL_MAPPING_FILENAME
    info = load_json(mapping) if mapping.exists() else {}
    o = m["overall"] if m else {}
    fmt = lambda k: f"{o[k]:.3f}" if o.get(k) is not None else "-"
    ui.metric_row([("Categories", str(len(LABELS)), "multi-label"),
                   ("Model", "BiLSTM", "Embedding -> BiLSTM -> Dense"),
                   ("Vocabulary", f"{info.get('vocab_size', '-'):,}" if info else "-", f"max length {info.get('max_sequence_length', '-')}"),
                   ("Macro F1 (test)", fmt("macro_f1"), "tuned thresholds"),
                   ("Macro PR-AUC (test)", fmt("macro_pr_auc"), "rare-label friendly")])
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Categories")
        st.write(" ".join(f"`{ui.LABEL_TITLES[l]}`" for l in LABELS))
        st.subheader("How to use")
        st.markdown("1. **Single Comment Analysis** - type a comment and analyze it.\n"
                    "2. **Batch Analysis** - upload a CSV, score every row, download results.\n"
                    "3. **Model Performance** - metrics, confusion matrices, training curves.")
    with c2:
        st.subheader("Performance summary")
        if m:
            df = pd.DataFrame(m["per_label"]).T[["precision", "recall", "f1", "support", "threshold"]]
            df.index = [ui.LABEL_TITLES[i] for i in df.index]
            st.dataframe(df.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}",
                                          "support": "{:.0f}", "threshold": "{:.2f}"}), width="stretch")
        else:
            st.info("No evaluation report yet. Run `python -m src.evaluate`.")


def page_single():
    ui.hero("Single Comment Analysis", "Paste a comment to score all six categories")
    pred = load_or_stop()
    examples = {"(choose an example)": "", "Friendly": "Thanks for fixing the article, great work!",
                "Insulting": "You are a complete idiot and nobody wants you here.",
                "Negation": "This is not good, but I never said you were stupid."}
    ex = st.selectbox("Examples", list(examples))
    text = st.text_area("Comment", value=examples[ex], height=140, max_chars=5000,
                        placeholder="Type or paste a comment...")
    if st.button("Analyze", type="primary"):
        if not text.strip():
            st.warning("Please enter some text.")
            return
        r = pred.predict(text)
        left, right = st.columns([1, 2])
        with left:
            st.markdown("#### Verdict")
            st.markdown(ui.status_badge(r["overall_status"]), unsafe_allow_html=True)
            st.write("")
            st.metric("Highest probability", f"{r['max_probability'] * 100:.1f}%")
            if r["flagged_labels"]:
                st.write("Flagged: " + ", ".join(f"**{ui.LABEL_TITLES[l]}**" for l in r["flagged_labels"]))
            else:
                st.write("No category exceeded its threshold.")
        with right:
            st.markdown("#### Category probabilities")
            ui.probability_bars(r["probabilities"], pred.thresholds, r["predictions"])
        with st.expander("Raw prediction (JSON)"):
            st.json(r)
        st.caption("Automated predictions can be wrong, especially for sarcasm, quoted speech and reclaimed language. "
                   "Use as decision support, not as the sole basis for action.")


def page_batch():
    ui.hero("Batch Analysis", "Upload a CSV, choose the text column, download predictions")
    pred = load_or_stop()
    up = st.file_uploader("CSV file", type=["csv"])
    if up is None:
        st.info("Upload a CSV containing a column of comments.")
        return
    try:
        df = pd.read_csv(up)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not read the CSV: {e}")
        return
    ok, msg, cands = ui.validate_upload(df)
    if not ok:
        st.error(msg)
        return
    st.success(msg)
    col = st.selectbox("Text column", cands)
    cap = config.CFG["app"]["max_batch_rows"]
    if len(df) > cap:
        st.warning(f"Only the first {cap:,} rows will be scored (limit in config.yaml).")
        df = df.head(cap)
    st.dataframe(df.head(5), width="stretch")
    if st.button("Run predictions", type="primary"):
        bar = st.progress(0.0)
        out = pred.predict_dataframe(df, col, progress=lambda f: bar.progress(min(f, 1.0)))
        bar.empty()
        st.session_state["batch_out"] = out
    out = st.session_state.get("batch_out")
    if out is not None:
        flagged = int((out["overall_status"] == "Potentially toxic").sum())
        ui.metric_row([("Rows scored", f"{len(out):,}", ""), ("Potentially toxic", f"{flagged:,}", f"{flagged / len(out):.1%}"),
                       ("Non-toxic", f"{int((out['overall_status'] == 'Non-toxic').sum()):,}", "")])
        st.write("")
        only = st.checkbox("Show only potentially toxic rows")
        view = out[out["overall_status"] == "Potentially toxic"] if only else out
        st.dataframe(view, width="stretch", height=380)
        st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode("utf-8"),
                           "cybershield_predictions.csv", "text/csv")


def page_performance():
    ui.hero("Model Performance", "Held-out test set; thresholds tuned on the validation set only")
    m, b = report("bilstm_metrics.json"), report("baseline_metrics.json")
    if not m:
        st.info("No evaluation results yet. Run `python -m src.evaluate`.")
        return
    t1, t2, t3, t4 = st.tabs(["Model comparison", "Label-wise metrics", "Confusion matrices", "Training history"])
    with t1:
        p = config.REPORTS_DIR / "model_comparison.csv"
        if p.exists():
            st.dataframe(pd.read_csv(p, index_col=0).style.format("{:.4f}"), width="stretch")
        cmp = config.REPORTS_DIR / "comparison.md"
        if cmp.exists():
            paras = [x for x in cmp.read_text(encoding="utf-8").split("\n\n") if not x.startswith(("#", "|", "```"))]
            st.markdown("\n\n".join(paras))
        show_plot("precision_recall_f1.png"); show_plot("pr_curves.png")
        st.caption("Accuracy is shown for completeness only: most comments are clean, so it is inflated. Prefer F1 and PR-AUC.")
    with t2:
        for name, mm in (("Bidirectional LSTM", m), ("TF-IDF + Logistic Regression", b)):
            if mm:
                st.markdown(f"**{name}**")
                d = pd.DataFrame(mm["per_label"]).T[["precision", "recall", "f1", "pr_auc", "roc_auc", "accuracy", "support", "threshold"]]
                d = d.apply(pd.to_numeric, errors="coerce")
                st.dataframe(d.style.format("{:.3f}", na_rep="n/a"), width="stretch")
    with t3:
        show_plot("confusion_matrices_bilstm.png")
    with t4:
        show_plot("training_history.png")


def page_about():
    ui.hero("About the Project", "Problem, architecture, data, stack and limitations")
    st.markdown("""
### Problem statement
Online platforms need to find abusive language at scale. Given a text comment, estimate the probability of six
categories: toxic, severe toxic, obscene, threat, insult and identity hate. A comment can have several labels.

### Toxicity is not the same as cyberbullying
The Jigsaw dataset labels *toxic comments* (Wikipedia talk pages). Cyberbullying is a repeated, targeted behaviour
that depends on context and relationships. A single-comment classifier detects harmful *language*, a useful signal, not bullying itself.

### Architecture
`Input tokens -> Embedding (masked) -> Bidirectional LSTM -> Dropout -> Dense (ReLU) -> Dropout -> Dense (6, sigmoid)`
Trained with a class-weighted binary cross-entropy, Adam, early stopping, LR reduction and checkpointing.
Per-label decision thresholds are tuned on validation data.

### Dataset
Jigsaw Toxic Comment Classification Challenge (Kaggle), ~159k labelled comments, used under the competition's terms.
The data is not bundled with this project.

### Technology stack
Python 3.11, TensorFlow/Keras (CPU), scikit-learn (TF-IDF + Logistic Regression baseline), pandas, matplotlib/seaborn, Streamlit.

### Limitations
- English only; Wikipedia-style text, so other domains (chat, gaming, slang, code-mixed text) may degrade.
- Annotator bias: identity terms can be over-associated with toxicity and cause false positives.
- No conversational context; sarcasm, quotes and reclaimed words are hard.
- Rare labels (threat, identity hate, severe toxic) have few examples, so their metrics are less stable.
- Vocabulary is fixed at training time; misspellings and new slang become out-of-vocabulary.
- Not a moderation decision-maker: keep a human in the loop.
""")


st.sidebar.markdown("## 🛡️ CyberShield AI")
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
st.sidebar.caption("Offline • CPU • BiLSTM")
{"Dashboard": page_dashboard, "Single Comment Analysis": page_single, "Batch Analysis": page_batch,
 "Model Performance": page_performance, "About Project": page_about}[page]()
