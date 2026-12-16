# CyberShield AI – Toxic Comment Detection with a Bidirectional LSTM

A complete, offline, CPU-only deep-learning project: a **multi-label NLP classifier** (TensorFlow/Keras) that
scores a comment for six categories — *toxic, severe toxic, obscene, threat, insult, identity hate* — plus a
Streamlit dashboard, a TF-IDF + Logistic Regression baseline, threshold tuning, and tests.

> **Toxicity ≠ cyberbullying.** The Jigsaw dataset labels *toxic comments* from Wikipedia talk pages. Cyberbullying is a
> *pattern of behaviour* (repeated, targeted, power-imbalanced) that depends on context, relationships and repetition,
> none of which one comment contains. This model detects potentially **harmful language**, a useful proxy signal,
> not bullying itself. Say this explicitly in interviews.

---
## 1. Business problem
Platforms receive far more user comments than moderators can read. Automatically ranking/flagging likely-abusive
comments lets humans review the riskiest content first.

## 2. Problem statement
Given a text comment, predict the probability of each of six toxicity categories. A comment can carry several labels
at once → **multi-label classification** (6 independent sigmoid outputs + binary cross-entropy), *not* multi-class (softmax).

## 3. Dataset
- **Source:** Jigsaw Toxic Comment Classification Challenge (Kaggle) — `train.csv`, ~159,571 rows.
- **Not bundled.** Download it yourself (you must accept the competition rules; do not redistribute; comments contain offensive language).
- **Schema:** `id, comment_text, toxic, severe_toxic, obscene, threat, insult, identity_hate` (labels are 0/1).

### Manual download (no Kaggle API needed)
1. Log in at kaggle.com and open https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data
2. Click **Join Competition / I Understand and Accept**, then download `train.csv` (or `train.csv.zip` and extract it).
3. Place it at `data/raw/train.csv`. Verify: `python -m src.data_loader`

The raw file is **never modified**; cleaning works on copies.

## 4. Architecture
```
data/raw/train.csv ─► data_loader (validate, clean) ─► preprocessing (clean_text, tokenizer, pad, split)
        │                                                   │
        ├─► eda ─► outputs/plots                            ├─► baseline_model (TF-IDF + LogReg)
        │                                                   └─► train (BiLSTM) ─► models/*
        └─────────────────► evaluate (tune thresholds on VAL, report on TEST) ─► outputs/reports, plots
                                              predict.py ◄── models/*  ◄── app/streamlit_app.py
```

### Model (Bidirectional LSTM)
`Input(200) → Embedding(30000×100, mask) → BiLSTM(64) → Dropout(0.3) → Dense(64, ReLU) → Dropout(0.3) → Dense(6, sigmoid)`

| Choice | Reason |
|---|---|
| Embedding 100-d, trained from scratch | Works offline; small enough for CPU/RAM. |
| Bidirectional LSTM | Each position sees left *and* right context (e.g. "not" before an insult). LSTM gates ease vanishing gradients. |
| 64 units/direction | Enough capacity, light on CPU. Avoids needless complexity. |
| Max length 200 | Covers most comments; cost scales with length. Check coverage in notebook 02 and adjust in `config.yaml`. |
| Post-padding + `mask_zero` | The LSTM skips padding, so padding doesn't dilute the signal. |
| Dropout ×2 | Regularisation. |
| Weighted BCE | Keras `class_weight` doesn't support multi-label; a per-label positive weight `sqrt(neg/pos)` (clipped) up-weights rare labels. |
| Adam 1e-3, batch 128 | Standard stable defaults. |
| EarlyStopping + Checkpoint on **val PR-AUC**, ReduceLROnPlateau | PR-AUC is meaningful under heavy imbalance (accuracy is not). |

## 5. Preprocessing (`src/preprocessing.py`)
Lowercase, HTML tags stripped, URLs → `url`, curly quotes normalised, runs of 4+ repeated characters collapsed,
whitespace normalised. **Stop words and negations are kept** (`not`, `never`, `no`, `don't`), no stemming/lemmatisation
(style like `!!!` and `f***` carries signal). The tokenizer (own JSON-serialisable `SimpleTokenizer`, 0=pad, 1=OOV) is fitted on the
**train split only → no leakage**, and the same code runs at inference.

## 6. Splitting
Fixed seed (42), 70/15/15. Each comment gets a stratification key = its **rarest positive label** (or `none`);
`train_test_split(stratify=key)` is applied to carve off **test first**, then validation. Splits are checked to be mutually
exclusive (`assert_disjoint`). Test is never used for tuning.

## 7. Evaluation (`python -m src.evaluate`)
Per-label precision/recall/F1/support, PR-AUC, ROC-AUC, per-label accuracy, micro/macro/weighted F1, exact-match accuracy,
per-label confusion matrices, PR curves, training curves. **Accuracy is reported but misleading** here (most comments are clean).
**Thresholds** are tuned per label on the validation set (max F1) and saved to `models/thresholds.json`; the test set is then
scored once. `outputs/reports/bilstm_threshold_effect.json` compares tuned vs fixed-0.5 thresholds.

**Baseline comparison:** `outputs/reports/model_comparison.csv` and `comparison.md` are generated by `python -m src.evaluate`
from the actual run (nothing is hard-coded). Results below are from one full run on the Jigsaw `train.csv` (seed 42);
yours may differ slightly.

| Metric (test set, 23,936 comments) | TF-IDF + LogReg | BiLSTM |
|---|---|---|
| Micro F1 | 0.7249 | 0.7256 |
| Macro F1 | **0.6147** | 0.5846 |
| Weighted F1 | 0.7331 | 0.7349 |
| Macro PR-AUC | **0.6362** | 0.5728 |
| Macro ROC-AUC | 0.9787 | 0.9746 |
| Exact-match accuracy | 0.9117 | 0.9123 |

**Reading the results (single run, seed 42):** the two models tie on micro and weighted F1. TF-IDF + Logistic Regression is
better on macro F1 and PR-AUC, driven by the rare labels (`threat`: 0.497 vs 0.325 F1, `identity_hate`: 0.488 vs 0.446). The BiLSTM is
slightly better on `toxic`, `severe_toxic` and `obscene`. The BiLSTM also overfits after about 2 epochs (validation loss rises while training loss keeps falling;
see the training-history plot). With only 72 `threat` test examples, rare-label scores are noisy. TF-IDF + LogReg is a very strong baseline for
keyword-driven toxicity, and the deep model did not beat it here.

## 8. Folder structure
```
CyberShield-AI/
├── data/{raw,processed}/      raw Kaggle file (git-ignored) + generated splits
├── notebooks/                 01 EDA · 02 preprocessing · 03 baseline · 04 BiLSTM
├── src/                       config, data_loader, eda, preprocessing, baseline_model, lstm_model, train, evaluate, predict, utils
├── models/                    cyber_shield_bilstm.keras, tokenizer.json, thresholds.json, label_mapping.json (+ baseline .joblib)
├── outputs/{plots,reports,predictions}/
├── app/                       streamlit_app.py, components.py
├── tests/                     pytest suite (synthetic data, no download needed)
├── config.yaml  requirements.txt  run_project.bat  .gitignore
```

## 9. Technology stack
Python 3.11 · TensorFlow/Keras 3 (CPU) · scikit-learn · pandas/NumPy · matplotlib/seaborn · Streamlit · pytest. No cloud, no paid APIs, no GPU; offline after install.

## 10. Windows setup & execution
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m src.data_loader        :: validate data/raw/train.csv
python -m src.eda                :: EDA plots -> outputs/plots
python -m src.train              :: train BiLSTM, save models/ (add --sample 20000 --epochs 3 for a quick trial)
python -m src.baseline_model     :: TF-IDF + LogReg baseline
python -m src.evaluate           :: tune thresholds, metrics, plots, comparison
streamlit run app/streamlit_app.py
python -m pytest -q
```
Or with the helper: `run_project.bat setup`, then `check`, `eda`, `train`, `baseline`, `evaluate`, `app`, `test` (or `all` for the whole pipeline).
**Tip:** first try `run_project.bat train --sample 20000 --epochs 3` to confirm everything works before the full run
(the full dataset on CPU takes a while per epoch). Typical on a laptop: tens of minutes in total; it depends on your CPU.

## 11. Streamlit dashboard
Pages: **Dashboard**, **Single Comment Analysis** (probability bars with threshold ticks, verdict), **Batch Analysis**
(CSV upload → validate → choose text column → predict → table → download), **Model Performance**, **About Project**.
The model is loaded once with `st.cache_resource` and never retrained at start-up.
### Screenshots
**Dashboard**

![Dashboard](docs/screenshots/dashboard.png)

**Single comment analysis** and **batch analysis**

![Single comment analysis](docs/screenshots/single_comment.png)
![Batch analysis: upload and choose column](docs/screenshots/batch_upload.png)
![Batch analysis: results and download](docs/screenshots/batch_analysis.png)

**Model performance**

![Model comparison](docs/screenshots/performance_comparison.png)
![Per-label F1 and precision/recall](docs/screenshots/performance_f1_charts.png)
![Precision-Recall curves](docs/screenshots/performance_pr_curves.png)
![Label-wise metrics](docs/screenshots/performance_label_metrics.png)
![Confusion matrices](docs/screenshots/performance_confusion_matrices.png)
![Training history](docs/screenshots/performance_training_history.png)

## 12. Tests
`python -m pytest -q` — data validation, missing-value handling, cleaning, tokenization, padding, splitting/leakage, model build,
loss, threshold tuning, metrics, model loading, prediction output structure, multi-label behaviour, empty/short/long/odd text,
batch prediction, and CSV upload validation. Pipeline tests train a tiny model on synthetic data, so they need no dataset.

## 13. Limitations
English only; Wikipedia-style text; annotator bias (identity terms may cause false positives); no conversational context;
sarcasm/quotes/reclaimed words are hard; rare labels have few examples and unstable metrics; fixed vocabulary (misspellings/slang → OOV);
single-seed results; not a substitute for human moderation.

## 14. Future enhancements
Pretrained embeddings (GloVe/fastText) or a small Transformer; character-level/sub-word features for misspellings; probability calibration;
multi-seed runs with confidence intervals; fairness/bias audit on identity terms; conversation-level context for real cyberbullying;
explainability (word-level attributions); model quantisation for faster CPU inference.

## 15. Interview talking points
- **Why multi-label?** Labels co-occur; 6 sigmoids + BCE model each independently, unlike softmax.
- **Why not accuracy?** Heavy imbalance; "always clean" scores high. Use per-label F1/PR-AUC.
- **Why per-label thresholds?** Calibration differs by label; tuned on validation, evaluated once on test (no leakage).
- **Why BiLSTM?** Order and two-sided context; LSTM gates help long-range dependencies.
- **Imbalance handling?** Softened positive-class weights in the loss + threshold tuning.
- **Leakage controls?** Tokenizer fit on train only, disjoint splits, test untouched until final report.
- **Why a baseline?** TF-IDF + LogReg is strong for keyword-driven toxicity; the BiLSTM must justify its cost.
- **Toxicity vs cyberbullying?** See the note at the top.
