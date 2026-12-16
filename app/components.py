"""Reusable UI pieces for the CyberShield AI dashboard (no model code here)."""
import html

import pandas as pd
import streamlit as st

PREFERRED_TEXT_COLUMNS = ("comment_text", "comment", "text", "content", "message", "body")

LABEL_TITLES = {"toxic": "Toxic", "severe_toxic": "Severe Toxic", "obscene": "Obscene",
                "threat": "Threat", "insult": "Insult", "identity_hate": "Identity Hate"}

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
.cs-hero {padding: 1.4rem 1.6rem; border-radius: 16px; color: #fff;
          background: linear-gradient(135deg, #0f2a4a 0%, #1f6feb 100%); margin-bottom: 1.2rem;}
.cs-hero h1 {margin: 0; font-size: 2rem; letter-spacing: -0.5px; color: #fff;}
.cs-hero p {margin: .3rem 0 0 0; opacity: .9;}
.cs-card {border: 1px solid rgba(128,128,128,.28); border-radius: 14px; padding: .9rem 1rem;
          background: rgba(128,128,128,.07); height: 100%;}
.cs-card .v {font-size: 1.35rem; font-weight: 700; line-height: 1.25; word-break: keep-all;}
.cs-card .l {font-size: .7rem; text-transform: uppercase; letter-spacing: .03em; opacity: .7;}
.cs-card .s {font-size: .8rem; opacity: .65; margin-top: .2rem;}
.cs-badge {display: inline-block; padding: .35rem .9rem; border-radius: 999px; font-weight: 700; color: #fff;}
.cs-bad {background: #d1344a;} .cs-good {background: #1f9d55;} .cs-neutral {background: #6b7280;}
.cs-bar-row {display: flex; align-items: center; gap: .8rem; margin: .45rem 0;}
.cs-bar-label {width: 9.5rem; font-weight: 600;}
.cs-bar-track {position: relative; flex: 1; height: 16px; border-radius: 8px; background: rgba(128,128,128,.22);}
.cs-bar-fill {height: 100%; border-radius: 8px;}
.cs-bar-thr {position: absolute; top: -3px; width: 2px; height: 22px; background: currentColor; opacity: .55;}
.cs-bar-val {width: 4.5rem; text-align: right; font-variant-numeric: tabular-nums;}
.cs-flag {font-size: .75rem; padding: .1rem .5rem; border-radius: 6px; background: #d1344a; color: #fff;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="cs-hero"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
                unsafe_allow_html=True)


def metric_card(label: str, value: str, sub: str = "") -> str:
    return (f'<div class="cs-card"><div class="l">{html.escape(label)}</div>'
            f'<div class="v">{html.escape(str(value))}</div><div class="s">{html.escape(sub)}</div></div>')


def metric_row(items) -> None:
    cols = st.columns(len(items))
    for c, (l, v, s) in zip(cols, items):
        c.markdown(metric_card(l, v, s), unsafe_allow_html=True)


def status_badge(status: str) -> str:
    cls = {"Potentially toxic": "cs-bad", "Non-toxic": "cs-good"}.get(status, "cs-neutral")
    return f'<span class="cs-badge {cls}">{html.escape(status)}</span>'


def probability_bars(probs: dict, thresholds: dict, predictions: dict) -> None:
    """HTML bars: fill = probability, vertical tick = decision threshold, red when flagged."""
    rows = []
    for label, p in probs.items():
        flagged = predictions.get(label, 0)
        color = "#d1344a" if flagged else "#4c8bf5"
        thr = thresholds.get(label, 0.5)
        rows.append(
            f'<div class="cs-bar-row"><div class="cs-bar-label">{LABEL_TITLES.get(label, label)}</div>'
            f'<div class="cs-bar-track"><div class="cs-bar-fill" style="width:{p * 100:.1f}%;background:{color}"></div>'
            f'<div class="cs-bar-thr" style="left:{thr * 100:.1f}%" title="threshold {thr:.2f}"></div></div>'
            f'<div class="cs-bar-val">{p * 100:.1f}%</div>'
            f'<div style="width:3.2rem">{"<span class=cs-flag>flag</span>" if flagged else ""}</div></div>')
    st.markdown("".join(rows), unsafe_allow_html=True)
    st.caption("Vertical tick = tuned decision threshold for that category. Bars are independent probabilities (they do not sum to 100%).")


def validate_upload(df: pd.DataFrame):
    """Returns (ok, message, candidate_text_columns)."""
    if df is None or df.shape[1] == 0:
        return False, "The file has no columns.", []
    if len(df) == 0:
        return False, "The file has no rows.", []
    cands = [c for c in df.columns if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])]
    if not cands:
        return False, "No text columns found. Provide a CSV with a column of comments.", []
    cands.sort(key=lambda c: (str(c).lower() not in PREFERRED_TEXT_COLUMNS,
                              PREFERRED_TEXT_COLUMNS.index(str(c).lower()) if str(c).lower() in PREFERRED_TEXT_COLUMNS else 99))
    return True, f"{len(df):,} rows, {df.shape[1]} columns.", cands
