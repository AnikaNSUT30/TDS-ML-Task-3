"""ML Score Prediction Challenge - Round 3 | The Debugging Society."""

import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)
from sklearn.model_selection import train_test_split

# ============================================================================
# [0] PERSONAL DETAILS & CONSTANTS
# ============================================================================
STUDENT_NAME = "Anika Mittal"
ROUND_1 = 50.0
ROUND_2 = 100.0
MY_ROUND_3_PREDICTION = 79.49

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TARGETS = ["round_3", "round_4", "round_5", "final_average"]
TIERS = ["Low", "Average", "High"]
LR_NAME = "Linear / Logistic"
RF_NAME = "Random Forest"

BG_DARK, SURFACE, INK_LIGHT = "#070B12", "#0D1524", "#F1F6FC"
BLUE, SKY_LIGHT, SKY_ACTIVE, ORANGE = "#2B8CFF", "#93C5FD", "#60A5FA", "#F47230"
INK, MUTED, GRID = "#E6EFFA", "#94A8C4", "#1C2B45"
MODEL_COLORS = {LR_NAME: BLUE, RF_NAME: ORANGE}

# ============================================================================
# [1] PAGE CONFIG, STYLES & HELPERS
# ============================================================================
st.set_page_config(
    page_title="ML Score Prediction – Round 3 | The Debugging Society",
    layout="wide",
)

st.markdown(
    f"""
    <style>
        .stApp {{ background-color: {BG_DARK}; color: {INK_LIGHT}; }}
        .block-container {{ padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1140px; }}
        h1, h2, h3 {{ color: {INK_LIGHT} !important; font-weight: 600 !important; }}
        .tds-header {{
            padding: 16px 20px; border-radius: 12px;
            background: linear-gradient(135deg, {SURFACE} 0%, #101C32 100%);
            border: 1px solid rgba(147, 197, 253, 0.28);
        }}
        .tds-eyebrow {{
            font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em;
            text-transform: uppercase; color: {SKY_LIGHT}; margin-bottom: 4px;
        }}
        .tds-title {{ margin: 0; font-size: 1.5rem; color: {INK_LIGHT}; }}
        .tds-subtitle {{ margin: 5px 0 0 0; font-size: 0.88rem; color: {MUTED}; }}
        .tds-pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }}
        .tds-pill {{
            padding: 3px 10px; border-radius: 999px; font-size: 0.76rem; font-weight: 600;
            color: #DBEAFE; background: rgba(147, 197, 253, 0.14);
            border: 1px solid rgba(147, 197, 253, 0.30);
        }}
        .tds-card {{
            padding: 14px 18px; border-radius: 10px; background: {SURFACE};
            border-left: 4px solid {SKY_ACTIVE};
            border-top: 1px solid rgba(147, 197, 253, 0.16);
            border-right: 1px solid rgba(147, 197, 253, 0.16);
            border-bottom: 1px solid rgba(147, 197, 253, 0.16);
            margin-bottom: 14px;
        }}
        .gist-box {{
            padding: 10px 14px; border-radius: 0 10px 10px 0;
            background: rgba(147, 197, 253, 0.10);
            border-left: 3.5px solid {SKY_ACTIVE};
            border-top: 1px dashed rgba(147, 197, 253, 0.22);
            border-right: 1px dashed rgba(147, 197, 253, 0.22);
            border-bottom: 1px dashed rgba(147, 197, 253, 0.22);
            margin: 6px 0 16px 0; font-size: 0.9rem; line-height: 1.48; color: #E2EEFC;
        }}
        .gist-tag {{
            font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
            letter-spacing: 0.06em; color: {SKY_LIGHT};
            background: rgba(147, 197, 253, 0.16);
            padding: 1px 7px; border-radius: 999px; margin-right: 6px;
        }}
        .canva-divider {{
            height: 1px; border: none; margin: 1.3rem 0;
            background: linear-gradient(90deg, transparent, rgba(147, 197, 253, 0.35), transparent);
        }}
        div[data-testid="stMetric"] {{
            background-color: {SURFACE}; border: 1px solid rgba(147, 197, 253, 0.20);
            border-radius: 10px; padding: 10px 14px;
        }}
        div[data-testid="stMetric"] label {{ color: {MUTED} !important; font-size: 0.78rem !important; }}
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {{ color: {INK_LIGHT} !important; font-size: 1.3rem !important; }}
        div[data-baseweb="tab-list"] {{
            justify-content: center !important; flex-wrap: wrap !important;
            gap: 12px !important; margin: 8px 0 14px 0 !important; border-bottom: none !important;
        }}
        button[data-baseweb="tab"] {{
            font-size: 1.06rem !important; padding: 10px 20px !important; border-radius: 10px !important;
            background-color: rgba(147, 197, 253, 0.08) !important;
            border: 1px solid rgba(147, 197, 253, 0.22) !important;
            color: #C7DCFA !important; font-weight: 600 !important;
        }}
        button[data-baseweb="tab"]:hover {{
            background-color: rgba(147, 197, 253, 0.16) !important; color: #FFFFFF !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            background-color: rgba(147, 197, 253, 0.26) !important;
            border: 1px solid {SKY_ACTIVE} !important; color: #EFF6FF !important;
            box-shadow: 0 4px 14px rgba(96, 165, 250, 0.22) !important;
        }}
        div[data-baseweb="tab-highlight"] {{ display: none !important; }}
    </style>
    """,
    unsafe_allow_html=True,
)


def chart_gist(text: str):
  st.markdown(
      f'<div class="gist-box"><span class="gist-tag">Gist</span>{text}</div>',
      unsafe_allow_html=True,
  )


def find_logo():
  for name in ("logo.jpg", "logo.png", "banner.jpg", "banner.png"):
    p = os.path.join(BASE_DIR, name)
    if os.path.exists(p):
      return p
  return None


def tier_from_average(avg: float) -> str:
  return "High" if avg >= 80 else ("Average" if avg >= 60 else "Low")


def classify_anomaly(val: float) -> str:
  if val == -50:
    return "Unattempted (-50)"
  if val == 0:
    return "Zero / No Contribution (0)"
  if val < 0:
    return f"Negative Out-of-Range ({val:g})"
  if val > 100:
    return f"Above-100 Out-of-Range ({val:g})"
  return "Normal (1–100)"


def style_axes(ax, grid_axis="y"):
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)
  ax.spines["left"].set_color(GRID)
  ax.spines["bottom"].set_color(GRID)
  ax.tick_params(colors=MUTED, labelsize=9)
  ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
  ax.set_axisbelow(True)
  ax.xaxis.label.set_color(MUTED)
  ax.yaxis.label.set_color(MUTED)


def new_fig(w, h):
  fig, ax = plt.subplots(figsize=(w, h))
  fig.patch.set_facecolor(SURFACE)
  ax.set_facecolor(SURFACE)
  return fig, ax


def highlight(styler, best="min", subset=None):
  props = "background-color:#15345B;color:#F1F6FC;font-weight:600"
  return (styler.highlight_min if best == "min" else styler.highlight_max)(
      axis=0, subset=subset, props=props
  )


def pred_rows(r1, r2, models):
  X_in = pd.DataFrame({"round_1": [r1], "round_2": [r2]})
  out = []
  for name, rk, ck in [
      (LR_NAME, "lr_reg", "lr_clf"),
      (RF_NAME, "rf_reg", "rf_clf"),
  ]:
    p = models[rk].predict(X_in)[0]
    tier = models[ck].predict(X_in)[0]
    out.append({
        "Model": name,
        "Round 3": round(float(p[0]), 2),
        "Round 4": round(float(p[1]), 2),
        "Round 5": round(float(p[2]), 2),
        "Final average": round(float(p[3]), 2),
        "Tier (classifier)": tier,
        "Tier (from predicted avg)": tier_from_average(float(p[3])),
    })
  return pd.DataFrame(out)


# ============================================================================
# [2] DATA & MODEL LOADING + EVALUATION
# ============================================================================
@st.cache_resource
def load_models():
  return {
      k: joblib.load(os.path.join(BASE_DIR, fn))
      for k, fn in [
          ("lr_reg", "linear_regressor.joblib"),
          ("rf_reg", "rf_regressor.joblib"),
          ("lr_clf", "logistic_classifier.joblib"),
          ("rf_clf", "rf_classifier.joblib"),
      ]
  }


@st.cache_data
def load_data():
  return pd.read_csv(os.path.join(BASE_DIR, "synthetic_scores.csv"))


@st.cache_data
def evaluate():
  m, df = load_models(), load_data()
  X, y = df[["round_1", "round_2"]], df[TARGETS]
  _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

  reg_rows, per_target, preds = {}, {}, {}
  for name, model in [(LR_NAME, m["lr_reg"]), (RF_NAME, m["rf_reg"])]:
    p = model.predict(X_te)
    preds[name] = p
    mse = mean_squared_error(y_te, p)
    reg_rows[name] = {
        "MAE": mean_absolute_error(y_te, p),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R²": r2_score(y_te, p),
    }
    per_target[name] = pd.DataFrame(
        {
            "MAE": mean_absolute_error(y_te, p, multioutput="raw_values"),
            "R²": r2_score(y_te, p, multioutput="raw_values"),
        },
        index=["Round 3", "Round 4", "Round 5", "Final average"],
    )

  yc = df["performance_category"]
  _, Xc_te, _, yc_te = train_test_split(
      X, yc, test_size=0.2, random_state=42, stratify=yc
  )
  clf_rows, cms, reports = {}, {}, {}
  for name, model in [(LR_NAME, m["lr_clf"]), (RF_NAME, m["rf_clf"])]:
    p = model.predict(Xc_te)
    prec, rec, f1, _ = precision_recall_fscore_support(
        yc_te, p, average="weighted", zero_division=0
    )
    clf_rows[name] = {
        "Accuracy": accuracy_score(yc_te, p),
        "Precision": prec,
        "Recall": rec,
        "F1-score": f1,
    }
    cms[name] = confusion_matrix(yc_te, p, labels=TIERS)
    reports[name] = pd.DataFrame(
        classification_report(
            yc_te, p, labels=TIERS, output_dict=True, zero_division=0
        )
    ).T.loc[TIERS + ["macro avg", "weighted avg"]]

  return {
      "reg_table": pd.DataFrame(reg_rows).T,
      "per_target": per_target,
