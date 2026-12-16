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
        .block-container {{ padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1140px; }}
        h1, h2, h3 {{ color: {INK_LIGHT} !important; font-weight: 600 !important; }}
        .tds-header {{
            padding: 16px 20px; border-radius: 14px;
            background: linear-gradient(125deg, {SURFACE} 0%, #111F38 100%);
            border: 1px solid rgba(147, 197, 253, 0.30);
        }}
        .tds-eyebrow {{
            font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em;
            text-transform: uppercase; color: {SKY_LIGHT}; margin-bottom: 4px;
        }}
        .tds-title {{ margin: 0; font-size: 1.5rem; color: {INK_LIGHT}; }}
        .tds-subtitle {{ margin: 5px 0 0 0; font-size: 0.88rem; color: {MUTED}; }}
        .tds-pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }}
        .tds-pill {{
            padding: 3px 11px; border-radius: 999px; font-size: 0.76rem; font-weight: 600;
            color: #DBEAFE; background: rgba(147, 197, 253, 0.14);
            border: 1px solid rgba(147, 197, 253, 0.32);
        }}
        .tds-card {{
            padding: 14px 18px; border-radius: 12px; background: {SURFACE};
            border-left: 4px solid {SKY_ACTIVE};
            border-top: 1px solid rgba(147, 197, 253, 0.18);
            border-right: 1px solid rgba(147, 197, 253, 0.18);
            border-bottom: 1px solid rgba(147, 197, 253, 0.18);
            margin-bottom: 14px;
        }}
        .summary-box {{
            padding: 12px 15px; border-radius: 12px;
            background: rgba(147, 197, 253, 0.10);
            border: 1px solid rgba(147, 197, 253, 0.28);
            border-left: 4px solid {SKY_ACTIVE};
            margin: 6px 0 14px 0; font-size: 0.9rem; line-height: 1.5; color: #E2EEFC;
        }}
        .summary-tag {{
            display: inline-block; font-size: 0.7rem; font-weight: 700;
            text-transform: uppercase; letter-spacing: 0.06em; color: #EFF6FF;
            background: rgba(96, 165, 250, 0.28); border: 1px solid rgba(147, 197, 253, 0.45);
            padding: 1px 8px; border-radius: 999px; margin-right: 7px;
        }}
        .soft-divider {{
            height: 1px; border: none; margin: 1.25rem 0;
            background: linear-gradient(90deg, transparent, rgba(147, 197, 253, 0.35), transparent);
        }}
        div[data-testid="stMetric"] {{
            background-color: {SURFACE}; border: 1px solid rgba(147, 197, 253, 0.22);
            border-radius: 12px; padding: 10px 14px;
        }}
        div[data-testid="stMetric"] label {{ color: {MUTED} !important; font-size: 0.78rem !important; }}
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {{ color: {INK_LIGHT} !important; font-size: 1.3rem !important; }}
        div[data-baseweb="tab-list"] {{
            justify-content: center !important; flex-wrap: wrap !important;
            gap: 12px !important; margin: 8px 0 16px 0 !important; border-bottom: none !important;
        }}
        button[data-baseweb="tab"] {{
            font-size: 1.08rem !important; padding: 10px 22px !important; border-radius: 999px !important;
            background-color: rgba(147, 197, 253, 0.09) !important;
            border: 1px solid rgba(147, 197, 253, 0.25) !important;
            color: #C7DCFA !important; font-weight: 600 !important;
            transition: all 0.16s ease !important;
        }}
        button[data-baseweb="tab"]:hover {{
            background-color: rgba(147, 197, 253, 0.18) !important; color: #FFFFFF !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            background-color: rgba(147, 197, 253, 0.28) !important;
            border: 1px solid {SKY_ACTIVE} !important; color: #EFF6FF !important;
            box-shadow: 0 4px 16px rgba(96, 165, 250, 0.24) !important;
        }}
        div[data-baseweb="tab-highlight"] {{ display: none !important; }}
    </style>
    """,
    unsafe_allow_html=True,
)


def chart_summary(text: str):
  st.markdown(
      f'<div class="summary-box"><span class="summary-tag">Summary</span>{text}</div>',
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


def classify_value(val: float) -> str:
  if val == -50:
    return "Unattempted (-50)"
  if val == 0:
    return "Zero / No Contribution (
