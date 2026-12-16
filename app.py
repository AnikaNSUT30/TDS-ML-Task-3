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
    return "Zero / No Contribution (0)"
  if val < 0:
    return f"Negative / Below 0 ({val:g})"
  if val > 100:
    return f"Above 100 ({val:g})"
  return "Standard 1–100"


def style_axes(ax, grid_axis="y"):
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)
  ax.spines["left"].set_color(GRID)
  ax.spines["bottom"].set_color(GRID)
  ax.tick_params(colors=MUTED, labelsize=9)
  ax.grid(axis=grid_axis, color=GRID, linestyle=":", linewidth=0.85)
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
      "actual_final": y_te["final_average"].to_numpy(),
      "pred_final": {k: v[:, 3] for k, v in preds.items()},
      "clf_table": pd.DataFrame(clf_rows).T,
      "cms": cms,
      "reports": reports,
      "n_train": len(df) - len(X_te),
      "n_test": len(X_te),
  }


try:
  models, data, ev = load_models(), load_data(), evaluate()
except FileNotFoundError as exc:
  st.error(
      f"Missing file: {exc}. Keep app.py, the four .joblib files and"
      " synthetic_scores.csv in the same folder."
  )
  st.stop()

my_df = pred_rows(ROUND_1, ROUND_2, models)
lr_vals = my_df.loc[my_df["Model"] == LR_NAME].iloc[0]
rf_vals = my_df.loc[my_df["Model"] == RF_NAME].iloc[0]

# ============================================================================
# [3] HEADER, TOP METRICS & TABS
# ============================================================================
logo_path = find_logo()
h_logo, h_main = st.columns([0.1, 0.9], vertical_alignment="center")
if logo_path:
  h_logo.image(logo_path, width=72)
h_main.markdown(
    """
    <div class="tds-header">
        <div class="tds-eyebrow">The Debugging Society • ML-Task-3</div>
        <h1 class="tds-title">ML Score Prediction – Round 3</h1>
        <p class="tds-subtitle">Predicts Rounds 3–5, final five-round average and performance tier from Round 1 and Round 2 scores.</p>
        <div class="tds-pill-row">
            <span class="tds-pill">2 Known Rounds</span>
            <span class="tds-pill">4 Pre-Trained Models</span>
            <span class="tds-pill">Arbitrary Input Checks</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Name", STUDENT_NAME)
c2.metric("Round 1", f"{ROUND_1:.0f}")
c3.metric("Round 2", f"{ROUND_2:.0f}")
c4.metric("Current average (R1 & R2)", f"{(ROUND_1 + ROUND_2) / 2:.1f}")

tab_pred, tab_cmp, tab_arb, tab_data = st.tabs([
    "My ML Predictions",
    "Model Comparison",
    "Arbitrary Values",
    "About the Data",
])

# ============================================================================
# [4] TAB 1: MY ML PREDICTIONS
# ============================================================================
with tab_pred:
  st.subheader("My Round 3 prediction")
  p1, p2 = st.columns([1, 2.4])
  p1.metric("My predicted Round 3 score", f"{MY_ROUND_3_PREDICTION:.2f}")
  p2.info(
      "This is **my own submitted prediction** for Round 3. The model outputs"
      " below are generated live from the pre-trained models on synthetic"
      " data for comparison."
  )

  st.subheader("ML-predicted scores, final average and tier")
  st.dataframe(my_df, hide_index=True, width="stretch")

  st.subheader("Score trend")
  left_t, right_t = st.columns([2.15, 1])
  with left_t:
    fig, ax = new_fig(7.6, 3.9)
    ax.axhline(80, color=GRID, linestyle="--", linewidth=1)
    ax.axhline(60, color=GRID, linestyle="--", linewidth=1)
    ax.text(0.4, 80.8, "High ≥ 80", color=MUTED, fontsize=8)
    ax.text(0.4, 60.8, "Average ≥ 60", color=MUTED, fontsize=8)
    ax.plot(
        [1, 2],
        [ROUND_1, ROUND_2],
        color=INK,
        linewidth=2,
        marker="o",
        markersize=8,
        markerfacecolor=BG_DARK,
        markeredgewidth=2,
        label="Actual (R1, R2)",
        zorder=4,
    )
    for name, row_s, mk in [
        (LR_NAME, lr_vals, "s"),
        (RF_NAME, rf_vals, "^"),
    ]:
      ys = [ROUND_2, row_s["Round 3"], row_s["Round 4"], row_s["Round 5"]]
      ax.plot(
          [2, 3, 4, 5],
          ys,
          color=MODEL_COLORS[name],
          linewidth=2,
          linestyle="--",
          marker=mk,
          markersize=8,
          markeredgecolor=SURFACE,
          markeredgewidth=1.5,
          label=f"{name} (predicted)",
          zorder=3,
      )
    ax.scatter(
        [3],
        [MY_ROUND_3_PREDICTION],
        marker="*",
        s=260,
        facecolor="none",
        edgecolor=INK,
        linewidth=1.4,
        zorder=5,
        label="My R3 prediction",
    )
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xticklabels(["Round 1", "Round 2", "Round 3", "Round 4", "Round 5"])
    ax.set_xlim(0.35, 5.3)
    ax.set_ylim(40, 105)
    ax.set_ylabel("Score")
    style_axes(ax)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
  with right_t:
    chart_summary(
        "Moving from 50 to 100 lifts both model paths into a steady"
        " upper-middle band, while my Round 3 prediction sits right near them."
    )
    st.metric(
        "Model R3 gap (RF vs LR)",
        f"{abs(float(rf_vals['Round 3']) - float(lr_vals['Round 3'])):.2f}",
    )

# ============================================================================
# [5] TAB 2: MODEL COMPARISON
# ============================================================================
with tab_cmp:
  st.caption(
      f"Held-out test set: {ev['n_test']} synthetic rows (trained on"
      f" {ev['n_train']}). Reflects synthetic fit only, not real-world"
      " accuracy."
  )

  st.subheader("Regression models")
  reg = ev["reg_table"]
  st.dataframe(
      highlight(
          highlight(
              reg.style.format("{:.3f}"), "min", subset=["MAE", "MSE", "RMSE"]
          ),
          "max",
          subset=["R²"],
      ),
      width="stretch",
  )

  g1, g2 = st.columns(2)
  with g1:
    fig, ax = new_fig(5.2, 3.7)
    metrics, xs, w = ["MAE", "RMSE"], np.arange(2), 0.36
    for i, name in enumerate((LR_NAME, RF_NAME)):
      vals = [reg.loc[name, k] for k in metrics]
      bars = ax.bar(
          xs + (i - 0.5) * (w + 0.03),
          vals,
          w,
          color=MODEL_COLORS[name],
          label=name,
      )
      for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.15,
            f"{v:.2f}",
            ha="center",
            fontsize=8.5,
            color=INK,
        )
    ax.set_xticks(xs)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Error (score points) – lower is better")
    ax.set_title("Prediction error", loc="left", fontsize=11, color=INK)
    ax.set_ylim(0, max(reg["RMSE"]) * 1.25)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper right")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    chart_summary(
        "Lower bars show smaller average errors across the synthetic test rows."
    )
  with g2:
    fig, ax = new_fig(5.2, 3.7)
    names = [LR_NAME, RF_NAME]
    vals = [reg.loc[n, "R²"] for n in names]
    bars = ax.bar(names, vals, 0.45, color=[MODEL_COLORS[n] for n in names])
    for b, v in zip(bars, vals):
      ax.text(
          b.get_x() + b.get_width() / 2,
          v + 0.015,
          f"{v:.3f}",
          ha="center",
          fontsize=9,
          color=INK,
      )
    ax.set_ylim(0, 1)
    ax.set_ylabel("R² – higher is better")
    ax.set_title("Variance explained (R²)", loc="left", fontsize=11, color=INK)
    style_axes(ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    chart_summary(
        "Higher R² means more variance captured on synthetic data, though real"
        " rounds may behave differently."
    )

  sc_col, sum_col = st.columns([2.15, 1])
  with sc_col:
    fig, ax = new_fig(7.6, 3.9)
    lo = min(
        ev["actual_final"].min(), *(v.min() for v in ev["pred_final"].values())
    )
    hi = max(
        ev["actual_final"].max(), *(v.max() for v in ev["pred_final"].values())
    )
    ax.plot(
        [lo, hi],
        [lo, hi],
        color=MUTED,
        linestyle="--",
        linewidth=1.2,
        label="Perfect prediction
