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
            <span class="tds-pill">2 Real Input Rounds</span>
            <span class="tds-pill">4 Trained Models</span>
            <span class="tds-pill">Edge-Case Tested</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown('<hr class="canva-divider">', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Name", STUDENT_NAME)
c2.metric("Round 1", f"{ROUND_1:.0f}")
c3.metric("Round 2", f"{ROUND_2:.0f}")
c4.metric("Current average (R1 & R2)", f"{(ROUND_1 + ROUND_2) / 2:.1f}")

tab_pred, tab_cmp, tab_anom, tab_data = st.tabs([
    "My ML Predictions",
    "Model Comparison",
    "Anomalous Values",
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
  fig, ax = new_fig(8.5, 4.0)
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
      markeredgecolor=SURFACE,
      markeredgewidth=1.5,
      label="Actual (R1, R2)",
      zorder=4,
  )
  for name, row_s, mk in [
      (LR_NAME, lr_vals, "s"),
      (RF_NAME, rf_vals, "^"),
  ]:
    ys = [
        ROUND_2,
        row_s["Round 3"],
        row_s["Round 4"],
        row_s["Round 5"],
    ]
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
  chart_gist(
      "Going from 50 in Round 1 to 100 in Round 2 pulls predictions into a"
      " solid upper-middle zone, with my Round 3 pick sitting right alongside"
      " the model estimates."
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
    chart_gist(
        "Smaller bars mean tighter average errors on the synthetic test set."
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
    chart_gist(
        "Higher R² shows how much of the synthetic score pattern each model"
        " captures."
    )

  fig, ax = new_fig(9, 4.2)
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
      label="Perfect prediction (y = x)",
  )
  for name, mk in ((LR_NAME, "o"), (RF_NAME, "^")):
    ax.scatter(
        ev["actual_final"],
        ev["pred_final"][name],
        s=34,
        alpha=0.75,
        marker=mk,
        color=MODEL_COLORS[name],
        edgecolor=SURFACE,
        linewidth=0.5,
        label=name,
    )
  ax.set_xlabel("Actual final average (test set)")
  ax.set_ylabel("Predicted final average")
  ax.set_title(
      "Actual vs predicted final average", loc="left", fontsize=11, color=INK
  )
  style_axes(ax, grid_axis="both")
  ax.legend(frameon=False, fontsize=8.5, labelcolor=INK)
  fig.tight_layout()
  st.pyplot(fig)
  plt.close(fig)
  chart_gist(
      "Points near the diagonal line track actual test averages well; wider"
      " scatter shows where guesses drift."
  )

  with st.expander("Per-target regression metrics (MAE and R²)"):
    st.dataframe(
        pd.concat(ev["per_target"], axis=1).style.format("{:.3f}"),
        width="stretch",
    )

  st.markdown('<hr class="canva-divider">', unsafe_allow_html=True)
  st.subheader("Classification models")
  clf = ev["clf_table"]
  st.dataframe(highlight(clf.style.format("{:.3f}"), "max"), width="stretch")

  fig, ax = new_fig(8.5, 3.7)
  metrics, xs, w = list(clf.columns), np.arange(len(clf.columns)), 0.36
  for i, name in enumerate((LR_NAME, RF_NAME)):
    vals = [clf.loc[name, k] for k in metrics]
    bars = ax.bar(
        xs + (i - 0.5) * (w + 0.03),
        vals,
        w,
        color=MODEL_COLORS[name],
        label=("Logistic Regression" if i == 0 else RF_NAME),
    )
    for b, v in zip(bars, vals):
      ax.text(
          b.get_x() + b.get_width() / 2,
          v + 0.012,
          f"{v:.2f}",
          ha="center",
          fontsize=8.5,
          color=INK,
      )
  ax.set_xticks(xs)
  ax.set_xticklabels(metrics)
  ax.set_ylim(0, 1.05)
  ax.set_title(
      "Classification metrics (higher is better)", loc="left", fontsize=11, color=INK
  )
  style_axes(ax)
  ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper right")
  fig.tight_layout()
  st.pyplot(fig)
  plt.close(fig)
  chart_gist(
      "Strong scores across accuracy, precision, recall, and F1 on the"
      " synthetic test split."
  )

  cm_cols = st.columns(2)
  for col, (name, title) in zip(
      cm_cols, [(LR_NAME, "Logistic Regression"), (RF_NAME, "Random Forest")]
  ):
    with col:
      cm = ev["cms"][name]
      fig, ax = new_fig(4.6, 4.0)
      ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(int(cm.max()), 1))
      ax.set_xticks(range(3))
      ax.set_yticks(range(3))
      ax.set_xticklabels(TIERS)
      ax.set_yticklabels(TIERS)
      for i in range(3):
        for j in range(3):
          ax.text(
              j,
              i,
              int(cm[i, j]),
              ha="center",
              va="center",
              fontsize=12,
              color="white" if cm[i, j] > cm.max() * 0.55 else "#111827",
          )
      ax.set_xlabel("Predicted tier")
      ax.set_ylabel("Actual tier")
      ax.set_title(title, loc="left", fontsize=11, color=INK)
      ax.tick_params(colors=MUTED, labelsize=9)
      for s in ax.spines.values():
        s.set_visible(False)
      ax.xaxis.label.set_color(MUTED)
      ax.yaxis.label.set_color(MUTED)
      fig.tight_layout()
      st.pyplot(fig)
      plt.close(fig)
  chart_gist(
      "Diagonal cells are correct tier matches; small off-diagonal counts"
      " sit near tier cutoffs."
  )

  with st.expander("Per-tier precision / recall / F1"):
    rc = st.columns(2)
    for col, (name, title) in zip(
        rc, [(LR_NAME, "Logistic Regression"), (RF_NAME, "Random Forest")]
    ):
      col.markdown(f"**{title}**")
      col.dataframe(
          ev["reports"][name].style.format({
              "precision": "{:.2f}",
              "recall": "{:.2f}",
              "f1-score": "{:.2f}",
              "support": "{:.0f}",
          }),
          width="stretch",
      )

# ============================================================================
# [6] TAB 3: ANOMALOUS VALUES
# ============================================================================
with tab_anom:
  try:
    st.subheader("Anomalous values & boundary cases")
    st.markdown(
        """
        <div class="tds-card">
            <strong>Why anomalous values matter:</strong> Normal scores sit on a 0–100 scale.
            Values like <strong>-50</strong> (unattempted), <strong>0</strong> (zero/no contribution), or
            values below <strong>0</strong> or above <strong>100</strong> test how models handle out-of-range inputs.
        </div>
        """,
        unsafe_allow_html=True,
    )

    a1, a2 = st.columns(2)
    anom_r1 = a1.number_input(
        "Test Round 1 value", -200.0, 200.0, -50.0, 1.0, key="anom_r1"
    )
    anom_r2 = a2.number_input(
        "Test Round 2 value", -200.0, 200.0, 0.0, 1.0, key="anom_r2"
    )
    st.info(
        f"**Flag check:** Round 1 → {classify_anomaly(anom_r1)}  |  Round 2 →"
        f" {classify_anomaly(anom_r2)}"
    )
    st.dataframe(
        pred_rows(anom_r1, anom_r2, models), hide_index=True, width="stretch"
    )

    scenarios = pd.DataFrame({
        "round_1": [-50.0, 0.0, 85.0, -10.0, 120.0],
        "round_2": [0.0, -50.0, 0.0, 75.0, 95.0],
    })
    sc_table = pd.DataFrame({
        "Scenario": [
            "Unattempted R1 (-50), Zero R2 (0)",
            "Zero R1 (0), Unattempted R2 (-50)",
            "High R1 (85), Zero R2 (0)",
            "Negative R1 (-10), Normal R2 (75)",
            "Over-100 R1 (120), High R2 (95)",
        ],
        "R1 Flag": [classify_anomaly(v) for v in scenarios["round_1"]],
        "R2 Flag": [classify_anomaly(v) for v in scenarios["round_2"]],
        "LR Final Avg": np.round(models["lr_reg"].predict(scenarios)[:, 3], 2),
        "RF Final Avg": np.round(models["rf_reg"].predict(scenarios)[:, 3], 2),
    })
    st.dataframe(sc_table, hide_index=True, width="stretch")

    fig, ax = new_fig(8.5, 3.6)
    y_pos = np.arange(len(sc_table))
    ax.barh(
        y_pos - 0.18,
        sc_table["LR Final Avg"],
        height=0.35,
        color=BLUE,
        label=LR_NAME,
    )
    ax.barh(
        y_pos + 0.18,
        sc_table["RF Final Avg"],
        height=0.35,
        color=ORANGE,
        label=RF_NAME,
    )
    ax.axvline(0, color=MUTED, linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sc_table["Scenario"])
    ax.invert_yaxis()
    ax.set_xlabel("Predicted Final Average")
    ax.set_title(
        "Model predictions across anomalous test inputs",
        loc="left",
        fontsize=11,
        color=INK,
    )
    style_axes(ax, grid_axis="x")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    chart_gist(
        "Random Forest stays bounded to its training range while Linear"
        " Regression extrapolates linearly on extreme inputs."
    )
  except Exception as err:
    st.error(f"Could not render Anomalous Values tab: {err}")

# ============================================================================
# [7] TAB 4: ABOUT THE DATA
# ============================================================================
with tab_data:
  try:
    st.subheader("Data, features and approach")
    st.warning(
        "**Only two real scores exist (Round 1 and Round 2), which is far too"
        " little to train a reliable model.** Models are trained on a"
        " **synthetic dataset**, so test metrics do **not** guarantee"
        " real-world accuracy."
    )
    st.markdown(
        f"""
        <div class="tds-card">
            <p style="margin:0 0 8px 0;"><strong>Dataset:</strong> {len(data)} synthetic rows on a 0–100 scale with a fixed random seed.</p>
            <p style="margin:0 0 8px 0;"><strong>Features &amp; Targets:</strong> Uses Round 1 and Round 2 to predict Rounds 3–5 and final average (regression), plus tier (classification: High ≥ 80, Average 60 to &lt; 80, Low &lt; 60).</p>
            <p style="margin:0 0 8px 0;"><strong>Split:</strong> 80% train / 20% test (<code>random_state=42</code>; stratified for classification), no target leakage.</p>
            <p style="margin:0;"><strong>Models:</strong> Linear Regression, Random Forest Regressor (150 trees), Logistic Regression, and Random Forest Classifier (150 trees).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("Preview the synthetic dataset"):
      st.dataframe(data.head(25), hide_index=True, width="stretch")
      if "performance_category" in data.columns:
        st.caption(
            f"Tier counts: {data['performance_category'].value_counts().to_dict()}"
        )
  except Exception as err:
    st.error(f"Could not render About the Data tab: {err}")
