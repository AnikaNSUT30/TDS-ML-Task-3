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
# [0] PERSONAL DETAILS & CONSTANTS (EDIT SCORES / NAME HERE)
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

BG_DARK = "#070B12"
SURFACE = "#0D1524"
INK_LIGHT = "#F1F6FC"
BLUE = "#2B8CFF"
ORANGE = "#F47230"
INK = "#E6EFFA"
MUTED = "#94A8C4"
GRID = "#1C2B45"
MODEL_COLORS = {LR_NAME: BLUE, RF_NAME: ORANGE}

# ============================================================================
# [1] PAGE CONFIG, CSS THEME & HELPERS (EDIT COLORS / SPACING HERE)
# ============================================================================
st.set_page_config(
    page_title="ML Score Prediction – Round 3 | The Debugging Society",
    layout="wide",
)

st.markdown(
    f"""
    <style>
        .stApp {{
            background-color: {BG_DARK};
            color: {INK_LIGHT};
        }}
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1140px;
        }}
        h1, h2, h3 {{
            color: {INK_LIGHT} !important;
            font-weight: 600 !important;
            letter-spacing: -0.01em;
        }}
        .tds-header {{
            padding: 14px 18px;
            border-radius: 10px;
            background: {SURFACE};
            border: 1px solid rgba(43, 140, 255, 0.22);
        }}
        .tds-eyebrow {{
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #68B5FF;
            margin-bottom: 3px;
        }}
        .tds-title {{
            margin: 0;
            font-size: 1.45rem;
            line-height: 1.25;
            color: {INK_LIGHT};
        }}
        .tds-subtitle {{
            margin: 4px 0 0 0;
            font-size: 0.86rem;
            color: {MUTED};
        }}
        .tds-card {{
            padding: 14px 18px;
            border-radius: 10px;
            background: {SURFACE};
            border-left: 3px solid {BLUE};
            border-top: 1px solid rgba(43, 140, 255, 0.14);
            border-right: 1px solid rgba(43, 140, 255, 0.14);
            border-bottom: 1px solid rgba(43, 140, 255, 0.14);
            margin-bottom: 12px;
        }}
        div[data-testid="stMetric"] {{
            background-color: {SURFACE};
            border: 1px solid rgba(43, 140, 255, 0.16);
            border-radius: 10px;
            padding: 10px 14px;
        }}
        div[data-testid="stMetric"] label {{
            color: {MUTED} !important;
            font-size: 0.78rem !important;
        }}
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
            color: {INK_LIGHT} !important;
            font-size: 1.3rem !important;
            font-weight: 650 !important;
        }}
        button[data-baseweb="tab"] {{
            padding: 9px 14px !important;
            color: {MUTED} !important;
            font-weight: 600 !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: #68B5FF !important;
            border-bottom: 2px solid {BLUE} !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


def find_logo():
  for name in ("logo.jpg", "logo.png", "banner.jpg", "banner.png"):
    p = os.path.join(BASE_DIR, name)
    if os.path.exists(p):
      return p
  return None


def tier_from_average(avg: float) -> str:
  if avg >= 80:
    return "High"
  if avg >= 60:
    return "Average"
  return "Low"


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
  for side in ("top", "right"):
    ax.spines[side].set_visible(False)
  for side in ("left", "bottom"):
    ax.spines[side].set_color(GRID)
  ax.tick_params(colors=MUTED, labelsize=9)
  ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
  ax.set_axisbelow(True)
  ax.xaxis.label.set_color(MUTED)
  ax.yaxis.label.set_color(MUTED)


def new_fig(w, h, **kw):
  fig, ax = plt.subplots(figsize=(w, h), **kw)
  fig.patch.set_facecolor(SURFACE)
  ax.set_facecolor(SURFACE)
  return fig, ax


def highlight(styler, best="min", subset=None):
  props = "background-color:#15345B;color:#F1F6FC;font-weight:600"
  fn = styler.highlight_min if best == "min" else styler.highlight_max
  return fn(axis=0, subset=subset, props=props)


# ============================================================================
# [2] DATA & MODEL LOADING + TEST EVALUATION
# ============================================================================
@st.cache_resource
def load_models():
  return {
      "lr_reg": joblib.load(os.path.join(BASE_DIR, "linear_regressor.joblib")),
      "rf_reg": joblib.load(os.path.join(BASE_DIR, "rf_regressor.joblib")),
      "lr_clf": joblib.load(os.path.join(BASE_DIR, "logistic_classifier.joblib")),
      "rf_clf": joblib.load(os.path.join(BASE_DIR, "rf_classifier.joblib")),
  }


@st.cache_data
def load_data():
  return pd.read_csv(os.path.join(BASE_DIR, "synthetic_scores.csv"))


@st.cache_data
def evaluate():
  m = load_models()
  df = load_data()
  X = df[["round_1", "round_2"]]

  y = df[TARGETS]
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
  reg_table = pd.DataFrame(reg_rows).T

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
  clf_table = pd.DataFrame(clf_rows).T

  return {
      "reg_table": reg_table,
      "per_target": per_target,
      "actual_final": y_te["final_average"].to_numpy(),
      "pred_final": {k: v[:, 3] for k, v in preds.items()},
      "clf_table": clf_table,
      "cms": cms,
      "reports": reports,
      "n_train": len(df) - len(X_te),
      "n_test": len(X_te),
  }


try:
  models = load_models()
  data = load_data()
  ev = evaluate()
except FileNotFoundError as exc:
  st.error(
      f"Missing file: {exc}. Keep app.py, the four .joblib files and"
      " synthetic_scores.csv in the same folder."
  )
  st.stop()

X_me = pd.DataFrame({"round_1": [ROUND_1], "round_2": [ROUND_2]})
reg_out = {
    LR_NAME: models["lr_reg"].predict(X_me)[0],
    RF_NAME: models["rf_reg"].predict(X_me)[0],
}
clf_out = {
    LR_NAME: models["lr_clf"].predict(X_me)[0],
    RF_NAME: models["rf_clf"].predict(X_me)[0],
}
current_avg = (ROUND_1 + ROUND_2) / 2

# ============================================================================
# [3] HEADER, TOP METRICS & TAB NAVIGATION
# ============================================================================
logo_path = find_logo()
h_logo, h_main = st.columns([0.1, 0.9], vertical_alignment="center")
with h_logo:
  if logo_path:
    st.image(logo_path, width=72)
with h_main:
  st.markdown(
      """
      <div class="tds-header">
          <div class="tds-eyebrow">The Debugging Society • ML-Task-3</div>
          <h1 class="tds-title">ML Score Prediction – Round 3</h1>
          <p class="tds-subtitle">Predicts Rounds 3–5, final five-round average and performance tier from Round 1 and Round 2 scores.</p>
      </div>
      """,
      unsafe_allow_html=True,
  )

c1, c2, c3, c4 = st.columns(4)
c1.metric("Name", STUDENT_NAME)
c2.metric("Round 1", f"{ROUND_1:.0f}")
c3.metric("Round 2", f"{ROUND_2:.0f}")
c4.metric("Current average (R1 & R2)", f"{current_avg:.1f}")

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
  rows = []
  for name in (LR_NAME, RF_NAME):
    o = reg_out[name]
    rows.append({
        "Model": name,
        "Round 3": round(float(o[0]), 2),
        "Round 4": round(float(o[1]), 2),
        "Round 5": round(float(o[2]), 2),
        "Final average": round(float(o[3]), 2),
        "Tier (classifier)": clf_out[name],
        "Tier (from predicted avg)": tier_from_average(float(o[3])),
    })
  st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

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
  styles = {LR_NAME: ("s", "--"), RF_NAME: ("^", "--")}
  for name in (LR_NAME, RF_NAME):
    mk, ls = styles[name]
    ys = [ROUND_2] + [float(v) for v in reg_out[name][:3]]
    ax.plot(
        [2, 3, 4, 5],
        ys,
        color=MODEL_COLORS[name],
        linewidth=2,
        linestyle=ls,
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

# ============================================================================
# [5] TAB 2: MODEL COMPARISON
# ============================================================================
with tab_cmp:
  st.caption(
      f"Metrics are computed on a held-out test set of {ev['n_test']} synthetic"
      f" rows (trained on {ev['n_train']}). They describe fit to synthetic"
      " data only, not real-world accuracy."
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
    metrics = ["MAE", "RMSE"]
    xs = np.arange(len(metrics))
    w = 0.36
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

  with st.expander("Per-target regression metrics (MAE and R²)"):
    st.dataframe(
        pd.concat(ev["per_target"], axis=1).style.format("{:.3f}"),
        width="stretch",
    )

  st.divider()
  st.subheader("Classification models")
  clf = ev["clf_table"]
  st.dataframe(highlight(clf.style.format("{:.3f}"), "max"), width="stretch")

  fig, ax = new_fig(8.5, 3.7)
  metrics = list(clf.columns)
  xs = np.arange(len(metrics))
  w = 0.36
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
            <strong>Why anomalous values matter:</strong> Standard round scores sit on a 0–100 scale.
            Values like <strong>-50</strong> (unattempted), <strong>0</strong> (zero/no contribution), or
            numbers below <strong>0</strong> or above <strong>100</strong> sit outside normal assumptions.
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

    X_anom = pd.DataFrame({"round_1": [anom_r1], "round_2": [anom_r2]})
    lr_reg = models["lr_reg"].predict(X_anom)[0]
    rf_reg = models["rf_reg"].predict(X_anom)[0]
    lr_clf = models["lr_clf"].predict(X_anom)[0]
    rf_clf = models["rf_clf"].predict(X_anom)[0]

    st.dataframe(
        pd.DataFrame([
            {
                "Model": LR_NAME,
                "Round 3": round(float(lr_reg[0]), 2),
                "Round 4": round(float(lr_reg[1]), 2),
                "Round 5": round(float(lr_reg[2]), 2),
                "Final average": round(float(lr_reg[3]), 2),
                "Tier (classifier)": lr_clf,
                "Tier (from predicted avg)": tier_from_average(float(lr_reg[3])),
            },
            {
                "Model": RF_NAME,
                "Round 3": round(float(rf_reg[0]), 2),
                "Round 4": round(float(rf_reg[1]), 2),
                "Round 5": round(float(rf_reg[2]), 2),
                "Final average": round(float(rf_reg[3]), 2),
                "Tier (classifier)": rf_clf,
                "Tier (from predicted avg)": tier_from_average(float(rf_reg[3])),
            },
        ]),
        hide_index=True,
        width="stretch",
    )

    scenarios = pd.DataFrame({
        "round_1": [-50.0, 0.0, 85.0, -10.0, 120.0],
        "round_2": [0.0, -50.0, 0.0, 75.0, 95.0],
    })
    sc_lr = models["lr_reg"].predict(scenarios)
    sc_rf = models["rf_reg"].predict(scenarios)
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
        "LR Final Avg": np.round(sc_lr[:, 3], 2),
        "RF Final Avg": np.round(sc_rf[:, 3], 2),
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
        " little to train a reliable model.** Models are trained on a clearly"
        " labelled **synthetic dataset**, so test metrics do **not** guarantee"
        " real-world accuracy."
    )
    st.markdown(
        f"""
        <div class="tds-card">
            <p style="margin:0 0 8px 0;"><strong>Dataset:</strong> {len(data)} synthetic rows on a 0–100 scale with a fixed random seed for reproducibility.</p>
            <p style="margin:0 0 8px 0;"><strong>Features &amp; Targets:</strong> Uses Round 1 and Round 2 to predict Rounds 3–5 and final average (regression), plus tier (classification: High ≥ 80, Average 60 to &lt; 80, Low &lt; 60).</p>
            <p style="margin:0 0 8px 0;"><strong>Train / Test Split:</strong> 80% train / 20% test (<code>random_state=42</code>; stratified for classification) with no target leakage.</p>
            <p style="margin:0;"><strong>Models:</strong> Linear Regression &amp; Random Forest Regressor (150 trees); Logistic Regression &amp; Random Forest Classifier (150 trees).</p>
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
