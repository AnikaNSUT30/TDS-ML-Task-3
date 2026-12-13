"""ML Score Prediction Challenge - Round 3.

Personal prediction app: predicts Rounds 3-5, the final five-round average and the
performance tier from Round 1 and Round 2 scores, compares the models, and offers a
separate what-if simulator.

Models are trained in the notebook on a clearly labelled SYNTHETIC dataset and loaded
here (no retraining). Metrics are re-computed on the same held-out test split.
"""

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

# ----------------------------------------------------------------------------
# EDIT THESE: your personal details
# ----------------------------------------------------------------------------
STUDENT_NAME = "Anika Mittal"
ROUND_1 = 50.0
ROUND_2 = 100.0
MY_ROUND_3_PREDICTION = 79.49  # my own submitted Round 3 prediction
# ----------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TARGETS = ["round_3", "round_4", "round_5", "final_average"]
TIERS = ["Low", "Average", "High"]
LR_NAME = "Linear / Logistic"
RF_NAME = "Random Forest"

# Chart colours: categorical slots 1 and 2 of a validated palette (light surface).
# Colour follows the model family everywhere in the app.
BLUE = "#257de0"  # Linear Regression / Logistic Regression
ORANGE = "#f47230"  # Random Forest
INK = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"
NEUTRAL = "#9a9a9a"
MODEL_COLORS = {LR_NAME: BLUE, RF_NAME: ORANGE}

st.set_page_config(page_title="ML Score Prediction – Round 3", layout="wide")


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def tier_from_average(avg: float) -> str:
  """Rule from the brief: High >= 80, Average 60 to <80, Low < 60."""
  if avg >= 80:
    return "High"
  if avg >= 60:
    return "Average"
  return "Low"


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
  fig.patch.set_facecolor("white")
  return fig, ax


def highlight(styler, best="min", subset=None):
  props = "background-color:#d6e8fb;color:#191919;font-weight:600"
  fn = styler.highlight_min if best == "min" else styler.highlight_max
  return fn(axis=0, subset=subset, props=props)


# ----------------------------------------------------------------------------
# Loading models + data, and evaluating on the held-out test split
# ----------------------------------------------------------------------------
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
  """Re-creates the notebook's test splits (random_state=42) and scores the saved models."""
  m = load_models()
  df = load_data()
  X = df[["round_1", "round_2"]]

  # Regression (80/20 split, same as notebook)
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

  # Classification (80/20 stratified split, same as notebook)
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
        classification_report(yc_te, p, labels=TIERS, output_dict=True, zero_division=0)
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

# ----------------------------------------------------------------------------
# ML predictions for MY scores (computed once)
# ----------------------------------------------------------------------------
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

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("ML Score Prediction – Round 3")
st.caption(
    "Predicts Rounds 3–5, the final five-round average and a performance tier"
    " from my Round 1 and Round 2 scores. Models are trained on a **synthetic**"
    " dataset (see the *About the Data* tab)."
)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Name", STUDENT_NAME)
c2.metric("Round 1", f"{ROUND_1:.0f}")
c3.metric("Round 2", f"{ROUND_2:.0f}")
c4.metric("Current average (R1 & R2)", f"{current_avg:.1f}")

tab_pred, tab_cmp, tab_what, tab_data = st.tabs(
    ["My ML Predictions", "Model Comparison", "What-If Simulator", "About the Data"]
)

# ----------------------------------------------------------------------------
# Tab 1: predictions
# ----------------------------------------------------------------------------
with tab_pred:
  st.subheader("My Round 3 prediction")
  p1, p2 = st.columns([1, 2])
  p1.metric("My predicted Round 3 score", f"{MY_ROUND_3_PREDICTION:.2f}")
  p2.info(
      "This is **my own submitted prediction** for Round 3. The model outputs"
      " below are shown for comparison and are generated live from the trained"
      " models. No external benchmark is used."
  )

  st.subheader("ML-predicted scores, final average and tier")
  rows = []
  for name in (LR_NAME, RF_NAME):
    o = reg_out[name]
    rows.append(
        {
            "Model": name,
            "Round 3": round(float(o[0]), 2),
            "Round 4": round(float(o[1]), 2),
            "Round 5": round(float(o[2]), 2),
            "Final average": round(float(o[3]), 2),
            "Tier (classifier)": clf_out[name],
            "Tier (from predicted avg)": tier_from_average(float(o[3])),
        }
    )
  st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
  st.caption(
      "Regression and classification are separate models: *Tier (classifier)* is"
      " predicted directly from R1 and R2, while *Tier (from predicted avg)* applies"
      " the 80 / 60 thresholds to the regression output. They can occasionally"
      " differ near a boundary. The final average is a separate model output, so it"
      " can differ slightly from the mean of the five round scores."
  )

  st.subheader("Score trend")
  fig, ax = new_fig(8.5, 4.2)
  ax.axhline(80, color=GRID, linestyle="--", linewidth=1)
  ax.axhline(60, color=GRID, linestyle="--", linewidth=1)
  ax.text(0.4, 80.8, "High ≥ 80", color=MUTED, fontsize=8)
  ax.text(0.4, 60.8, "Average ≥ 60", color=MUTED, fontsize=8)
  ax.plot([1, 2], [ROUND_1, ROUND_2], color=INK, linewidth=2, marker="o",
          markersize=8, markeredgecolor="white", markeredgewidth=1.5,
          label="Actual (R1, R2)", zorder=4)
  styles = {LR_NAME: ("s", "--"), RF_NAME: ("^", "--")}
  for name in (LR_NAME, RF_NAME):
    mk, ls = styles[name]
    ys = [ROUND_2] + [float(v) for v in reg_out[name][:3]]
    ax.plot([2, 3, 4, 5], ys, color=MODEL_COLORS[name], linewidth=2, linestyle=ls,
            marker=mk, markersize=8, markeredgecolor="white", markeredgewidth=1.5,
            label=f"{name} (predicted)", zorder=3)
  ax.scatter([3], [MY_ROUND_3_PREDICTION], marker="*", s=260, facecolor="none",
             edgecolor=INK, linewidth=1.4, zorder=5, label="My R3 prediction")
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

# ----------------------------------------------------------------------------
# Tab 2: model comparison
# ----------------------------------------------------------------------------
with tab_cmp:
  st.caption(
      f"Metrics are computed on a held-out test set of {ev['n_test']} synthetic"
      f" rows (the models were trained on {ev['n_train']}). They describe fit to"
      " synthetic data only, not real-world accuracy."
  )

  # ---- Regression ----
  st.subheader("Regression models")
  reg = ev["reg_table"]
  st.dataframe(
      highlight(
          highlight(reg.style.format("{:.3f}"), "min", subset=["MAE", "MSE", "RMSE"]),
          "max",
          subset=["R²"],
      ),
      width="stretch",
  )
  best_reg = reg["R²"].idxmax()
  st.markdown(
      f"**{best_reg}** has the lower errors and the higher R² on the test set"
      " (highlighted = best). Scores are averaged across Round 3, Round 4, Round 5"
      " and the final average."
  )

  g1, g2 = st.columns(2)
  with g1:
    fig, ax = new_fig(5.2, 3.8)
    metrics = ["MAE", "RMSE"]
    xs = np.arange(len(metrics))
    w = 0.36
    for i, name in enumerate((LR_NAME, RF_NAME)):
      vals = [reg.loc[name, k] for k in metrics]
      bars = ax.bar(xs + (i - 0.5) * (w + 0.03), vals, w, color=MODEL_COLORS[name],
                    label=name)
      for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center",
                fontsize=8.5, color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Error (score points) – lower is better")
    ax.set_title("Prediction error", loc="left", fontsize=11, color=INK)
    ax.set_ylim(0, max(reg["RMSE"]) * 1.25)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="lower right",
              bbox_to_anchor=(1.0, 1.0), ncol=1)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
  with g2:
    fig, ax = new_fig(5.2, 3.8)
    names = [LR_NAME, RF_NAME]
    vals = [reg.loc[n, "R²"] for n in names]
    bars = ax.bar(names, vals, 0.45, color=[MODEL_COLORS[n] for n in names])
    for b, v in zip(bars, vals):
      ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center",
              fontsize=9, color=INK)
    ax.set_ylim(0, 1)
    ax.set_ylabel("R² – higher is better")
    ax.set_title("Variance explained (R²)", loc="left", fontsize=11, color=INK)
    style_axes(ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

  fig, ax = new_fig(9, 4.4)
  lo = min(ev["actual_final"].min(), *(v.min() for v in ev["pred_final"].values()))
  hi = max(ev["actual_final"].max(), *(v.max() for v in ev["pred_final"].values()))
  ax.plot([lo, hi], [lo, hi], color=MUTED, linestyle="--", linewidth=1.2,
          label="Perfect prediction (y = x)")
  for name, mk in ((LR_NAME, "o"), (RF_NAME, "^")):
    ax.scatter(ev["actual_final"], ev["pred_final"][name], s=34, alpha=0.65,
               marker=mk, color=MODEL_COLORS[name], edgecolor="white", linewidth=0.5,
               label=name)
  ax.set_xlabel("Actual final average (test set)")
  ax.set_ylabel("Predicted final average")
  ax.set_title("Actual vs predicted final average", loc="left", fontsize=11,
               color=INK)
  style_axes(ax, grid_axis="both")
  ax.legend(frameon=False, fontsize=8.5, labelcolor=INK)
  fig.tight_layout()
  st.pyplot(fig)
  plt.close(fig)

  with st.expander("Per-target regression metrics (MAE and R²)"):
    pt = pd.concat(ev["per_target"], axis=1)
    st.dataframe(pt.style.format("{:.3f}"), width="stretch")

  st.divider()

  # ---- Classification ----
  st.subheader("Classification models")
  clf = ev["clf_table"]
  st.dataframe(
      highlight(clf.style.format("{:.3f}"), "max"),
      width="stretch",
  )
  st.caption(
      "Precision, recall and F1 are weighted averages over the three tiers"
      " (High ≥ 80, Average 60 to < 80, Low < 60)."
  )

  fig, ax = new_fig(8.5, 3.8)
  metrics = list(clf.columns)
  xs = np.arange(len(metrics))
  w = 0.36
  for i, name in enumerate((LR_NAME, RF_NAME)):
    vals = [clf.loc[name, k] for k in metrics]
    bars = ax.bar(xs + (i - 0.5) * (w + 0.03), vals, w, color=MODEL_COLORS[name],
                  label=("Logistic Regression" if i == 0 else RF_NAME))
    for b, v in zip(bars, vals):
      ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center",
              fontsize=8.5, color=INK)
  ax.set_xticks(xs)
  ax.set_xticklabels(metrics)
  ax.set_ylim(0, 1.05)
  ax.set_title("Classification metrics (higher is better)", loc="left",
               fontsize=11, color=INK)
  style_axes(ax)
  ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="lower right",
            bbox_to_anchor=(1.0, 1.0), ncol=2)
  fig.tight_layout()
  st.pyplot(fig)
  plt.close(fig)

  st.markdown("**Confusion matrices (test set)** – rows are actual tier, columns are predicted tier.")
  cm_cols = st.columns(2)
  for col, (name, title) in zip(
      cm_cols, [(LR_NAME, "Logistic Regression"), (RF_NAME, "Random Forest")]
  ):
    with col:
      cm = ev["cms"][name]
      fig, ax = new_fig(4.6, 4.0)
      ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
      ax.set_xticks(range(3))
      ax.set_yticks(range(3))
      ax.set_xticklabels(TIERS)
      ax.set_yticklabels(TIERS)
      for i in range(3):
        for j in range(3):
          ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=12,
                  color="white" if cm[i, j] > cm.max() * 0.55 else INK)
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
          ev["reports"][name].style.format(
              {"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}",
               "support": "{:.0f}"}
          ),
          width="stretch",
      )

# ----------------------------------------------------------------------------
# Tab 3: what-if simulator (plain arithmetic, NOT machine learning)
# ----------------------------------------------------------------------------
with tab_what:
  st.subheader("What-if simulator")
  st.warning(
      "This simulator is **separate from the ML predictions**. It uses no model:"
      " it simply averages my real R1 and R2 with the future scores you type in,"
      " then applies the tier thresholds."
  )
  w1, w2, w3 = st.columns(3)
  s3 = w1.number_input("Possible Round 3", 0.0, 100.0, 80.0, 1.0, key="s3")
  s4 = w2.number_input("Possible Round 4", 0.0, 100.0, 80.0, 1.0, key="s4")
  s5 = w3.number_input("Possible Round 5", 0.0, 100.0, 80.0, 1.0, key="s5")

  scores = [ROUND_1, ROUND_2, s3, s4, s5]
  sim_avg = float(np.mean(scores))
  sim_tier = tier_from_average(sim_avg)
  m1, m2 = st.columns(2)
  m1.metric("Resulting final average", f"{sim_avg:.2f}")
  m2.metric("Resulting tier", sim_tier)

  need_high = (80 * 5 - ROUND_1 - ROUND_2) / 3
  need_avg = (60 * 5 - ROUND_1 - ROUND_2) / 3
  st.caption(
      f"To finish **High** (≥ 80) the average of Rounds 3–5 must be at least"
      f" **{need_high:.2f}**; to finish at least **Average** (≥ 60) it must be at"
      f" least **{max(need_avg, 0):.2f}**."
  )

  fig, ax = new_fig(8.5, 3.6)
  colors = [NEUTRAL, NEUTRAL, BLUE, BLUE, BLUE]
  bars = ax.bar(["R1 (actual)", "R2 (actual)", "R3 (what-if)", "R4 (what-if)",
                 "R5 (what-if)"], scores, 0.55, color=colors)
  for b, v in zip(bars, scores):
    ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center",
            fontsize=9, color=INK)
  ax.axhline(sim_avg, color=INK, linestyle="--", linewidth=1.2)
  # Label sits over the (shorter) R1 bar's empty space so it never hits a bar value.
  ax.text(-0.4, sim_avg + 2.5, f"Average {sim_avg:.1f}", ha="left", fontsize=8.5,
          color=INK)
  ax.set_ylim(0, 115)
  ax.set_ylabel("Score")
  style_axes(ax)
  fig.tight_layout()
  st.pyplot(fig)
  plt.close(fig)

# ----------------------------------------------------------------------------
# Tab 4: data + reliability
# ----------------------------------------------------------------------------
with tab_data:
  st.subheader("Data, features and approach")
  st.warning(
      "**Only two real scores exist (Round 1 and Round 2), which is far too little"
      " to train a reliable model.** The models are therefore trained on a clearly"
      " labelled **synthetic dataset**. Results on synthetic data do **not**"
      " guarantee real-world accuracy."
  )
  st.markdown(
      f"""
- **Data:** {len(data)} synthetic participants, each with five round scores on a 0–100 scale.
  Round 1 is drawn from a normal distribution; Round 2 adds a typical improvement and an
  occasional large jump; Rounds 3–5 are built from earlier rounds plus random noise
  (fixed random seed, so it is reproducible). The final average is the mean of the five rounds.
- **Features (inputs):** Round 1 and Round 2 only.
- **Targets (outputs):** Round 3, Round 4, Round 5 and the final average (regression), and the
  performance tier (classification: High ≥ 80, Average 60 to < 80, Low < 60).
- **Training / testing:** 80 % train and 20 % test (`random_state=42`; stratified by tier for
  classification). Models are fitted on the training rows only and every metric in this app is
  computed on the unseen test rows.
- **Avoiding leakage:** later rounds and the final average are never used as inputs, the split is
  made before fitting, and the test rows are not used for training.
- **Models:** Linear Regression and Random Forest Regressor (150 trees); Logistic Regression and
  Random Forest Classifier (150 trees).
- **Limitations:** the relationships between rounds were written by me when generating the data, so
  the models mostly recover my own assumptions. With just two input scores, predictions are
  indicative only. The what-if simulator is simple arithmetic, not a model.
"""
  )
  with st.expander("Preview the synthetic dataset"):
    st.dataframe(data.head(25), hide_index=True, width="stretch")
    st.caption(f"Tier counts: {data['performance_category'].value_counts().to_dict()}")
