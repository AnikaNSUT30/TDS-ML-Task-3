"""ML Score Prediction Challenge - Round 3 | The Debugging Society."""

import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             mean_absolute_error, mean_squared_error,
                             precision_recall_fscore_support, r2_score)
from sklearn.model_selection import train_test_split

# ===== [0] PERSONAL DETAILS (edit these) =====
STUDENT_NAME = "Anika Mittal"
ROUND_1, ROUND_2 = 50.0, 100.0
MY_ROUND_3_PREDICTION = 79.49

# ===== [1] CONSTANTS, COLOURS, THEME =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TARGETS = ["round_3", "round_4", "round_5", "final_average"]
TARGET_LABELS = ["Round 3", "Round 4", "Round 5", "Final average"]
TIERS = ["Low", "Average", "High"]
LR_NAME, RF_NAME = "Linear / Logistic", "Random Forest"
SURFACE, INK, MUTED, GRID = "#0D1524", "#E6EFFA", "#94A8C4", "#1C2B45"
BLUE, ORANGE, NEUTRAL = "#2B8CFF", "#F47230", "#6B7C96"
MODEL_COLORS = {LR_NAME: BLUE, RF_NAME: ORANGE}
HEAT = LinearSegmentedColormap.from_list("tds", ["#10223D", BLUE])

st.set_page_config(page_title="ML Score Prediction – Round 3 | The Debugging Society", layout="wide")
st.markdown("""
<style>
:root{--card:#0D1524;--ink:#F1F6FC;--muted:#94A8C4;--sky:#93C5FD;--accent:#60A5FA;
--line:rgba(147,197,253,.22);--amber:#F5A524;}
.stApp{background:#070B12;color:var(--ink);}
.block-container{max-width:1140px;padding:4rem 1rem 2.5rem;}
.hero{padding:26px 28px;border-radius:16px;border:1px solid var(--line);
background:linear-gradient(135deg,#0D1524,#14243F);box-shadow:0 8px 24px rgba(0,0,0,.3);}
.hero h1{margin:6px 0 0;padding:0;font-size:2.5rem;font-weight:800;line-height:1.12;
letter-spacing:-.02em;background:linear-gradient(90deg,#FFFFFF,#93C5FD 55%,#3B9BFF);
-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;}
.hero p{margin:10px 0 0;font-size:1.02rem;color:var(--muted);}
@media(max-width:640px){.hero h1{font-size:1.75rem;}.stats div{min-width:110px;}}
.eyebrow,.lbl{font-size:.72rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;
color:var(--sky);}
.stats{display:flex;flex-wrap:wrap;gap:12px;margin-top:20px;}
.stats div{min-width:140px;padding:10px 18px;border-radius:12px;background:rgba(147,197,253,.10);
border:1px solid rgba(147,197,253,.28);}
.stats b{display:block;font-size:1.7rem;font-weight:800;line-height:1.1;color:#fff;}
.stats span{font-size:.72rem;font-weight:600;letter-spacing:.06em;text-transform:uppercase;
color:var(--sky);}
.card{padding:14px 18px;border-radius:12px;background:var(--card);margin-bottom:14px;
border:1px solid var(--line);border-left:4px solid var(--accent);font-size:.92rem;
line-height:1.5;color:var(--ink);}
.card.warn{border-left-color:var(--amber);}
.big{font-size:2.5rem;font-weight:700;line-height:1.15;color:var(--ink);}
.note{margin-top:6px;font-size:.82rem;color:var(--muted);}
.summary{margin:6px 0 16px;padding:9px 14px;border-radius:0 10px 10px 0;font-size:.88rem;
line-height:1.5;color:#E2EEFC;background:rgba(147,197,253,.09);border-left:3px solid var(--accent);}
.summary b{margin-right:6px;font-size:.7rem;letter-spacing:.06em;text-transform:uppercase;
color:var(--sky);}
.sec{display:flex;align-items:center;gap:10px;margin:18px 0 10px;font-size:1.15rem;
font-weight:600;color:var(--ink);}
.sec::before{content:"";width:4px;height:1.1em;border-radius:2px;background:var(--accent);}
div[data-testid="stMetric"]{padding:10px 14px;border-radius:12px;background:var(--card);
border:1px solid var(--line);}
[data-testid="stMetricLabel"] *{color:var(--muted)!important;font-size:.78rem!important;}
[data-testid="stMetricValue"] *{color:var(--ink)!important;font-size:1.3rem!important;
font-weight:650!important;}
[data-testid="stHeader"]{background:transparent;}
[role="tablist"],div[data-baseweb="tab-list"]{justify-content:center;flex-wrap:wrap;gap:10px;
margin:8px 0 14px;border-bottom:none;}
[data-testid="stTab"],button[data-baseweb="tab"]{padding:9px 18px;border-radius:10px;
background:rgba(147,197,253,.08);border:1px solid rgba(147,197,253,.22);}
[data-testid="stTab"] p,button[data-baseweb="tab"] p{color:#C7DCFA;font-weight:600;}
[data-testid="stTab"][aria-selected="true"],button[data-baseweb="tab"][aria-selected="true"]{
border-color:var(--accent);background:rgba(147,197,253,.26);box-shadow:0 4px 14px rgba(96,165,250,.22);}
[data-testid="stTab"][aria-selected="true"] p,button[aria-selected="true"] p{color:#EFF6FF;}
.react-aria-SelectionIndicator,div[data-baseweb="tab-highlight"],
div[data-baseweb="tab-border"]{display:none;}
div[data-baseweb="input"],div[data-baseweb="base-input"],div[data-baseweb="input"] input{
background:#101C32!important;color:var(--ink)!important;}
</style>""", unsafe_allow_html=True)


# ===== [2] HELPERS (layout blocks, charts, scoring rule) =====
def heading(text):
  st.markdown(f'<div class="sec">{text}</div>', unsafe_allow_html=True)


def card(html, kind=""):
  st.markdown(f'<div class="card {kind}">{html}</div>', unsafe_allow_html=True)


def summary(text):
  st.markdown(f'<div class="summary"><b>Summary</b>{text}</div>', unsafe_allow_html=True)


def tier_from_average(avg):
  return "High" if avg >= 80 else "Average" if avg >= 60 else "Low"


def highlight(styler, best="min", subset=None):
  fn = styler.highlight_min if best == "min" else styler.highlight_max
  return fn(axis=0, subset=subset, props="background-color:#15345B;color:#F1F6FC;font-weight:600")


def new_fig(w, h, n=1):
  fig, axes = plt.subplots(1, n, figsize=(w, h))
  fig.patch.set_facecolor(SURFACE)
  for ax in np.atleast_1d(axes):
    ax.set_facecolor(SURFACE)
  return fig, axes


def style_axes(ax, grid="y", title=None):
  for side in ("top", "right"):
    ax.spines[side].set_visible(False)
  for side in ("left", "bottom"):
    ax.spines[side].set_color(GRID)
  ax.tick_params(colors=MUTED, labelsize=9)
  ax.grid(axis=grid, color=GRID, linewidth=0.8)
  ax.set_axisbelow(True)
  ax.xaxis.label.set_color(MUTED)
  ax.yaxis.label.set_color(MUTED)
  if title:
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=10)


def legend(ax, loc="upper left"):
  ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc=loc)


def show(fig):
  fig.tight_layout()
  st.pyplot(fig)
  plt.close(fig)


def label_bar(ax, bar, text, size=8.5):
  ax.annotate(text, (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 3),
              textcoords="offset points", ha="center", fontsize=size, color=INK)


def grouped_bars(ax, table, cols, labels, fmt="{:.2f}", top=None):
  """Two-model grouped bars with value labels; headroom keeps the legend clear."""
  xs, w = np.arange(len(cols)), 0.36
  for i, (name, label) in enumerate(zip(table.index, labels)):
    vals = [table.loc[name, c] for c in cols]
    bars = ax.bar(xs + (i - 0.5) * (w + 0.03), vals, w, color=MODEL_COLORS[name], label=label)
    for b, v in zip(bars, vals):
      label_bar(ax, b, fmt.format(v))
  ax.set_xticks(xs)
  ax.set_xticklabels(cols)
  ax.set_ylim(0, top or table[cols].to_numpy().max() * 1.45)


# ===== [3] MODELS, DATA & TEST-SET EVALUATION =====
@st.cache_resource
def load_models():
  files = {"lr_reg": "linear_regressor", "rf_reg": "rf_regressor",
           "lr_clf": "logistic_classifier", "rf_clf": "rf_classifier"}
  return {k: joblib.load(os.path.join(BASE_DIR, f"{v}.joblib")) for k, v in files.items()}


@st.cache_data
def load_data():
  return pd.read_csv(os.path.join(BASE_DIR, "synthetic_scores.csv"))


@st.cache_data
def evaluate():
  """Re-creates the notebook's test splits (random_state=42) and scores the saved models."""
  m, df = load_models(), load_data()
  X = df[["round_1", "round_2"]]
  _, X_te, _, y_te = train_test_split(X, df[TARGETS], test_size=0.2, random_state=42)
  reg, per_target, preds = {}, {}, {}
  for name, key in ((LR_NAME, "lr_reg"), (RF_NAME, "rf_reg")):
    p = preds[name] = m[key].predict(X_te)
    mse = mean_squared_error(y_te, p)
    reg[name] = {"MAE": mean_absolute_error(y_te, p), "MSE": mse, "RMSE": float(np.sqrt(mse)),
                 "R²": r2_score(y_te, p)}
    per_target[name] = pd.DataFrame(
        {"MAE": mean_absolute_error(y_te, p, multioutput="raw_values"),
         "R²": r2_score(y_te, p, multioutput="raw_values")}, index=TARGET_LABELS)

  yc = df["performance_category"]
  _, Xc_te, _, yc_te = train_test_split(X, yc, test_size=0.2, random_state=42, stratify=yc)
  clf, cms, reports = {}, {}, {}
  for name, key in ((LR_NAME, "lr_clf"), (RF_NAME, "rf_clf")):
    p = m[key].predict(Xc_te)
    prec, rec, f1, _ = precision_recall_fscore_support(yc_te, p, average="weighted", zero_division=0)
    clf[name] = {"Accuracy": accuracy_score(yc_te, p), "Precision": prec, "Recall": rec,
                 "F1-score": f1}
    cms[name] = confusion_matrix(yc_te, p, labels=TIERS)
    rep = classification_report(yc_te, p, labels=TIERS, output_dict=True, zero_division=0)
    reports[name] = pd.DataFrame(rep).T.loc[TIERS + ["macro avg", "weighted avg"]]
  return {"reg": pd.DataFrame(reg).T, "clf": pd.DataFrame(clf).T,
          "per_target": pd.concat(per_target, axis=1), "actual_final": y_te["final_average"].to_numpy(),
          "pred_final": {k: v[:, 3] for k, v in preds.items()}, "cms": cms, "reports": reports,
          "n_test": len(X_te), "n_train": len(df) - len(X_te)}


try:
  models, data, ev = load_models(), load_data(), evaluate()
except FileNotFoundError as exc:
  st.error(f"Missing file: {exc}. Keep the .joblib files and synthetic_scores.csv next to the app.")
  st.stop()


def predict_table(r1, r2):
  """Predicted R3-R5, final average and tier from both model families."""
  X, rows = pd.DataFrame({"round_1": [r1], "round_2": [r2]}), []
  for name, reg_key, clf_key in ((LR_NAME, "lr_reg", "lr_clf"), (RF_NAME, "rf_reg", "rf_clf")):
    o = models[reg_key].predict(X)[0]
    rows.append({"Model": name, **{lab: round(float(v), 2) for lab, v in zip(TARGET_LABELS, o)},
                 "Tier (classifier)": models[clf_key].predict(X)[0],
                 "Tier (from predicted avg)": tier_from_average(float(o[3]))})
  return pd.DataFrame(rows)


# ===== [4] HEADER, KPI STRIP & TABS =====
HERO = f"""<div class="hero"><div class="eyebrow">The Debugging Society · ML-Task-3</div>
<h1>ML Score Prediction · Round 3</h1>
<p>Two real scores in. A forecast for Rounds 3–5, your final average and your tier out.</p>
<div class="stats"><div><b>2</b><span>Real input rounds</span></div><div><b>4</b><span>Trained models</span></div>
<div><b>{len(data)}</b><span>Synthetic training rows</span></div><div><b>5</b><span>Interactive views</span></div></div></div>"""
logos = [os.path.join(BASE_DIR, n) for n in ("logo.jpg", "logo.png", "banner.jpg", "banner.png")]
logo_path = next((p for p in logos if os.path.exists(p)), None)
if logo_path:
  logo_col, head_col = st.columns([0.1, 0.9], vertical_alignment="center")
  logo_col.image(logo_path, width=72)
else:
  head_col = st.container()
head_col.markdown(HERO, unsafe_allow_html=True)
st.divider()
k = st.columns(4)
k[0].metric("Participant", STUDENT_NAME)
k[1].metric("Round 1", f"{ROUND_1:.0f}")
k[2].metric("Round 2", f"{ROUND_2:.0f}")
k[3].metric("Current average (R1 & R2)", f"{(ROUND_1 + ROUND_2) / 2:.1f}")
tab_pred, tab_cmp, tab_what, tab_arb, tab_data = st.tabs(
    ["Predictions", "Model Comparison", "Score Scenarios", "Custom Values", "About the Data"])

# ===== [5] TAB 1: PREDICTIONS =====
with tab_pred:
  mine = predict_table(ROUND_1, ROUND_2)
  lr3, rf3 = mine["Round 3"]
  left, right = st.columns([1, 2.3])
  with left:
    heading("My Round 3 prediction")
    card(f'<div class="lbl">Submitted prediction</div><div class="big">{MY_ROUND_3_PREDICTION:.2f}</div>'
         f'<div class="note">vs Linear {MY_ROUND_3_PREDICTION - lr3:+.2f} · '
         f'vs Random Forest {MY_ROUND_3_PREDICTION - rf3:+.2f}</div>')
  with right:
    heading("Model forecasts, final average and tier")
    st.dataframe(mine, hide_index=True, width="stretch")
    st.caption("The tier is predicted two ways: directly by the classifier, and by applying the "
               "80 / 60 thresholds to the regression's final average. They can differ near a boundary.")

  heading("Score trend")
  fig, ax = new_fig(9, 3.8)
  for y, text in ((80, "High ≥ 80"), (60, "Average ≥ 60")):
    ax.axhline(y, color=GRID, linestyle="--", linewidth=1)
    ax.text(0.4, y + 0.8, text, color=MUTED, fontsize=8)
  mk = dict(markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.5)
  ax.plot([1, 2], [ROUND_1, ROUND_2], color=INK, linewidth=2, marker="o", label="Actual (R1, R2)", zorder=4, **mk)
  for (_, row), marker in zip(mine.iterrows(), ("s", "^")):
    ys = [ROUND_2, row["Round 3"], row["Round 4"], row["Round 5"]]
    ax.plot([2, 3, 4, 5], ys, color=MODEL_COLORS[row["Model"]], linewidth=2, linestyle="--",
            marker=marker, label=f"{row['Model']} (predicted)", zorder=3, **mk)
  ax.scatter([3], [MY_ROUND_3_PREDICTION], marker="*", s=260, facecolor="none", edgecolor=INK,
             linewidth=1.4, zorder=5, label="My R3 prediction")
  ax.set_xticks(range(1, 6))
  ax.set_xticklabels([f"Round {i}" for i in range(1, 6)])
  ax.set(xlim=(0.35, 5.3), ylim=(40, 105), ylabel="Score")
  style_axes(ax)
  legend(ax, "lower right")
  show(fig)
  summary("Solid line = my real scores. Dashed lines = each model's forecast from Round 2 onward. "
       "The star marks my own Round 3 pick.")

# ===== [6] TAB 2: MODEL COMPARISON =====
with tab_cmp:
  st.caption(f"Metrics use a held-out test set of {ev['n_test']} synthetic rows (models trained on "
             f"{ev['n_train']}). They describe fit to synthetic data only, not real-world accuracy.")
  reg, clf = ev["reg"], ev["clf"]
  heading("Regression models")
  st.dataframe(highlight(highlight(reg.style.format("{:.3f}"), "min", ["MAE", "MSE", "RMSE"]),
                         "max", ["R²"]), width="stretch")
  fig, (a1, a2) = new_fig(10, 3.5, n=2)
  names = ["Linear Regression", "Random Forest"]
  grouped_bars(a1, reg, ["MAE", "RMSE"], names)
  style_axes(a1, title="Prediction error (lower is better)")
  legend(a1)
  grouped_bars(a2, reg, ["R²"], names, "{:.3f}", top=1.2)
  a2.set_yticks(np.linspace(0, 1, 5))
  a2.set_xlim(-1.1, 1.1)
  style_axes(a2, title="Variance explained, R² (higher is better)")
  show(fig)

  s1, s2 = st.columns([1.35, 1])
  with s1:
    fig, ax = new_fig(6.4, 4)
    lo = min(ev["actual_final"].min(), *(v.min() for v in ev["pred_final"].values()))
    hi = max(ev["actual_final"].max(), *(v.max() for v in ev["pred_final"].values()))
    ax.plot([lo, hi], [lo, hi], color=MUTED, linestyle="--", linewidth=1.2, label="Perfect (y = x)")
    for name, marker in ((LR_NAME, "o"), (RF_NAME, "^")):
      ax.scatter(ev["actual_final"], ev["pred_final"][name], s=32, alpha=0.75, marker=marker,
                 color=MODEL_COLORS[name], edgecolor=SURFACE, linewidth=0.5, label=name)
    ax.set(xlabel="Actual final average (test set)", ylabel="Predicted final average")
    style_axes(ax, "both", "Actual vs predicted final average")
    legend(ax)
    show(fig)
  with s2:
    st.markdown("**Per-target metrics**")
    st.dataframe(ev["per_target"].style.format("{:.3f}"), width="stretch")
    summary("Points hugging the dashed diagonal mean predictions track the true final average.")

  st.divider()
  heading("Classification models")
  st.dataframe(highlight(clf.style.format("{:.3f}"), "max"), width="stretch")
  c1, c2 = st.columns([1, 1.3])
  with c1:
    fig, ax = new_fig(5, 3.8)
    grouped_bars(ax, clf, list(clf.columns), ["Logistic Regression", "Random Forest"], top=1.35)
    ax.set_yticks(np.linspace(0, 1, 5))
    style_axes(ax, title="Weighted metrics (higher is better)")
    legend(ax)
    show(fig)
  with c2:
    fig, axes = new_fig(6.4, 3.8, n=2)
    for ax, name, title in zip(axes, (LR_NAME, RF_NAME), ("Logistic Regression", "Random Forest")):
      cm = ev["cms"][name]
      ax.imshow(cm, cmap=HEAT, vmin=0, vmax=max(int(cm.max()), 1))
      ax.set_xticks(range(3))
      ax.set_yticks(range(3))
      ax.set_xticklabels(TIERS)
      ax.set_yticklabels(TIERS if ax is axes[0] else [])
      for i, j in np.ndindex(3, 3):
        ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=12, color="white")
      ax.set_xlabel("Predicted tier", color=MUTED)
      ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=10)
      ax.tick_params(colors=MUTED, labelsize=9, length=0)
      for s in ax.spines.values():
        s.set_visible(False)
    axes[0].set_ylabel("Actual tier", color=MUTED)
    show(fig)
  summary("Diagonal cells are correct tiers; off-diagonal cells are mix-ups, mostly between "
       "neighbouring tiers near the score cut-offs.")
  with st.expander("Per-tier precision / recall / F1"):
    fmt = {"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}", "support": "{:.0f}"}
    for col, name, title in zip(st.columns(2), (LR_NAME, RF_NAME), ("Logistic Regression", "Random Forest")):
      col.markdown(f"**{title}**")
      col.dataframe(ev["reports"][name].style.format(fmt), width="stretch")

# ===== [7] TAB 3: SCORE SCENARIOS (plain arithmetic, not machine learning) =====
with tab_what:
  heading("Score scenarios")
  card("<b>Separate from the ML predictions.</b> No model is used here: your possible scores are "
       "averaged with my real Round 1 and Round 2, then the tier thresholds are applied.", "warn")
  cols = st.columns(3)
  future = [cols[i].number_input(f"Possible Round {i + 3}", 0.0, 100.0, 80.0, 1.0, key=f"whatif_{i}")
            for i in range(3)]
  scores = [ROUND_1, ROUND_2, *future]
  sim_avg = float(np.mean(scores))
  m = st.columns(3)
  m[0].metric("Resulting final average", f"{sim_avg:.2f}")
  m[1].metric("Resulting tier", tier_from_average(sim_avg))
  m[2].metric("R3–R5 average needed for High", f"{(400 - ROUND_1 - ROUND_2) / 3:.2f}")

  fig, ax = new_fig(9, 3.4)
  labels = ["R1 (actual)", "R2 (actual)", "R3 (scenario)", "R4 (scenario)", "R5 (scenario)"]
  for b, v in zip(ax.bar(labels, scores, 0.55, color=[NEUTRAL, NEUTRAL, BLUE, BLUE, BLUE]), scores):
    label_bar(ax, b, f"{v:.0f}", 9)
  ax.axhline(sim_avg, color=INK, linestyle="--", linewidth=1.2)
  ax.text(-0.4, sim_avg + 2.5, f"Average {sim_avg:.1f}", fontsize=8.5, color=INK)
  ax.set(ylim=(0, 115), ylabel="Score")
  style_axes(ax)
  show(fig)

# ===== [8] TAB 4: CUSTOM VALUES (try any Round 1 / Round 2 pair on the models) =====
with tab_arb:
  heading("Custom values explorer")
  card("Type <b>any</b> Round 1 and Round 2 scores to see how the trained models respond. They were "
       "trained on scores between 0 and 100, so values outside that range are extrapolations.")
  a = st.columns(2)
  r1 = a[0].number_input("Round 1 value", -100.0, 200.0, 65.0, 1.0, key="arb_r1")
  r2 = a[1].number_input("Round 2 value", -100.0, 200.0, 85.0, 1.0, key="arb_r2")
  if 0 <= r1 <= 100 and 0 <= r2 <= 100:
    st.caption("Both values are inside the 0–100 training range.")
  else:
    card("<b>Outside the 0–100 training range.</b> Treat these predictions with caution: Linear "
         "Regression keeps following its straight line, while Random Forest stays within the "
         "values it saw in training.", "warn")
  st.dataframe(predict_table(r1, r2), hide_index=True, width="stretch")

  # Sweep Round 2 (Round 1 fixed) so the shape of each model is visible.
  sweep = np.linspace(min(0, r2) - 10, max(100, r2) + 10, 121)
  fig, ax = new_fig(9, 3.6)
  ax.axhspan(0, 60, color="#10223D", alpha=0.5, zorder=0)
  for name, key in ((LR_NAME, "lr_reg"), (RF_NAME, "rf_reg")):
    ax.plot(sweep, models[key].predict(pd.DataFrame({"round_1": r1, "round_2": sweep}))[:, 3],
            color=MODEL_COLORS[name], linewidth=2, label=name)
    here = models[key].predict(pd.DataFrame({"round_1": [r1], "round_2": [r2]}))[0, 3]
    ax.scatter([r2], [here], s=70, color=MODEL_COLORS[name], edgecolor=INK, linewidth=1.4, zorder=5)
  ax.axvline(r2, color=MUTED, linestyle=":", linewidth=1)
  ax.axvspan(sweep.min(), 0, color="#F5A524", alpha=0.07)
  ax.axvspan(100, sweep.max(), color="#F5A524", alpha=0.07)
  ax.set(xlim=(sweep.min(), sweep.max()), xlabel=f"Round 2 score (Round 1 fixed at {r1:g})",
         ylabel="Predicted final average")
  style_axes(ax, "both", "How the predicted final average responds to Round 2")
  legend(ax, "lower right")
  show(fig)
  summary("Each line is a model's predicted final average as Round 2 varies; the dotted line and dots "
       "mark your chosen value. Amber bands are outside the training range and the darker area is "
       "below the Average cut-off (60).")

# ===== [9] TAB 5: ABOUT THE DATA =====
with tab_data:
  heading("Data, features and approach")
  card("<b>Only two real scores exist (Round 1 and Round 2), which is far too little to train a "
       "reliable model.</b> Models are trained on a clearly labelled <b>synthetic dataset</b>, so "
       "test metrics do <b>not</b> guarantee real-world accuracy.", "warn")
  c1, c2 = st.columns(2)
  with c1:
    card(f"<div class='lbl'>Dataset</div>{len(data)} synthetic rows on a 0–100 scale, generated with "
         "a fixed random seed so results are reproducible.<br><br><div class='lbl'>Features &amp; "
         "targets</div>Inputs: Round 1 and Round 2. Outputs: Rounds 3–5 and final average "
         "(regression), and tier (classification).")
  with c2:
    card("<div class='lbl'>Train / test split</div>80% train, 20% test (<code>random_state=42</code>, "
         "stratified for classification). Later rounds are never used as inputs, so there is no "
         "target leakage.<br><br><div class='lbl'>Models</div>Linear Regression and Random Forest "
         "Regressor; Logistic Regression and Random Forest Classifier (150 trees each).")
  card("<div class='lbl'>Tier rules</div><b>High</b>: average ≥ 80 · <b>Average</b>: 60 to below 80 · "
       "<b>Low</b>: below 60. The relationships between rounds were defined when the synthetic data "
       "was generated, so the models mostly recover those assumptions.")
  with st.expander("Preview the synthetic dataset"):
    st.dataframe(data.head(25), hide_index=True, width="stretch")
    st.caption(f"Tier counts: {data['performance_category'].value_counts().to_dict()}")
