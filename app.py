import os
import time
import warnings
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# --- Constants (matching Scripts/stress_common.py) ---
FEATURES = [
    "ECG_Mean", "ECG_Std", "ECG_Max", "ECG_Min",
    "EDA_Mean", "EDA_Std", "EDA_Max", "EDA_Min",
]
N_CAL = 12  # 12 five-second windows = 60 seconds of rest
SEED = 42
DEFAULT_CSV = "rawdata/WESAD_ML_Ready_Features.csv"
S7_MODEL_DIR = "models/demo_holdout_S7"
FULL_MODEL_DIR = "models"

st.set_page_config(
    page_title="WESAD Wearable Stress Monitor (F26-02)",
    page_icon="🫀",
    layout="wide",
)


@st.cache_data
def load_wesad_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["y"] = (df["State"] == "Stressed").astype(int)
    return df


def compute_baseline_mean(sub_df: pd.DataFrame, n: int = N_CAL) -> np.ndarray:
    if "State" in sub_df.columns and (sub_df["State"] == "Relaxed").sum() >= n:
        rest = sub_df[sub_df["State"] == "Relaxed"][FEATURES]
        return rest.iloc[:n].values.mean(axis=0)
    # Fallback for unlabeled uploaded CSV: assume first 60s are resting baseline
    return sub_df[FEATURES].iloc[:n].values.mean(axis=0)


@st.cache_resource
def load_s7_models():
    rf_pop = joblib.load(os.path.join(S7_MODEL_DIR, "rf_uncalibrated.pkl"))
    rf_cal = joblib.load(os.path.join(S7_MODEL_DIR, "rf_calibrated_60s.pkl"))
    return rf_pop, rf_cal


@st.cache_resource
def load_full_models():
    rf_pop = joblib.load(os.path.join(FULL_MODEL_DIR, "rf_uncalibrated.pkl"))
    rf_cal = joblib.load(os.path.join(FULL_MODEL_DIR, "rf_calibrated_60s.pkl"))
    return rf_pop, rf_cal


@st.cache_resource
def train_holdout_models(df: pd.DataFrame, holdout_subject: str):
    """Train strictly unseen LOSO Random Forest models excluding holdout_subject."""
    train_df = df[df["Subject"] != holdout_subject]
    X_tr = train_df[FEATURES].values
    y_tr = train_df["y"].values

    rf_pop = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=100, max_depth=10, min_samples_split=4,
            random_state=SEED, n_jobs=-1
        )),
    ])
    rf_pop.fit(X_tr, y_tr)

    parts_x, parts_y = [], []
    for _, g in train_df.groupby("Subject", sort=False):
        parts_x.append(g[FEATURES].values - compute_baseline_mean(g, N_CAL))
        parts_y.append(g["y"].values)
    X_tr_cal = np.vstack(parts_x)
    y_tr_cal = np.concatenate(parts_y)

    rf_cal = RandomForestClassifier(
        n_estimators=100, max_depth=10, min_samples_split=4,
        random_state=SEED, n_jobs=-1
    )
    rf_cal.fit(X_tr_cal, y_tr_cal)
    return rf_pop, rf_cal


def plot_timeline(sub_df, p_pop, p_cal, threshold, calibrated, upto_idx, compare_mode):
    t = np.arange(upto_idx) * 5 / 60.0
    has_labels = "y" in sub_df.columns
    y_vals = sub_df["y"].values[:upto_idx] if has_labels else None

    if compare_mode:
        fig, axes = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True)
        configs = [
            (axes[0], p_pop[:upto_idx], "Population Model (No Calibration)", False),
            (axes[1], p_cal[:upto_idx], "Calibrated Model (First 60s Resting Mean Subtracted)", True),
        ]
    else:
        fig, ax = plt.subplots(1, 1, figsize=(11, 3.2))
        probs = p_cal[:upto_idx] if calibrated else p_pop[:upto_idx]
        title = (
            "Calibrated Model (First 60s Resting Mean Subtracted)"
            if calibrated else "Population Model (No Calibration)"
        )
        configs = [(ax, probs, title, calibrated)]

    for ax, probs, title, show_cal_band in configs:
        if has_labels:
            ax.fill_between(
                t, 0, 1, where=(y_vals == 1), color="#DD8452", alpha=0.25,
                step="post", label="True State: Stressed"
            )
        if show_cal_band:
            ax.axvspan(0, min(N_CAL * 5 / 60.0, t[-1] if len(t) else 1.0),
                       color="green", alpha=0.15, label="60s Calibration Window")
        ax.plot(t, probs, color="#2b5c8f", lw=1.4, label="Predicted P(Stress)")
        ax.axhline(threshold, color="black", ls=":", lw=1.0, label=f"Threshold ({threshold:.2f})")
        ax.set_ylabel("P(Stress)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    configs[0][0].legend(loc="upper left", fontsize=8.5, ncol=3)
    configs[-1][0].set_xlabel("Minutes Since Start of Recording")
    plt.tight_layout()
    return fig


# --- Header ---
st.title("Wearable Biosignal Cognitive Stress Monitor")
st.caption("Group F26-02 | WESAD Chest ECG + EDA (700 Hz → 5s Windows) | Track A")

# --- Sidebar Controls ---
st.sidebar.header("Monitor Controls")
source_mode = st.sidebar.radio(
    "Input Source",
    ["WESAD Held-Out Subject", "Upload Feature CSV"],
)

sub_df = None
model_note = ""

if source_mode == "WESAD Held-Out Subject":
    if not os.path.exists(DEFAULT_CSV):
        st.error(f"Could not find `{DEFAULT_CSV}`. Run this app from your repository root.")
        st.stop()
    df_all = load_wesad_csv(DEFAULT_CSV)
    subjects = sorted(df_all["Subject"].unique(), key=lambda s: int(s[1:]))
    default_idx = subjects.index("S7") if "S7" in subjects else 0
    selected_subject = st.sidebar.selectbox("Select Unseen Subject", subjects, index=default_idx)
    sub_df = df_all[df_all["Subject"] == selected_subject].reset_index(drop=True)

    if selected_subject == "S7" and os.path.exists(os.path.join(S7_MODEL_DIR, "rf_uncalibrated.pkl")):
        rf_pop, rf_cal = load_s7_models()
        model_note = "Using pre-saved unseen holdout models (`models/demo_holdout_S7/`)."
    else:
        rf_pop, rf_cal = train_holdout_models(df_all, selected_subject)
        model_note = f"Trained leak-free LOSO holdout Random Forest excluding `{selected_subject}`."
else:
    uploaded = st.sidebar.file_uploader("Upload 5s-window CSV (8 ECG/EDA columns)", type=["csv"])
    if uploaded is None:
        st.info(f"Upload a CSV containing these 8 columns: `{', '.join(FEATURES)}` (optional `State` column).")
        st.stop()
    sub_df = pd.read_csv(uploaded)
    missing = [c for c in FEATURES if c not in sub_df.columns]
    if missing:
        st.error(f"Missing required columns: {missing}")
        st.stop()
    if "State" in sub_df.columns:
        sub_df["y"] = (sub_df["State"] == "Stressed").astype(int)
    rf_pop, rf_cal = load_full_models()
    model_note = "Using saved full-cohort models (`models/rf_uncalibrated.pkl` & `rf_calibrated_60s.pkl`)."

use_calibration = st.sidebar.toggle("Enable 60-Second Calibration", value=True)
compare_mode = st.sidebar.toggle("Compare Uncalibrated vs. Calibrated", value=True)
threshold = st.sidebar.slider("Decision Threshold", 0.10, 0.90, 0.50, 0.05)

st.sidebar.divider()
simulate_btn = st.sidebar.button("▶ Simulate Live Stream", use_container_width=True)

# --- Inference ---
X = sub_df[FEATURES].values
base = compute_baseline_mean(sub_df, N_CAL)
p_pop = rf_pop.predict_proba(X)[:, 1]
p_cal = rf_cal.predict_proba(X - base)[:, 1]
active_p = p_cal if use_calibration else p_pop

total_windows = len(sub_df)
window_idx = st.sidebar.slider(
    "Playback Position (Window #)",
    min_value=min(N_CAL + 1, total_windows),
    max_value=total_windows,
    value=total_windows,
)

st.info(model_note)

# --- Dynamic Placeholders (for smooth playback) ---
kpi_container = st.empty()
chart_container = st.empty()
details_container = st.empty()


def render_frame(upto: int):
    curr_p = active_p[upto - 1]
    curr_state = "STRESSED" if curr_p >= threshold else "RELAXED"
    keep = np.arange(upto) >= N_CAL

    with kpi_container.container():
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Current Predicted State", curr_state)
        c2.metric("Current P(Stress)", f"{curr_p:.3f}")

        if "y" in sub_df.columns and keep.sum() > 0:
            y_eval = sub_df["y"].values[:upto][keep]
            pred_pop = (p_pop[:upto][keep] >= threshold).astype(int)
            pred_cal = (p_cal[:upto][keep] >= threshold).astype(int)
            acc_pop = accuracy_score(y_eval, pred_pop)
            acc_cal = accuracy_score(y_eval, pred_cal)
            active_acc = acc_cal if use_calibration else acc_pop
            delta_str = f"{(acc_cal - acc_pop) * 100:+.1f}% vs uncal" if use_calibration else None

            pred_active = pred_cal if use_calibration else pred_pop
            tn, fp, fn, tp = confusion_matrix(y_eval, pred_active, labels=[0, 1]).ravel()

            c3.metric("Scored Accuracy", f"{active_acc * 100:.1f}%", delta=delta_str)
            c4.metric("False Alarms (FP) / Missed (FN)", f"{fp} / {fn}")
        else:
            pct_stressed = (active_p[:upto] >= threshold).mean() * 100
            c3.metric("% Time Stressed", f"{pct_stressed:.1f}%")
            c4.metric("Windows Processed", f"{upto} / {total_windows}")

    fig = plot_timeline(sub_df, p_pop, p_cal, threshold, use_calibration, upto, compare_mode)
    chart_container.pyplot(fig, clear_figure=True)
    plt.close(fig)


if simulate_btn:
    step = max(1, total_windows // 45)
    for idx in range(min(N_CAL + 1, total_windows), total_windows + 1, step):
        render_frame(idx)
        time.sleep(0.06)
    render_frame(total_windows)
else:
    render_frame(window_idx)

# --- Summary Table & Telemetry ---
with details_container.container():
    if "y" in sub_df.columns and total_windows > N_CAL:
        keep = np.arange(total_windows) >= N_CAL
        y_true = sub_df["y"].values[keep]
        rows = []
        for label, probs in [
            ("Population Model (No Calibration)", p_pop[keep]),
            ("Calibrated Model (60s Rest Mean)", p_cal[keep]),
        ]:
            preds = (probs >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
            auc = roc_auc_score(y_true, probs) if len(np.unique(y_true)) > 1 else np.nan
            rows.append({
                "Model": label,
                "Accuracy (%)": round(accuracy_score(y_true, preds) * 100, 2),
                "ROC-AUC": round(auc, 3),
                "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
            })
        st.subheader("Full-Session Evaluation Summary (Excluding First 60s Calibration)")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with st.expander("Inspect Raw 5-Second Feature Windows"):
        st.dataframe(sub_df.head(25), use_container_width=True)