"""Demo: stress prediction for a person the model has never seen, with and without 60 s calibration.

Usage (from the repository root, after running train_and_save_models.py):
    python Scripts/demo_predict.py                     # defaults to subject S7
    python Scripts/demo_predict.py --subject S7 --csv rawdata/WESAD_ML_Ready_Features.csv

The demo models in models/demo_holdout_S7 were trained WITHOUT S7, so S7 is an unseen person.
Other subjects are only accurate to show if you retrain with that subject held out
(edit demo_dir in train_and_save_models.py).

What it prints and saves:
  * accuracy of the population model (no calibration) versus the calibrated model
  * the confusion counts for both
  * demo_output/demo_<subject>.png : stress probability over time, both models, true state shaded
"""
import argparse
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

from stress_common import FEATURES, N_CAL, baseline_mean, load_data

ap = argparse.ArgumentParser()
ap.add_argument("--subject", default="S7")
ap.add_argument("--csv", default="rawdata/WESAD_ML_Ready_Features.csv")
ap.add_argument("--models", default="models/demo_holdout_S7")
ap.add_argument("--out", default="demo_output")
a = ap.parse_args()

d = load_data(a.csv)
sub = d[d["Subject"] == a.subject].reset_index(drop=True)
if sub.empty:
    raise SystemExit(f"Subject {a.subject} not found in {a.csv}")

rf_pop = joblib.load(f"{a.models}/rf_uncalibrated.pkl")
rf_cal = joblib.load(f"{a.models}/rf_calibrated_60s.pkl")

# Step 1: the user rests for 60 s -> the first N_CAL relaxed windows give their personal baseline.
base = baseline_mean(sub)
# Step 2: every later window is shifted by that baseline before the calibrated model sees it.
X = sub[FEATURES].values
p_pop = rf_pop.predict_proba(X)[:, 1]
p_cal = rf_cal.predict_proba(X - base)[:, 1]

keep = np.arange(len(sub)) >= N_CAL      # score only windows not used for calibration
y = sub["y"].values[keep]
print(f"Subject {a.subject}: {keep.sum()} scored windows "
      f"({int((y == 0).sum())} Relaxed, {int((y == 1).sum())} Stressed); first {N_CAL} windows used for calibration\n")
for name, p in [("Population model (no calibration)", p_pop[keep]), ("Calibrated model (60 s rest)", p_cal[keep])]:
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    print(f"{name:36s} accuracy {accuracy_score(y, pred):6.1%}  AUC {roc_auc_score(y, p):.3f}  "
          f"[TN={tn} FP={fp} FN={fn} TP={tp}]")

os.makedirs(a.out, exist_ok=True)
t = np.arange(len(sub)) * 5 / 60.0
fig, ax = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
for axis, p, title in [(ax[0], p_pop, "Population model, no calibration"),
                       (ax[1], p_cal, f"Calibrated model (first {N_CAL * 5} s of rest)")]:
    axis.fill_between(t, 0, 1, where=sub["y"].values == 1, color="#DD8452", alpha=0.25, step="post",
                      label="True state: Stressed")
    axis.plot(t, p, color="#2b5c8f", lw=1.2, label="Predicted P(stress)")
    axis.axhline(0.5, color="k", ls=":", lw=0.8)
    axis.set_ylabel("P(stress)")
    axis.set_title(title, fontsize=11)
    axis.set_ylim(-0.02, 1.02)
ax[0].legend(loc="center left")
ax[1].axvspan(0, N_CAL * 5 / 60.0, color="green", alpha=0.15)
ax[1].set_xlabel("Minutes since start of recording (green = calibration period)")
fig.suptitle(f"Subject {a.subject} (unseen during training)", fontweight="bold")
plt.tight_layout()
path = f"{a.out}/demo_{a.subject}.png"
plt.savefig(path, dpi=200)
print("\nSaved", path)
