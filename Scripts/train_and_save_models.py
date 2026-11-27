"""Train the final models and save them to disk.

Usage (from the repository root):
    python Scripts/train_and_save_models.py rawdata/WESAD_ML_Ready_Features.csv models

Saved files (in the output folder):
    rf_uncalibrated.pkl        StandardScaler + RandomForest, trained on all 15 subjects
    lr_uncalibrated.pkl        StandardScaler + LogisticRegression, trained on all 15 subjects
    cnn_uncalibrated.pt        1D-CNN weights + the scaler statistics it needs (PyTorch)
    rf_calibrated_60s.pkl      RandomForest trained on per-subject 60 s resting-mean-centred data
    demo_holdout_S7/           the same RF models trained WITHOUT subject S7, for an honest demo

These are the deployment/demo models. The accuracy numbers in the report come from
leave-one-subject-out evaluation (Phase4_Evaluation / phase 5 script), not from these files.
"""
import json
import os
import sys

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stress_common import FEATURES, SEED, N_CAL, centre_by_subject, load_data, train_cnn

csv_path = sys.argv[1] if len(sys.argv) > 1 else "rawdata/WESAD_ML_Ready_Features.csv"
out_dir = sys.argv[2] if len(sys.argv) > 2 else "models"
os.makedirs(out_dir, exist_ok=True)
np.random.seed(SEED)
torch.manual_seed(SEED)


def make_rf():
    return RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=4,
                                  random_state=SEED, n_jobs=-1)


def fit_rf_pipeline(df):
    return make_pipeline(StandardScaler(), make_rf()).fit(df[FEATURES].values, df["y"].values)


def fit_calibrated_rf(df):
    X, y = centre_by_subject(df)
    return make_rf().fit(X, y)


d = load_data(csv_path)
print(f"Loaded {len(d)} windows, {d['Subject'].nunique()} subjects")

# ---- deployment models: all 15 subjects ----
joblib.dump(fit_rf_pipeline(d), f"{out_dir}/rf_uncalibrated.pkl")
joblib.dump(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            .fit(d[FEATURES].values, d["y"].values), f"{out_dir}/lr_uncalibrated.pkl")
joblib.dump(fit_calibrated_rf(d), f"{out_dir}/rf_calibrated_60s.pkl")

sc = StandardScaler().fit(d[FEATURES].values)
net = train_cnn(sc.transform(d[FEATURES].values), d["y"].values)
torch.save({"state_dict": net.state_dict(), "scaler_mean": sc.mean_, "scaler_scale": sc.scale_,
            "features": FEATURES}, f"{out_dir}/cnn_uncalibrated.pt")

# ---- demo models: trained without S7 so the demo is on an unseen person ----
demo_dir = f"{out_dir}/demo_holdout_S7"
os.makedirs(demo_dir, exist_ok=True)
train = d[d["Subject"] != "S7"]
joblib.dump(fit_rf_pipeline(train), f"{demo_dir}/rf_uncalibrated.pkl")
joblib.dump(fit_calibrated_rf(train), f"{demo_dir}/rf_calibrated_60s.pkl")

with open(f"{out_dir}/model_info.json", "w") as f:
    json.dump({"features": FEATURES, "calibration_windows": N_CAL, "seed": SEED,
               "training_windows_all": int(len(d)), "training_windows_demo": int(len(train)),
               "note": "Pickles require the scikit-learn version in requirements.txt."}, f, indent=2)
print("Saved models to", out_dir)
