"""Shared helpers for the WESAD stress classifier (Group F26-02).

Imported by train_and_save_models.py, demo_predict.py and cnn_seed_study.py.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

SEED = 42
N_CAL = 12  # 12 five-second windows = 60 s of resting baseline
FEATURES = ["ECG_Mean", "ECG_Std", "ECG_Max", "ECG_Min",
            "EDA_Mean", "EDA_Std", "EDA_Max", "EDA_Min"]


class StressCNN1D(nn.Module):
    """Same architecture as Phase 3: the 8 standardised features are treated as a length-8 sequence."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 3, padding=1), nn.BatchNorm1d(16), nn.ReLU(),
            nn.Conv1d(16, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(32, 2))

    def forward(self, x):
        return self.net(x)


def load_data(csv_path):
    d = pd.read_csv(csv_path)
    d["y"] = (d["State"] == "Stressed").astype(int)
    return d


def baseline_mean(subject_df, n=N_CAL):
    """Mean of a subject's first n Relaxed windows (their first 60 s of rest).

    The CSV keeps each subject's windows in recording order with the Relaxed block first,
    so the first n Relaxed rows are the first n*5 seconds of the baseline period.
    """
    rest = subject_df[subject_df["State"] == "Relaxed"][FEATURES]
    return rest.iloc[:n].values.mean(axis=0)


def centre_by_subject(df, n=N_CAL):
    """Subtract every subject's own 60 s resting mean (used for training the calibrated model)."""
    parts_x, parts_y = [], []
    for _, g in df.groupby("Subject", sort=False):
        parts_x.append(g[FEATURES].values - baseline_mean(g, n))
        parts_y.append(g["y"].values)
    return np.vstack(parts_x), np.concatenate(parts_y)


def train_cnn(X_scaled, y, epochs=20, seed=SEED, device="cpu"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = StressCNN1D().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    Xt = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(1)
    yt = torch.tensor(y, dtype=torch.long)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 32):
            idx = perm[i:i + 32]
            opt.zero_grad()
            lossf(net(Xt[idx].to(device)), yt[idx].to(device)).backward()
            opt.step()
    return net.eval()


def cnn_proba(net, X_scaled, device="cpu"):
    with torch.no_grad():
        logits = net(torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(1).to(device))
        return torch.softmax(logits, 1)[:, 1].cpu().numpy()
