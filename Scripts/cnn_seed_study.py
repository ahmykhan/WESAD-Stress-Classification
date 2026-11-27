"""How much does the 1D-CNN result change with the random seed?

The CNN accuracy on the random 80/20 split appears as 91.73% (saved Phase 3 notebook output),
96.37% (Phase 3 report) and 93.01% (Phase 4 re-run). This script trains the same network with
several seeds on the same stratified split and reports mean and standard deviation, so the final
report can quote one honest number.

Usage:  python Scripts/cnn_seed_study.py rawdata/WESAD_ML_Ready_Features.csv rawdata/phase6_output
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from stress_common import FEATURES, cnn_proba, load_data, train_cnn

csv_path = sys.argv[1] if len(sys.argv) > 1 else "rawdata/WESAD_ML_Ready_Features.csv"
out_dir = sys.argv[2] if len(sys.argv) > 2 else "rawdata/phase6_output"
os.makedirs(out_dir, exist_ok=True)

d = load_data(csv_path)
Xtr, Xte, ytr, yte = train_test_split(d[FEATURES].values, d["y"].values, test_size=0.2,
                                      stratify=d["y"].values, random_state=42)
sc = StandardScaler().fit(Xtr)
rows = []
for seed in [0, 1, 2, 3, 4, 42]:
    net = train_cnn(sc.transform(Xtr), ytr, seed=seed)
    p = cnn_proba(net, sc.transform(Xte))
    rows.append(dict(seed=seed, acc=accuracy_score(yte, p >= .5), f1=f1_score(yte, p >= .5),
                     auc=roc_auc_score(yte, p)))
    print(rows[-1], flush=True)
r = pd.DataFrame(rows)
r.to_csv(f"{out_dir}/cnn_seed_study.csv", index=False)
print("\nmean +- std over seeds (random 80/20 split):")
print(r[["acc", "f1", "auc"]].agg(["mean", "std", "min", "max"]).round(4))
