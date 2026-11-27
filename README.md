# Multimodal Wearable Biosignal Cognitive Stress Classifier (WESAD)

An end-to-end biomedical machine learning and deep learning pipeline built on **PyTorch** and **Scikit-Learn** to classify acute cognitive stress versus baseline relaxation using continuous $700\text{ Hz}$ physiological telemetry from the benchmark **WESAD (Wearable Stress and Affect Detection)** dataset. The system ingests raw multi-subject chest sensor archives (Electrocardiogram and Electrodermal Activity), compresses over $40\text{ million}$ raw samples into leak-free statistical feature windows, benchmarks classical ensemble and linear classifiers against a custom 1D Convolutional Neural Network (`StressCNN1D`), and resolves inter-subject physiological baseline drift through a causal $60\text{-second}$ resting calibration step (subtracting each person's own resting mean).

---

## Project Overview

- **Domain:** Biomedical Signal Processing, Affective Computing & Wearable Health Telemetry
- **Data Source:** WESAD Benchmark Dataset (Schmidt et al., *ACM ICMI 2018*) — synchronized multimodal physiological recordings across $15$ valid human subjects (`S2`–`S17`, excluding `S1` and `S12` due to hardware sensor malfunctions).
- **Core Modalities:** Chest-worn RespiBAN Electrocardiogram (`ECG`) and Electrodermal Activity (`EDA`) sampled at $700\text{ Hz}$.
- **Platform & Tech Stack:** Python 3.10+, PyTorch, Scikit-Learn, NumPy, Pandas, Matplotlib, Seaborn, Google Colaboratory, LaTeX.
- **Course & Track:** Artificial Intelligence — Semester Project (Track A: Biosignal Processing & Model Evaluation, Phases 1–6 Complete)
- **Project Team / Group ID:** `F26-02` (FAST-NUCES Lahore)

---

## Why This Dataset & Problem Matter

Unlike pre-cleaned synthetic benchmarks, continuous wearable biosignal telemetry introduces fundamental physiological and statistical engineering challenges:

1. **High-Frequency Multimodal Streams:** Medical-grade chest sensors sample cardiac depolarization (`ECG`) and electrodermal skin conductance (`EDA`) at $700\text{ Hz}$ ($42,000$ data points per minute per channel), requiring deterministic temporal segmentation to avoid memory bottlenecks.
2. **The Subject Autocorrelation Trap:** Evaluating wearable time-series data with a naive randomized train/test split leaks subject-specific physiological baselines across partitions, artificially inflating accuracy to $98.73\%$ while failing on unseen individuals.
3. **Inter-Subject Tonic Drift:** Baseline sweat gland activity and resting heart rate variability differ substantially across individuals, necessitating rigorous **Leave-One-Subject-Out (LOSO)** cross-validation and **causal personal baseline calibration** for deployable health monitoring.

---

## System Architecture & Pipeline

```mermaid
flowchart TD
    Raw["Raw WESAD .pkl Archives<br/>15 Valid Subjects (S2–S17) | 700 Hz RespiBAN"] --> Ingest["Phase 2: Automated Batch Ingestion<br/>Unpack Chest ECG, EDA & Protocol Labels"]
    Ingest --> Filter["Protocol State Filtering<br/>Retain Label 1 (Relaxed) & Label 2 (Stressed)<br/>Drop Transient (0), Amusement (3), Meditation (4)"]
    Filter --> Window["Temporal Segmentation & Feature Extraction<br/>5-Second Non-Overlapping Windows (3,500 Samples/Window)"]
    Window --> MasterCSV["Master Feature Dataset<br/>WESAD_ML_Ready_Features.csv (5,504 Rows x 10 Cols)"]
    MasterCSV --> Partition["Leak-Free Validation Partitioning<br/>1. Stratified 80/20 Split<br/>2. Subject Holdout (S2–S13 vs. S14–S17)<br/>3. 15-Fold Leave-One-Subject-Out (LOSO)"]
    Partition --> Scale["Fold-Isolated Standardization & Calibration<br/>Population Z-Score vs. Causal 60s Resting Anchor"]
    Scale --> Models["Multi-Paradigm Model Training"]
    Models --> RF["Random Forest<br/>(100 Trees, Depth 10)"]
    Models --> CNN["PyTorch 1D-CNN<br/>(Conv1D -> BN -> ReLU -> Pool)"]
    Models --> LR["Logistic Regression<br/>(L2 Linear Reference)"]
    RF & CNN & LR --> Audit["Phase 4 & 5 Evaluation & Error Audit<br/>ROC-AUC, PR-AUC, Sensor Ablation, S7 & S2 Case Studies"]
```

---

## Data Engineering & Schema Specifications

### 1. Signal Ingestion & Protocol Filtering

Each subject archive (`SX.pkl`) stores a nested dictionary containing synchronized chest (`RespiBAN` at $700\text{ Hz}$) and wrist (`Empatica E4` at $4\text{ Hz}$–$64\text{ Hz}$) telemetry alongside ground-truth experimental protocol labels:

| Protocol Label | Experimental Condition | Disposition in Pipeline | Approximate Duration / Subject |
| :---: | :--- | :--- | :---: |
| `0` | Transient / Setup / Questionnaire | Discarded | Variable |
| `1` | **Neutral Baseline (Relaxed)** | **Retained (`Target = 0`)** | $\approx 20\text{ minutes}$ |
| `2` | **Trier Social Stress Test (Stressed)** | **Retained (`Target = 1`)** | $\approx 10\text{ minutes}$ |
| `3` | Amusement (Funny Video Clips) | Discarded | $\approx 6.5\text{ minutes}$ |
| `4` | Guided Meditation | Discarded | $\approx 7\text{ minutes}$ |

### 2. Temporal Windowing & Mathematical Feature Formulation

Continuous $700\text{ Hz}$ streams are segmented into non-overlapping $5\text{-second}$ windows ($N_w = 5 \times 700 = 3,500$ raw samples per window). For each window $w$ and sensor channel $x \in \{\text{ECG}, \text{EDA}\}$, four time-domain statistical moments are extracted:

$$\mu_w = \frac{1}{N_w}\sum_{i=1}^{N_w} x_i, \qquad \sigma_w = \sqrt{\frac{1}{N_w}\sum_{i=1}^{N_w} (x_i - \mu_w)^2}, \qquad x_{\max, w} = \max_{1 \le i \le N_w} x_i, \qquad x_{\min, w} = \min_{1 \le i \le N_w} x_i$$

This achieves a **$437.5\times$ dimensionality reduction** ($3,500$ raw samples $\rightarrow 8$ summary features per window), compressing $19,264,000$ filtered $700\text{ Hz}$ readings ($27,520\text{ seconds}$ or $458.67\text{ minutes}$ of clean recording) into **$5,504$ chronologically ordered windows** with **zero missing or infinite values**.

### 3. Master Feature Dataset Schema (`WESAD_ML_Ready_Features.csv`)

| Column Name | Data Type | Modality | Empirical Range (Min – Max) | Physiological & Statistical Description |
| :--- | :--- | :--- | :---: | :--- |
| `Subject` | `string` | Metadata | `S2` – `S17` | Participant identifier ($15$ active subjects; excludes `S1`, `S12`) |
| `State` | `string` | Target | `Relaxed` / `Stressed` | Ground-truth binary affective state ($3,523$ Relaxed, $1,981$ Stressed) |
| `ECG_Mean` | `float64` | Cardiac ($700\text{ Hz}$) | $-0.0349$ to $0.0321\text{ mV}$ | Mean chest electrocardiogram baseline voltage over $5\text{s}$ window |
| `ECG_Std` | `float64` | Cardiac ($700\text{ Hz}$) | $0.1116$ to $0.5565\text{ mV}$ | Standard deviation of the raw ECG amplitude in the window (amplitude spread; not a heart-rate or HRV measure) |
| `ECG_Max` | `float64` | Cardiac ($700\text{ Hz}$) | $0.6248$ to $1.5000\text{ mV}$ | Peak systolic QRS depolarization amplitude in window |
| `ECG_Min` | `float64` | Cardiac ($700\text{ Hz}$) | $-1.5000$ to $-0.1853\text{ mV}$ | Minimum ventricular repolarization / S-wave trough voltage |
| `EDA_Mean` | `float64` | Sudomotor ($700\text{ Hz}$) | $0.7353$ to $20.2576\ \mu\text{S}$ | Mean tonic skin conductance level (SCL) |
| `EDA_Std` | `float64` | Sudomotor ($700\text{ Hz}$) | $0.0051$ to $2.8809\ \mu\text{S}$ | Variability of skin conductance within the window (rough proxy for phasic activity) |
| `EDA_Max` | `float64` | Sudomotor ($700\text{ Hz}$) | $0.8060$ to $20.4334\ \mu\text{S}$ | Maximum electrodermal sympathetic arousal peak in window |
| `EDA_Min` | `float64` | Sudomotor ($700\text{ Hz}$) | $0.0000$ to $20.0722\ \mu\text{S}$ | Minimum baseline electrodermal conductance in window |

### 4. Per-Subject Window & Class Balance Audit

Every subject maintains a uniform experimental class ratio ($64.0\% \pm 0.8\%$ Relaxed vs. $36.0\% \pm 0.8\%$ Stressed), confirming that cross-subject performance variance stems from physiological heterogeneity rather than label skew:

| Subject | Relaxed | Stressed | Total | Stressed Share | Subject | Relaxed | Stressed | Total | Stressed Share |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S2** | 229 | 122 | 351 | $34.76\%$ | **S10** | 236 | 144 | 380 | $37.89\%$ |
| **S3** | 228 | 127 | 355 | $35.77\%$ | **S11** | 236 | 135 | 371 | $36.39\%$ |
| **S4** | 232 | 126 | 358 | $35.20\%$ | **S13** | 236 | 132 | 368 | $35.87\%$ |
| **S5** | 240 | 128 | 368 | $34.78\%$ | **S14** | 236 | 134 | 370 | $36.22\%$ |
| **S6** | 236 | 129 | 365 | $35.34\%$ | **S15** | 235 | 137 | 372 | $36.83\%$ |
| **S7** | 237 | 128 | 365 | $35.07\%$ | **S16** | 236 | 134 | 370 | $36.22\%$ |
| **S8** | 234 | 133 | 367 | $36.24\%$ | **S17** | 236 | 144 | 380 | $37.89\%$ |
| **S9** | 236 | 128 | 364 | $35.16\%$ | **Total** | **3,523** | **1,981** | **5,504** | **$35.99\%$** |

---

## Model Architectures & Mathematical Formulations

### 1. Random Forest Classifier (`Scikit-Learn`)
An ensemble of $M = 100$ decorrelated classification trees (`max_depth=10`, `min_samples_split=4`, `random_state=42`) trained using Gini impurity splitting:

$$G(t) = 1 - \sum_{c \in \{0, 1\}} p(c \mid t)^2$$

Selected as the primary tabular baseline due to invariance under monotonic feature scaling, robustness against intra-channel multicollinearity (e.g., `EDA_Mean`, `EDA_Max`, `EDA_Min`), and transparent Gini feature importance attribution.

### 2. 1D Convolutional Neural Network (`StressCNN1D`, `PyTorch`)
Reshapes standardized $8\text{-feature}$ vectors into sequence tensors $X \in \mathbb{R}^{B \times 1 \times 8}$ to extract cross-modal filters across cardiac and sudomotor features:

$$X \in \mathbb{R}^{B \times 1 \times 8} \xrightarrow{\text{Conv1D}_{16, k=3}} \text{BN}_{16} \xrightarrow{\text{ReLU}} \xrightarrow{\text{Conv1D}_{32, k=3}} \text{BN}_{32} \xrightarrow{\text{ReLU}} \xrightarrow{\text{AdaptiveAvgPool1d}(1)} \xrightarrow{\text{Dropout}(0.2)} \xrightarrow{\text{Linear}(32, 2)} \hat{y} \in \mathbb{R}^{B \times 2}$$

Trained for $20$ epochs with batch size $B = 32$ using the Adam optimizer ($\alpha = 1.0 \times 10^{-3}$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $L_2$ weight decay $= 1.0 \times 10^{-4}$) minimizing Categorical Cross-Entropy Loss.

### 3. Logistic Regression Reference Baseline (`Scikit-Learn`)
An $L_2$-regularized linear classifier (`max_iter=1000`) modeling class posterior probabilities via the logistic sigmoid $\sigma(w^\top z + b)$, serving as a low-variance linear decision boundary benchmark under cross-subject shift.

### 4. Causal $60\text{-Second}$ Resting Baseline Calibration
To remove inter-subject tonic offsets without using any stress labels of the new user, each person's feature vector is shifted by their own mean over the first $W_{\text{cal}} = 12$ Relaxed windows ($60\text{ s}$ of rest at the start of the recording):

$$\tilde{x}_t = x_t - \mu_{\text{cal}}, \qquad \mu_{\text{cal}} = \frac{1}{12}\sum_{k=1}^{12} x_k^{(\text{Relaxed})}$$

Training subjects are normalised in exactly the same way (their own first $12$ Relaxed windows), so the model sees one consistent feature scale. We subtract the mean only: dividing by the standard deviation of just $12$ windows was unstable ($82.5\%$ mean accuracy for RF versus $87.4\%$ with mean-centring). The $12$ calibration windows are excluded from scoring. The CSV stores each subject's windows in recording order with the Relaxed block first, so the first $12$ Relaxed rows are the first $60\text{ s}$ of baseline.

---

## Experimental Results & Comprehensive Benchmarks

### 1. Cross-Protocol Validation Benchmark

Models were evaluated across four progressively stricter validation regimes to quantify subject autocorrelation bias and demonstrate recovery via baseline normalization:

| Validation Regime | Model Architecture | Accuracy | $F_1$-Score | ROC-AUC | PR-AUC (AP) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Stratified 80/20 Random Split** *(Optimistic Baseline)* | Random Forest (RF) | **98.73%** | **0.9824** | **0.9983** | **0.9962** |
| | 1D-CNN (PyTorch), mean $\pm$ std over 6 seeds | 91.5% $\pm$ 2.3% | 0.871 $\pm$ 0.045 | 0.976 $\pm$ 0.003 | 0.961 *(single run)* |
| **Subject-Independent Holdout** *(Train: S2–S13, Test: S14–S17)* | 1D-CNN (PyTorch) | **93.30%** | **0.9048** | **0.9800** | **0.9744** |
| | Logistic Regression (LR) | 87.33% | 0.8054 | 0.8533 | 0.8643 |
| | Random Forest (RF) | 81.50% | 0.7974 | 0.9409 | 0.9180 |
| **15-Fold Pooled LOSO** *(Uncalibrated Zero-Shot)* | Logistic Regression (LR) | **76.78%** | 0.6491 | 0.7824 | **0.7462** |
| | Random Forest (RF) | 74.98% | **0.6935** | **0.8159** | 0.6767 |
| | 1D-CNN (PyTorch) | 72.75% | 0.6300 | 0.7637 | 0.6403 |
| **15-Fold LOSO, 60 s Rest Calibration** *(mean over subjects, RF)* | Random Forest (RF) | 87.41% | 0.8063 | 0.9243 | — |
| **15-Fold LOSO (Full-Session Per-Subject Z-Score)** *(upper bound, needs the whole recording)* | Logistic Regression (LR) | **91.50%** | 0.8680 | 0.9090 | 0.8910 |
| | Random Forest (RF) | 91.20% | 0.8660 | 0.9170 | 0.9010 |
| | 1D-CNN (PyTorch) | 91.10% | **0.8710** | **0.9310** | **0.9100** |

> **Notes.** (1) Rows for LOSO are pooled over all out-of-fold windows, except the calibration and full-session rows, which are means over the 15 held-out subjects. (2) The CNN on the random split was reported as 96.37% in the Phase 3 report and 91.73% in the saved Phase 3 notebook output; the 96.37% is higher than every one of our six seeds, while 91.73% lies inside the range. Six seeds on the same split give 91.5% $\pm$ 2.3% (range 86.9%--93.1%; `Scripts/cnn_seed_study.py`), so the single-run figures differ mainly through random initialisation. (3) A 60-second calibration helps 10 of 15 subjects and hurts 5 (S3, S6, S8, S9, S15).

### 2. Pooled LOSO Confusion Matrix & Error Trade-Off Breakdown ($N = 5,504$)

| Model Architecture | True Negatives (Relaxed) | False Positives (Type I) | False Negatives (Type II) | True Positives (Stressed) | Sensitivity (Recall) | Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (RF)** | 2,569 | 954 | **423** | **1,558** | **78.65%** | 72.92% |
| **1D-CNN (PyTorch)** | 2,727 | 796 | 704 | 1,277 | 64.46% | 77.41% |
| **Logistic Regression (LR)** | **3,044** | **479** | 799 | 1,182 | 59.67% | **86.40%** |

### 3. Multimodal Sensor Ablation Study (15-Fold LOSO, Random Forest)

Evaluating isolated modalities under full Leave-One-Subject-Out cross-validation confirms physiological synergy between cardiac and electrodermal telemetry:

| Sensor Modality Configuration | Mean Accuracy ($\pm$ Std) | Mean $F_1$-Score | Mean ROC-AUC | Mean PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Multimodal Fusion (`ECG + EDA`)** | **$74.9\% \pm 24.6\%$** | **0.710** | **0.859** | **0.826** |
| **Cardiac Channel Only (`ECG`)** | $71.0\% \pm 22.2\%$ | 0.578 | 0.743 | 0.701 |
| **Electrodermal Channel Only (`EDA`)** | $66.4\% \pm 20.6\%$ | 0.578 | 0.779 | 0.741 |

---

## Granular Error Analysis & Theoretical Insights

### 1. Case Study A: Pure Tonic Baseline Shift (`Subject S7`)
- **Observation:** In uncalibrated LOSO testing, all three classifiers achieved exactly **$35.07\%$ accuracy** on `S7` ($\text{TN}=0, \text{FP}=237, \text{FN}=0, \text{TP}=128$), predicting `Stressed` for $100\%$ of windows—yet `S7`'s ROC-AUC was **$0.999$ (RF)** and **$1.000$ (CNN/LR)**.
- **Root Cause:** `S7` exhibits an elevated resting skin conductance ($\text{EDA}_{\text{Mean}}$) higher than the stressed states of other participants. Consequently, the model ranked `S7`'s stress progression with near-perfect precision, but every sample exceeded the global population probability threshold ($P \ge 0.50$).
- **Resolution:** Subtracting S7's own **$60\text{-second}$ resting mean** realigns the baseline offset without using any stress labels, restoring accuracy to **$99.7\%$** (RF, LOSO). Full-session z-scoring gives $97.3\%$ (RF) and $100\%$ (CNN, LR).
- **Limits of calibration:** it lowers accuracy for 5 of 15 subjects (S3, S6, S8, S9, S15; S6 falls from $89.6\%$ to $51.6\%$), so it must be validated per user.

### 2. Case Study B: Weak or Reversed Electrodermal Response (`Subjects S2, S8, S14`)
- **Observation:** `S2` yielded $44.73\%$ accuracy (RF) with ROC-AUC $0.415$ (all three models have AUC $<0.5$ on S2) and stays weak after normalisation ($51.3\%$ with full-session z-score, $63.4\%$ with 60 s calibration).
- **Evidence:** S2's mean EDA is *lower* under stress than at rest ($2.06 \to 1.79\ \mu\text{S}$), the opposite direction from the rest of the cohort. `S8` ($3.87 \to 3.84$) and `S14` ($2.81 \to 2.97$) show almost no EDA change between states.
- **Interpretation (hypothesis):** these subjects may be electrodermal non-responders, so the relationship learned from the other 14 people points the wrong way or carries no signal. With only summary statistics we cannot say whether the cause is physiological or related to the recording.

### 3. Autonomic Nervous System (ANS) Complementarity
- **Sympathetic Specificity of `EDA`:** Eccrine sweat glands are innervated exclusively by sympathetic cholinergic fibers, making `EDA` a pure measure of sympathetic arousal ($\text{AUC} = 0.779$ standalone) but vulnerable to inter-individual skin hydration offsets.
- **`ECG`:** Cardiac activity reflects both sympathetic and parasympathetic influence. Standalone, ECG gives higher accuracy ($71.0\%$) but lower AUC ($0.743$) than EDA, and the two together are best. Note that our ECG features are amplitude statistics of the raw signal, not heart rate or HRV, so the cardiac explanation is not tested directly.

### 4. Tree Ensembles versus 1D-CNN on Windowed Summaries
No model family is clearly superior. RF has the best pooled LOSO F1 ($0.694$ vs. $0.630$ for the CNN) and AUC, the CNN has the best mean per-subject AUC ($0.884$) and the best four-subject holdout score, and logistic regression has the highest LOSO accuracy ($76.8\%$). One plausible reason that convolutions give no clear advantage is that the $8$ summary statistics have no natural neighbouring order, but we did not test this.

---

## Key Engineering Decisions

| Engineering Decision | Technical & Methodological Justification |
| :--- | :--- |
| **Non-Overlapping $5\text{s}$ Windows** | Captures multiple complete cardiac R-R intervals and phasic sweat responses while preventing sliding-window boundary overlap leakage across splits. |
| **Fold-Isolated `StandardScaler`** | Scaler parameters ($\mu_{\text{train}}, \sigma_{\text{train}}$) are fitted strictly on training partitions inside every split and CV fold prior to transforming test data. |
| **15-Fold LOSO over Random Splits** | Eliminates temporal autocorrelation between consecutive $5\text{s}$ windows of the same individual, establishing an honest zero-shot generalization benchmark. |
| **Causal $60\text{s}$ Resting Calibration** | Uses only the initial $12$ `Relaxed` windows at session onset to anchor a personal baseline (mean subtraction), so no later or stressed data is needed. |
| **Seed Locking (`SEED=42`)** | Fixes bootstrap sampling and data shuffling for reproducible RF/LR results. The CNN still varies with the seed (91.5% $\pm$ 2.3% over 6 seeds), so CNN numbers should be quoted with their spread. |

---

## Repository Layout

```text
app.py                                Optional Streamlit simulated stress monitor GUI
rawdata/WESAD_ML_Ready_Features.csv   Master feature table (5,504 windows x 10 columns)
rawdata/phase4_outputs/               Phase 4 tables and figures
rawdata/Phase5_output/                Phase 5 figures and per-subject CSV
rawdata/phase6_output/                CNN seed study
Scripts/AI_project.ipynb              Phase 2: raw WESAD .pkl -> feature CSV (needs the raw dataset)
Scripts/Updated model_training.ipynb  Phase 3: Random Forest and 1D-CNN baseline
Scripts/phase4_evaluation.py          Phase 4: subject-wise evaluation, ablation, per-subject normalisation
Scripts/F26-02.py                     Phase 5: error analysis, feature importance, 60 s calibration
Scripts/stress_common.py              Shared model/feature code
Scripts/train_and_save_models.py      Phase 6: trains and saves the final models
Scripts/demo_predict.py               Phase 6: demo on an unseen subject
Scripts/cnn_seed_study.py             Phase 6: CNN seed variability
models/                               Saved models (.pkl and .pt)
docs/                                 Reports for Phases 1-6
```

## Quickstart & Reproducibility

Tested with Python 3.13; see `requirements.txt`.

### 1. Environment Setup
```bash
git clone https://github.com/ahmykhan/WESAD-Stress-Classification.git
cd WESAD-Stress-Classification
pip install -r requirements.txt
```
*(Optional: install `streamlit` if you plan to launch `app.py`.)*

### 2. (Optional) Rebuild the feature CSV from the raw WESAD data
The ready-made `rawdata/WESAD_ML_Ready_Features.csv` is included, so this step is only needed to regenerate it. Download WESAD from the dataset authors (see the reference below, about 13 GB), then open `Scripts/AI_project.ipynb` and set `drive_path` to the folder that contains `S2 ... S17` (the notebook currently points to a Google Drive path).

### 3. Phase 3 baseline (Random Forest and 1D-CNN)
Open `Scripts/Updated model_training.ipynb` in Colab and set the CSV path in the first code cell.

### 4. Phase 4: leave-one-subject-out evaluation and ablation
```bash
python Scripts/phase4_evaluation.py rawdata/WESAD_ML_Ready_Features.csv rawdata/phase4_outputs
```
(`Scripts/Phase4_Evaluation.ipynb` is the same code as a notebook.) The 15-fold run trains the CNN many times and takes several minutes on a CPU.

### 5. Phase 5: error analysis and 60-second calibration
```bash
python Scripts/F26-02.py rawdata/WESAD_ML_Ready_Features.csv rawdata/Phase5_output
```
Expected printout: uncalibrated LOSO mean accuracy 74.91%, 60 s calibrated 87.41%, S7: 35.07% -> 99.72%.

### 6. Phase 6: train and save the final models, then run the demo
```bash
python Scripts/train_and_save_models.py rawdata/WESAD_ML_Ready_Features.csv models
python Scripts/demo_predict.py --subject S7 --csv rawdata/WESAD_ML_Ready_Features.csv
python Scripts/cnn_seed_study.py rawdata/WESAD_ML_Ready_Features.csv rawdata/phase6_output
```
The demo uses models trained **without** S7 and prints accuracy before and after calibration (about 36% -> 100%), and saves `demo_output/demo_S7.png`.

*(Optional) Interactive Streamlit monitor:*
```bash
streamlit run app.py
```

Loading the saved scikit-learn `.pkl` files requires the scikit-learn version in `requirements.txt`; with another version, re-run `train_and_save_models.py`.

### Saved models
| File | Contents |
| :--- | :--- |
| `models/rf_uncalibrated.pkl` | Scaler + Random Forest, trained on all 15 subjects |
| `models/lr_uncalibrated.pkl` | Scaler + Logistic Regression, all 15 subjects |
| `models/cnn_uncalibrated.pt` | 1D-CNN weights and scaler statistics (PyTorch) |
| `models/rf_calibrated_60s.pkl` | Random Forest trained on 60 s-baseline-centred data (use with `demo_predict.py` logic) |
| `models/demo_holdout_S7/` | The two RF variants trained without S7, for the demo |

These models are trained on all (or all but S7) subjects for demonstration; the reported accuracies come from leave-one-subject-out evaluation, not from these files.

## Known Limitations
- Only 15 subjects, so per-subject accuracy has a large spread and model differences are not statistically established.
- Features are summary statistics of the raw ECG and EDA. No heart rate, HRV or tonic/phasic EDA decomposition is used.
- No demographic data is available, so only subject-level variation (not demographic fairness) is audited.
- The 60-second calibration assumes the user rests during the first minute and hurts 5 of 15 subjects.
- The CNN result on a random split varies with the random seed.

---

## Data Governance, Privacy & Biomedical Scope

- **Subject De-Identification:** All physiological records utilize anonymized participant identifiers (`S2`–`S17`) in strict adherence to the original WESAD ethics protocol; no personally identifiable information (PII), facial video, or raw audio streams are stored in this repository.
- **Non-Diagnostic Research Scope:** This software system is developed strictly for academic research and affective computing benchmarking. It is not a certified medical device and is not intended for clinical psychiatric diagnosis.

---

## Primary Reference

- Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., & Van Laerhoven, K. (2018). *Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection.* In Proceedings of the 20th ACM International Conference on Multimodal Interaction (ICMI '18), Boulder, CO, USA, pp. 400–408. DOI: `10.1145/3242969.3242985`.
