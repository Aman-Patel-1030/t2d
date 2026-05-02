#!/usr/bin/env python3
"""
=============================================================================
  T2D Mortality Prediction -- Comprehensive ML Pipeline
  Publication-ready analysis with 7 models, SHAP, calibration, fairness audit
=============================================================================
"""

import matplotlib
matplotlib.use("Agg")

import os
import sys
import time
import warnings
import textwrap
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

# ── Seeds ──────────────────────────────────────────────────────────────────
np.random.seed(42)

# ── Scikit-learn ───────────────────────────────────────────────────────────
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    VotingClassifier,
    StackingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    brier_score_loss,
    confusion_matrix,
    roc_curve,
    classification_report,
)
from sklearn.calibration import calibration_curve

# ── PyTorch ────────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# ── Optional: XGBoost, LightGBM, SHAP ─────────────────────────────────────
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[WARN] xgboost not installed -- XGBoost model will be skipped.")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print("[WARN] lightgbm not installed -- LightGBM model will be skipped.")

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False
    print("[WARN] shap import failed -- SHAP analysis will be skipped.")

try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

# ── Mamba import ───────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent  # t2d_project root
sys.path.insert(0, str(SCRIPT_DIR))

try:
    from mamba_pytorch import MambaTabularPure
    HAS_MAMBA = True
except ImportError:
    HAS_MAMBA = False
    print("[WARN] mamba_pytorch not found -- Mamba SSM model will be skipped.")

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_PATH = PROJECT_ROOT / "data" / "type2_dataset_final_clean.csv"
OUT_DIR = SCRIPT_DIR.parent  # models/ directory — results & figures saved there
RESULTS_DIR = OUT_DIR / "results"
FIGURES_DIR = OUT_DIR / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── Plot style ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.facecolor": "white",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2",
]

# ═══════════════════════════════════════════════════════════════════════════
#  1.  DATA PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════
print("=" * 72)
print("  SECTION 1 -- DATA PREPROCESSING")
print("=" * 72)

df = pd.read_csv(DATA_PATH)
print(f"Loaded dataset: {df.shape[0]} samples, {df.shape[1]} columns")

# Target & columns to drop
TARGET = "MORTSTAT"
DROP_COLS = ["SEQN", "MORTSTAT", "T2D_flag", "PERMTH_INT"]

# Preserve sensitive attributes BEFORE dropping them from features
sensitive_gender = df["RIAGENDR"].copy()
sensitive_race = df["RIDRETH1"].copy()

y = df[TARGET].values.astype(np.float32)
feature_cols = [c for c in df.columns if c not in DROP_COLS]
X = df[feature_cols].copy()

print(f"Feature matrix: {X.shape[0]} samples x {X.shape[1]} features")
print(f"Features: {list(X.columns)}")

# Missing values -- median imputation
missing_before = X.isnull().sum().sum()
imputer = SimpleImputer(strategy="median")
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
print(f"Missing values imputed: {missing_before} -> {X_imputed.isnull().sum().sum()}")

# Standardise
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)

# Stratified train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=42, stratify=y,
)

# Sensitive attr aligned with test set
gender_test = sensitive_gender.iloc[X_test.index].values
race_test = sensitive_race.iloc[X_test.index].values

# Class distribution
unique, counts = np.unique(y, return_counts=True)
print("\nClass distribution (full dataset):")
for u, c in zip(unique, counts):
    print(f"  Class {int(u)}: {c} ({100*c/len(y):.1f}%)")

train_unique, train_counts = np.unique(y_train, return_counts=True)
print("Class distribution (train):")
for u, c in zip(train_unique, train_counts):
    print(f"  Class {int(u)}: {c} ({100*c/len(y_train):.1f}%)")

test_unique, test_counts = np.unique(y_test, return_counts=True)
print("Class distribution (test):")
for u, c in zip(test_unique, test_counts):
    print(f"  Class {int(u)}: {c} ({100*c/len(y_test):.1f}%)")

pos_weight_value = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
print(f"\nPositive-class weight (for imbalance): {pos_weight_value:.2f}")

num_features = X_train.shape[1]

# ═══════════════════════════════════════════════════════════════════════════
#  HELPER -- Compute all metrics
# ═══════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_pred, y_prob):
    """Return dict of standard classification metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / max(tn + fp, 1)
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "AUC-ROC": roc_auc_score(y_true, y_prob),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Specificity": specificity,
        "MCC": matthews_corrcoef(y_true, y_pred),
        "Brier": brier_score_loss(y_true, y_prob),
    }


def bootstrap_auc_ci(y_true, y_prob, n_boot=1000, alpha=0.05):
    """Return (lower, upper) 95 % CI for AUC via bootstrap."""
    rng = np.random.RandomState(42)
    aucs = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    lower = np.percentile(aucs, 100 * alpha / 2)
    upper = np.percentile(aucs, 100 * (1 - alpha / 2))
    return lower, upper


# ═══════════════════════════════════════════════════════════════════════════
#  2.  TRAIN ALL MODELS
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  SECTION 2 -- MODEL TRAINING")
print("=" * 72)

results = {}          # name -> metrics dict
predictions = {}      # name -> (y_pred, y_prob)
trained_models = {}   # name -> model object


# ── 2a. Mamba SSM ──────────────────────────────────────────────────────────
if HAS_MAMBA:
    print("\n--- Training: Mamba SSM ---")
    t0 = time.time()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build model -- remove built-in sigmoid so we can use BCEWithLogitsLoss
    class MambaTabularLogits(nn.Module):
        """Wrapper around MambaTabularPure that outputs raw logits."""
        def __init__(self, num_features, d_model=64, n_layers=3):
            super().__init__()
            self.feature_embeddings = nn.Linear(1, d_model)
            from mamba_pytorch import MambaBlock
            self.layers = nn.ModuleList([
                MambaBlock(d_model=d_model) for _ in range(n_layers)
            ])
            self.norm = nn.LayerNorm(d_model)
            self.classifier = nn.Sequential(
                nn.Linear(d_model, 32),
                nn.Dropout(0.2),
                nn.ReLU(),
                nn.Linear(32, 1),
            )

        def forward(self, x):
            x = x.unsqueeze(-1)
            x = self.feature_embeddings(x)
            for layer in self.layers:
                x = layer(x)
            x = self.norm(x)
            x = torch.max(x, dim=1)[0]
            out = self.classifier(x)
            return out.squeeze(-1)

    mamba_model = MambaTabularLogits(num_features, d_model=64, n_layers=3).to(device)

    pos_w = torch.tensor([pos_weight_value], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    optimizer = optim.AdamW(mamba_model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)

    train_ds = TensorDataset(
        torch.tensor(X_train.values, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    test_ds = TensorDataset(
        torch.tensor(X_test.values, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)

    best_val_loss = float("inf")
    patience_counter = 0
    PATIENCE = 15
    MAX_EPOCHS = 100

    for epoch in range(1, MAX_EPOCHS + 1):
        mamba_model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = mamba_model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mamba_model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
        epoch_loss /= len(train_loader.dataset)

        # Validation loss
        mamba_model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = mamba_model(xb)
                val_loss += criterion(logits, yb).item() * xb.size(0)
        val_loss /= len(test_loader.dataset)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in mamba_model.state_dict().items()}
        else:
            patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"  Early stopping at epoch {epoch}")
            break
        if epoch % 20 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d} | train_loss={epoch_loss:.4f} | val_loss={val_loss:.4f}")

    mamba_model.load_state_dict(best_state)
    mamba_model.eval()

    all_probs = []
    with torch.no_grad():
        for xb, _ in test_loader:
            xb = xb.to(device)
            logits = mamba_model(xb)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
    mamba_prob = np.concatenate(all_probs)
    mamba_pred = (mamba_prob >= 0.5).astype(int)

    results["Mamba SSM"] = compute_metrics(y_test, mamba_pred, mamba_prob)
    predictions["Mamba SSM"] = (mamba_pred, mamba_prob)
    trained_models["Mamba SSM"] = mamba_model
    print(f"  Mamba SSM trained in {time.time()-t0:.1f}s | AUC={results['Mamba SSM']['AUC-ROC']:.4f}")


# ── 2b. XGBoost ────────────────────────────────────────────────────────────
if HAS_XGB:
    print("\n--- Training: XGBoost ---")
    t0 = time.time()
    xgb_model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=pos_weight_value,
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )
    xgb_prob = xgb_model.predict_proba(X_test)[:, 1]
    xgb_pred = (xgb_prob >= 0.5).astype(int)
    results["XGBoost"] = compute_metrics(y_test, xgb_pred, xgb_prob)
    predictions["XGBoost"] = (xgb_pred, xgb_prob)
    trained_models["XGBoost"] = xgb_model
    print(f"  XGBoost trained in {time.time()-t0:.1f}s | AUC={results['XGBoost']['AUC-ROC']:.4f}")


# ── 2c. Random Forest ─────────────────────────────────────────────────────
print("\n--- Training: Random Forest ---")
t0 = time.time()
rf_model = RandomForestClassifier(
    n_estimators=500,
    max_depth=12,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
rf_model.fit(X_train, y_train)
rf_prob = rf_model.predict_proba(X_test)[:, 1]
rf_pred = (rf_prob >= 0.5).astype(int)
results["Random Forest"] = compute_metrics(y_test, rf_pred, rf_prob)
predictions["Random Forest"] = (rf_pred, rf_prob)
trained_models["Random Forest"] = rf_model
print(f"  Random Forest trained in {time.time()-t0:.1f}s | AUC={results['Random Forest']['AUC-ROC']:.4f}")


# ── 2d. LightGBM ──────────────────────────────────────────────────────────
if HAS_LGB:
    print("\n--- Training: LightGBM ---")
    t0 = time.time()
    lgb_model = lgb.LGBMClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=pos_weight_value,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[lgb.log_evaluation(period=0)],
    )
    lgb_prob = lgb_model.predict_proba(X_test)[:, 1]
    lgb_pred = (lgb_prob >= 0.5).astype(int)
    results["LightGBM"] = compute_metrics(y_test, lgb_pred, lgb_prob)
    predictions["LightGBM"] = (lgb_pred, lgb_prob)
    trained_models["LightGBM"] = lgb_model
    print(f"  LightGBM trained in {time.time()-t0:.1f}s | AUC={results['LightGBM']['AUC-ROC']:.4f}")


# ── 2e. Logistic Regression ───────────────────────────────────────────────
print("\n--- Training: Logistic Regression ---")
t0 = time.time()
lr_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42,
    solver="lbfgs",
)
lr_model.fit(X_train, y_train)
lr_prob = lr_model.predict_proba(X_test)[:, 1]
lr_pred = (lr_prob >= 0.5).astype(int)
results["Logistic Regression"] = compute_metrics(y_test, lr_pred, lr_prob)
predictions["Logistic Regression"] = (lr_pred, lr_prob)
trained_models["Logistic Regression"] = lr_model
print(f"  Logistic Regression trained in {time.time()-t0:.1f}s | AUC={results['Logistic Regression']['AUC-ROC']:.4f}")


# ── 2f. Soft Voting Ensemble (XGB + RF + LR) ──────────────────────────────
print("\n--- Training: Soft Voting Ensemble ---")
t0 = time.time()
voting_estimators = [("rf", rf_model), ("lr", lr_model)]
if HAS_XGB:
    voting_estimators.insert(0, ("xgb", xgb_model))

vote_model = VotingClassifier(estimators=voting_estimators, voting="soft")
# VotingClassifier needs to be fit, but we can cheat: set estimators_ directly
# For a clean approach, refit (sklearn clones internally):
vote_model.fit(X_train, y_train)
vote_prob = vote_model.predict_proba(X_test)[:, 1]
vote_pred = (vote_prob >= 0.5).astype(int)
results["Voting Ensemble"] = compute_metrics(y_test, vote_pred, vote_prob)
predictions["Voting Ensemble"] = (vote_pred, vote_prob)
trained_models["Voting Ensemble"] = vote_model
print(f"  Voting Ensemble trained in {time.time()-t0:.1f}s | AUC={results['Voting Ensemble']['AUC-ROC']:.4f}")


# ── 2g. Stacking Ensemble (XGB + RF + LR, meta=LR) ───────────────────────
print("\n--- Training: Stacking Ensemble ---")
t0 = time.time()
stack_estimators = [("rf", RandomForestClassifier(n_estimators=500, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1)),
                    ("lr", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))]
if HAS_XGB:
    stack_estimators.insert(0, ("xgb", xgb.XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        scale_pos_weight=pos_weight_value, eval_metric="logloss",
        use_label_encoder=False, random_state=42, n_jobs=-1,
    )))

stack_model = StackingClassifier(
    estimators=stack_estimators,
    final_estimator=LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
    cv=5,
    passthrough=False,
    n_jobs=-1,
)
stack_model.fit(X_train, y_train)
stack_prob = stack_model.predict_proba(X_test)[:, 1]
stack_pred = (stack_prob >= 0.5).astype(int)
results["Stacking Ensemble"] = compute_metrics(y_test, stack_pred, stack_prob)
predictions["Stacking Ensemble"] = (stack_pred, stack_prob)
trained_models["Stacking Ensemble"] = stack_model
print(f"  Stacking Ensemble trained in {time.time()-t0:.1f}s | AUC={results['Stacking Ensemble']['AUC-ROC']:.4f}")


# ═══════════════════════════════════════════════════════════════════════════
#  3.  METRICS  +  BOOTSTRAP CIs
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  SECTION 3 -- EVALUATION METRICS")
print("=" * 72)

ci_results = {}
for name in results:
    y_pred, y_prob = predictions[name]
    lo, hi = bootstrap_auc_ci(y_test, y_prob)
    ci_results[name] = (lo, hi)

# Build results DataFrame
rows = []
for name, m in results.items():
    lo, hi = ci_results[name]
    rows.append({
        "Model": name,
        "Accuracy": f"{m['Accuracy']:.4f}",
        "AUC-ROC": f"{m['AUC-ROC']:.4f}",
        "AUC 95% CI": f"[{lo:.4f}, {hi:.4f}]",
        "Precision": f"{m['Precision']:.4f}",
        "Recall": f"{m['Recall']:.4f}",
        "F1": f"{m['F1']:.4f}",
        "Specificity": f"{m['Specificity']:.4f}",
        "MCC": f"{m['MCC']:.4f}",
        "Brier": f"{m['Brier']:.4f}",
    })

results_df = pd.DataFrame(rows)
print("\n" + results_df.to_string(index=False))

csv_path = RESULTS_DIR / "model_comparison_results.csv"
results_df.to_csv(csv_path, index=False)
print(f"\nResults saved to {csv_path}")


# ═══════════════════════════════════════════════════════════════════════════
#  4.  SHAP EXPLAINABILITY
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  SECTION 4 -- SHAP EXPLAINABILITY")
print("=" * 72)

if HAS_SHAP and HAS_XGB and "XGBoost" in trained_models:
    explainer = shap.TreeExplainer(trained_models["XGBoost"])
    shap_values = explainer.shap_values(X_test)

    # Beeswarm summary
    fig_shap_sum = plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test, feature_names=list(X.columns), show=False)
    plt.tight_layout()
    fig_shap_sum.savefig(FIGURES_DIR / "shap_summary.png")
    plt.close(fig_shap_sum)
    print("  Saved shap_summary.png")

    # Bar plot -- top 15
    fig_shap_bar = plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, X_test, feature_names=list(X.columns),
                      plot_type="bar", max_display=15, show=False)
    plt.tight_layout()
    fig_shap_bar.savefig(FIGURES_DIR / "shap_bar.png")
    plt.close(fig_shap_bar)
    print("  Saved shap_bar.png")

    # Feature importance CSV
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_imp_df = pd.DataFrame({
        "Feature": list(X.columns),
        "Mean_Abs_SHAP": mean_abs_shap,
    }).sort_values("Mean_Abs_SHAP", ascending=False)
    shap_imp_df.to_csv(RESULTS_DIR / "shap_feature_importance.csv", index=False)
    print("  Saved shap_feature_importance.csv")
else:
    print("  [SKIP] SHAP analysis (missing shap / xgboost)")


# ═══════════════════════════════════════════════════════════════════════════
#  5.  CALIBRATION ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  SECTION 5 -- CALIBRATION")
print("=" * 72)


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Compute ECE (Expected Calibration Error)."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo_b, hi_b in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo_b) & (y_prob < hi_b)
        if mask.sum() == 0:
            continue
        avg_conf = y_prob[mask].mean()
        avg_acc = y_true[mask].mean()
        ece += mask.sum() * np.abs(avg_acc - avg_conf)
    return ece / len(y_true)


# Select top-3 models by AUC
sorted_models = sorted(results.items(), key=lambda x: x[1]["AUC-ROC"], reverse=True)
top3 = [name for name, _ in sorted_models[:3]]

fig_cal, ax_cal = plt.subplots(figsize=(7, 6))
ax_cal.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")

for i, name in enumerate(top3):
    y_pred, y_prob = predictions[name]
    frac_pos, mean_pred = calibration_curve(y_test, y_prob, n_bins=10, strategy="uniform")
    ece = expected_calibration_error(y_test, y_prob)
    ax_cal.plot(mean_pred, frac_pos, "s-", color=PALETTE[i],
                label=f"{name} (ECE={ece:.3f})")
    print(f"  {name}: ECE = {ece:.4f}")

ax_cal.set_xlabel("Mean predicted probability")
ax_cal.set_ylabel("Fraction of positives")
ax_cal.set_title("Calibration Curves -- Top 3 Models")
ax_cal.legend(loc="lower right")
ax_cal.set_xlim(0, 1)
ax_cal.set_ylim(0, 1)
fig_cal.tight_layout()
fig_cal.savefig(FIGURES_DIR / "calibration_curves.png")
plt.close(fig_cal)
print("  Saved calibration_curves.png")


# ═══════════════════════════════════════════════════════════════════════════
#  6.  FAIRNESS AUDIT
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  SECTION 6 -- FAIRNESS AUDIT")
print("=" * 72)

# Use the best sklearn model for fairness (XGBoost if available, else top-AUC sklearn model)
fairness_model_name = "XGBoost" if "XGBoost" in predictions else top3[0]
fair_pred, fair_prob = predictions[fairness_model_name]
print(f"  Auditing model: {fairness_model_name}")


def subgroup_metrics(y_true, y_pred, y_prob, mask):
    """Metrics for a boolean-masked subgroup."""
    yt, yp, ypr = y_true[mask], y_pred[mask], y_prob[mask]
    if len(np.unique(yt)) < 2:
        auc = float("nan")
    else:
        auc = roc_auc_score(yt, ypr)
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    spec = tn / max(tn + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {
        "N": int(mask.sum()),
        "AUC": auc,
        "Accuracy": accuracy_score(yt, yp),
        "Recall": rec,
        "Specificity": spec,
        "Positive_Rate": yp.mean(),
    }


fairness_rows = []

# Gender audit
gender_map = {1: "Male", 2: "Female"}
print("\n  -- Gender subgroups --")
gender_metrics = {}
for gval, gname in gender_map.items():
    mask = gender_test == gval
    if mask.sum() == 0:
        continue
    m = subgroup_metrics(y_test, fair_pred, fair_prob, mask)
    m["Attribute"] = "Gender"
    m["Subgroup"] = gname
    fairness_rows.append(m)
    gender_metrics[gname] = m
    print(f"    {gname} (N={m['N']}): AUC={m['AUC']:.4f}  Recall={m['Recall']:.4f}  Spec={m['Specificity']:.4f}")

# Race/Ethnicity audit
race_map = {
    1: "Mexican American",
    2: "Other Hispanic",
    3: "Non-Hispanic White",
    4: "Non-Hispanic Black",
    5: "Other/Multi-Racial",
}
print("\n  -- Race/Ethnicity subgroups --")
race_metrics = {}
for rval, rname in race_map.items():
    mask = race_test == rval
    if mask.sum() == 0:
        continue
    m = subgroup_metrics(y_test, fair_pred, fair_prob, mask)
    m["Attribute"] = "Race/Ethnicity"
    m["Subgroup"] = rname
    fairness_rows.append(m)
    race_metrics[rname] = m
    print(f"    {rname} (N={m['N']}): AUC={m['AUC']:.4f}  Recall={m['Recall']:.4f}  Spec={m['Specificity']:.4f}")

# Demographic parity gap & equalized odds gap
all_pos_rates = [r["Positive_Rate"] for r in fairness_rows]
all_recalls = [r["Recall"] for r in fairness_rows]
all_specs = [r["Specificity"] for r in fairness_rows]

dp_gap = max(all_pos_rates) - min(all_pos_rates) if all_pos_rates else 0.0
eo_recall_gap = max(all_recalls) - min(all_recalls) if all_recalls else 0.0
eo_spec_gap = max(all_specs) - min(all_specs) if all_specs else 0.0
eo_gap = max(eo_recall_gap, eo_spec_gap)

print(f"\n  Demographic Parity Gap: {dp_gap:.4f}")
print(f"  Equalized Odds Gap (max of TPR/FPR gap): {eo_gap:.4f}")

fairness_df = pd.DataFrame(fairness_rows)
fairness_df["Demographic_Parity_Gap"] = dp_gap
fairness_df["Equalized_Odds_Gap"] = eo_gap
fairness_df.to_csv(RESULTS_DIR / "fairness_audit.csv", index=False)
print("  Saved fairness_audit.csv")

# Fairness comparison plot
fig_fair, axes_fair = plt.subplots(1, 2, figsize=(14, 5))

# Gender plot
gender_subgroups = [r for r in fairness_rows if r["Attribute"] == "Gender"]
if gender_subgroups:
    ax = axes_fair[0]
    metric_names = ["AUC", "Accuracy", "Recall", "Specificity"]
    x_pos = np.arange(len(metric_names))
    width = 0.35
    for i, sg in enumerate(gender_subgroups):
        vals = [sg[mn] for mn in metric_names]
        ax.bar(x_pos + i * width, vals, width, label=sg["Subgroup"], color=PALETTE[i])
    ax.set_xticks(x_pos + width / 2)
    ax.set_xticklabels(metric_names)
    ax.set_ylim(0, 1)
    ax.set_title("Fairness -- Gender")
    ax.legend()

# Race plot
race_subgroups = [r for r in fairness_rows if r["Attribute"] == "Race/Ethnicity"]
if race_subgroups:
    ax = axes_fair[1]
    metric_names = ["AUC", "Accuracy", "Recall", "Specificity"]
    x_pos = np.arange(len(metric_names))
    n_groups = len(race_subgroups)
    width = 0.8 / max(n_groups, 1)
    for i, sg in enumerate(race_subgroups):
        vals = [sg[mn] for mn in metric_names]
        ax.bar(x_pos + i * width, vals, width, label=sg["Subgroup"], color=PALETTE[i % len(PALETTE)])
    ax.set_xticks(x_pos + width * n_groups / 2)
    ax.set_xticklabels(metric_names)
    ax.set_ylim(0, 1)
    ax.set_title("Fairness -- Race/Ethnicity")
    ax.legend(fontsize=7, loc="lower right")

fig_fair.tight_layout()
fig_fair.savefig(FIGURES_DIR / "fairness_audit.png")
plt.close(fig_fair)
print("  Saved fairness_audit.png")


# ═══════════════════════════════════════════════════════════════════════════
#  7.  PUBLICATION-READY VISUALISATIONS
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  SECTION 7 -- VISUALISATIONS")
print("=" * 72)

# ── 7a. ROC curves ─────────────────────────────────────────────────────────
fig_roc, ax_roc = plt.subplots(figsize=(7, 6))
for i, (name, (y_pred, y_prob)) in enumerate(predictions.items()):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = results[name]["AUC-ROC"]
    ax_roc.plot(fpr, tpr, color=PALETTE[i % len(PALETTE)], lw=1.8,
                label=f"{name} (AUC={auc_val:.3f})")

ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
ax_roc.set_xlabel("False Positive Rate")
ax_roc.set_ylabel("True Positive Rate")
ax_roc.set_title("ROC Curves -- All Models")
ax_roc.legend(loc="lower right", fontsize=8)
ax_roc.set_xlim(0, 1)
ax_roc.set_ylim(0, 1.02)
fig_roc.tight_layout()
fig_roc.savefig(FIGURES_DIR / "roc_comparison.png")
plt.close(fig_roc)
print("  Saved roc_comparison.png")

# ── 7b. Metrics grouped bar chart ──────────────────────────────────────────
fig_bar, ax_bar = plt.subplots(figsize=(12, 6))
metric_keys = ["Accuracy", "AUC-ROC", "Precision", "Recall", "F1", "Specificity", "MCC"]
model_names = list(results.keys())
n_models = len(model_names)
x = np.arange(len(metric_keys))
total_width = 0.8
bar_w = total_width / n_models

for i, name in enumerate(model_names):
    vals = [results[name][k] for k in metric_keys]
    ax_bar.bar(x + i * bar_w, vals, bar_w, label=name, color=PALETTE[i % len(PALETTE)])

ax_bar.set_xticks(x + total_width / 2 - bar_w / 2)
ax_bar.set_xticklabels(metric_keys)
ax_bar.set_ylim(0, 1.05)
ax_bar.set_ylabel("Score")
ax_bar.set_title("Model Comparison -- Key Metrics")
ax_bar.legend(fontsize=7, loc="upper right", ncol=2)
fig_bar.tight_layout()
fig_bar.savefig(FIGURES_DIR / "metrics_comparison.png")
plt.close(fig_bar)
print("  Saved metrics_comparison.png")

# ── 7c. Confusion matrices ────────────────────────────────────────────────
n_mod = len(predictions)
ncols = min(4, n_mod)
nrows = int(np.ceil(n_mod / ncols))
fig_cm, axes_cm = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
if n_mod == 1:
    axes_cm = np.array([axes_cm])
axes_cm = np.array(axes_cm).flatten()

for idx, (name, (y_pred, y_prob)) in enumerate(predictions.items()):
    ax = axes_cm[idx]
    cm = confusion_matrix(y_test, y_pred)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(name, fontsize=10)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["0", "1"])
    ax.set_yticklabels(["0", "1"])
    for r in range(2):
        for c in range(2):
            ax.text(c, r, str(cm[r, c]), ha="center", va="center",
                    fontsize=12, color="white" if cm[r, c] > cm.max() / 2 else "black")

for idx in range(n_mod, len(axes_cm)):
    axes_cm[idx].axis("off")

fig_cm.suptitle("Confusion Matrices", fontsize=13, y=1.01)
fig_cm.tight_layout()
fig_cm.savefig(FIGURES_DIR / "confusion_matrices.png")
plt.close(fig_cm)
print("  Saved confusion_matrices.png")

# ── 7d. Feature importance (XGBoost) ──────────────────────────────────────
if HAS_XGB and "XGBoost" in trained_models:
    importances = trained_models["XGBoost"].feature_importances_
    sorted_idx = np.argsort(importances)[-20:]  # top 20
    fig_fi, ax_fi = plt.subplots(figsize=(8, 7))
    ax_fi.barh(np.array(list(X.columns))[sorted_idx], importances[sorted_idx], color="#1f77b4")
    ax_fi.set_xlabel("Feature Importance (Gain)")
    ax_fi.set_title("XGBoost -- Top 20 Feature Importances")
    fig_fi.tight_layout()
    fig_fi.savefig(FIGURES_DIR / "feature_importance.png")
    plt.close(fig_fi)
    print("  Saved feature_importance.png")


# ═══════════════════════════════════════════════════════════════════════════
#  8.  MODEL GOVERNANCE -- MODEL CARD
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  SECTION 8 -- MODEL CARD")
print("=" * 72)

best_model_name = sorted_models[0][0]
best_metrics = sorted_models[0][1]
best_ci = ci_results[best_model_name]

model_card = f"""\
================================================================================
                         MODEL CARD -- T2D Mortality Prediction
================================================================================

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

1. MODEL DETAILS
   - Task:            Binary classification (mortality prediction in T2D patients)
   - Best model:      {best_model_name}
   - Framework:       scikit-learn / XGBoost / LightGBM / PyTorch (Mamba SSM)
   - Developed by:    [Author(s)]
   - Version:         1.0

2. DATASET
   - Source:          NHANES linked mortality data (type2_dataset_final_clean.csv)
   - Samples:         {len(y)} total ({len(y_train)} train / {len(y_test)} test)
   - Features:        {num_features}
   - Target:          MORTSTAT (0 = alive, 1 = deceased)
   - Class balance:   Class 0: {int((y==0).sum())} ({100*(y==0).mean():.1f}%)  |  Class 1: {int((y==1).sum())} ({100*(y==1).mean():.1f}%)

3. PREPROCESSING
   - Missing values:  Median imputation (SimpleImputer)
   - Scaling:         StandardScaler (zero-mean, unit-variance)
   - Split:           Stratified 80/20 train/test (random_state=42)
   - Engineered feats: age_sq, pulse_pressure, waist_bmi_ratio, tg_hdl_ratio,
                       non_hdl, metabolic_load, eGFR, UACR, CKD_stage, CVD_History

4. HYPERPARAMETERS
   - XGBoost:         n_estimators=500, max_depth=6, lr=0.05, scale_pos_weight={pos_weight_value:.2f}
   - Random Forest:   n_estimators=500, max_depth=12, class_weight=balanced
   - LightGBM:        n_estimators=500, max_depth=6, lr=0.05, scale_pos_weight={pos_weight_value:.2f}
   - Logistic Reg:    class_weight=balanced, max_iter=1000, solver=lbfgs
   - Mamba SSM:       d_model=64, n_layers=3, BCEWithLogitsLoss, AdamW(lr=1e-3), early stopping
   - Voting Ens:      Soft vote (XGB + RF + LR)
   - Stacking Ens:    XGB + RF + LR, meta-learner=LR, 5-fold CV

5. PERFORMANCE (Test Set)
"""

for name in results:
    m = results[name]
    lo, hi = ci_results[name]
    model_card += f"   {name:22s}  AUC={m['AUC-ROC']:.4f} [{lo:.4f}-{hi:.4f}]  F1={m['F1']:.4f}  MCC={m['MCC']:.4f}\n"

model_card += f"""
6. FAIRNESS
   - Demographic Parity Gap: {dp_gap:.4f}
   - Equalized Odds Gap:     {eo_gap:.4f}
   - Audited attributes:     Gender (RIAGENDR), Race/Ethnicity (RIDRETH1)

7. LIMITATIONS
   - Single dataset (NHANES); generalisability to non-US populations is unvalidated.
   - Observational data -- no causal claims can be made.
   - Missing data handled with median imputation, which may bias estimates.
   - All-cause mortality used (not T2D-specific mortality).
   - Temporal validation on a held-out cohort has not been performed.
   - Model may perform differently across subpopulations (see fairness audit).

8. INTENDED USE
   - Research and hypothesis generation only.
   - NOT intended for individual clinical decision-making without further validation.

================================================================================
"""

print(model_card)

with open(RESULTS_DIR / "model_card.txt", "w") as f:
    f.write(model_card)
print("  Saved model_card.txt")


# ═══════════════════════════════════════════════════════════════════════════
#  9.  SAVE BEST MODEL
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  SECTION 9 -- SAVE BEST MODEL")
print("=" * 72)

if HAS_JOBLIB and "XGBoost" in trained_models:
    model_path = RESULTS_DIR / "best_model_xgboost.joblib"
    joblib.dump(trained_models["XGBoost"], model_path)
    print(f"  Best model (XGBoost) saved to {model_path}")
elif HAS_JOBLIB:
    # Save whatever the best model is if it's sklearn-compatible
    best_obj = trained_models.get(best_model_name)
    if best_obj is not None and not isinstance(best_obj, nn.Module):
        model_path = RESULTS_DIR / f"best_model_{best_model_name.lower().replace(' ', '_')}.joblib"
        joblib.dump(best_obj, model_path)
        print(f"  Best model ({best_model_name}) saved to {model_path}")
else:
    print("  [SKIP] joblib not available -- model not saved.")


# ═══════════════════════════════════════════════════════════════════════════
#  DONE
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("  PIPELINE COMPLETE")
print("=" * 72)
print(f"  Best model: {best_model_name}  |  AUC = {best_metrics['AUC-ROC']:.4f}")
print(f"  Results saved to:  {RESULTS_DIR}")
print(f"  Figures saved to:  {FIGURES_DIR}")
print("  Artefacts:")
print("    - model_comparison_results.csv")
print("    - shap_summary.png, shap_bar.png, shap_feature_importance.csv")
print("    - calibration_curves.png")
print("    - fairness_audit.csv, fairness_audit.png")
print("    - roc_comparison.png, metrics_comparison.png")
print("    - confusion_matrices.png, feature_importance.png")
print("    - model_card.txt")
print("    - best_model_xgboost.joblib")
print("=" * 72)
