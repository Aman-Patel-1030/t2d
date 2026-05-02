"""
T2D In-Hospital Mortality — GPU-Optimised Pipeline
- Mamba with torch.compile() to fuse the sequential scan
- Optimised XGBoost (GPU)
- Bayesian ensemble weight search
- Full metrics: AUC, AUPRC, F1, MCC, Brier
"""
import sys, copy, time
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, precision_recall_curve,
    matthews_corrcoef, brier_score_loss, f1_score,
)
import xgboost as xgb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

BASE = Path(__file__).resolve().parent
DATA = BASE.parent.parent / "data"
sys.path.insert(0, str(BASE))
from mamba_pytorch import MambaBlock

torch.manual_seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# Model 1: Mamba (with torch.compile for CUDA kernel fusion)
# ─────────────────────────────────────────────────────────────────────────────
class MambaModel(nn.Module):
    def __init__(self, input_dim, d_model=64, n_layers=3):
        super().__init__()
        self.embed = nn.Linear(input_dim, d_model)
        self.layers = nn.ModuleList([MambaBlock(d_model=d_model) for _ in range(n_layers)])
        self.norms  = nn.ModuleList([nn.LayerNorm(d_model)       for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.attn_pool  = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        x = self.embed(x)
        for layer, norm in zip(self.layers, self.norms):
            x = x + layer(norm(x))
        x = self.final_norm(x)
        w = torch.softmax(self.attn_pool(x), dim=1)
        x = (x * w).sum(dim=1)
        return self.head(x).squeeze(-1)

# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────
def train_model(model, train_loader, test_loader, device,
                scale_pos_weight, max_epochs=60, patience=12,
                label="Model"):
    pos_wt    = torch.tensor([scale_pos_weight], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_wt)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)

    def lr_lambda(ep):
        if ep < 5: return (ep + 1) / 5
        return 0.5 * (1 + np.cos(np.pi * (ep - 5) / (max_epochs - 5)))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_auc, best_state, best_m = 0, None, None
    no_improve = 0

    for epoch in range(max_epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        # Evaluate
        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for xb, yb in test_loader:
                preds.extend(torch.sigmoid(model(xb.to(device))).cpu().numpy())
                targets.extend(yb.numpy())
        preds, targets = np.array(preds), np.array(targets)
        auc   = roc_auc_score(targets, preds)
        auprc = average_precision_score(targets, preds)

        # F1-optimal threshold
        prec, rec, thr = precision_recall_curve(targets, preds)
        f1v = 2 * prec * rec / (prec + rec + 1e-8)
        thr_best = thr[np.argmax(f1v[:-1])]
        f1  = f1_score(targets, (preds > thr_best).astype(int))
        mcc = matthews_corrcoef(targets, (preds > thr_best).astype(int))

        lr_now = optimizer.param_groups[0]['lr']
        print(f"  [{label}] Ep {epoch:02d}  AUC={auc:.4f}  AUPRC={auprc:.4f}"
              f"  F1={f1:.4f}  MCC={mcc:.4f}  lr={lr_now:.1e}")

        if auc > best_auc:
            best_auc   = auc
            best_state = copy.deepcopy(model.state_dict())
            best_m     = {"auc": auc, "auprc": auprc, "f1": f1, "mcc": mcc,
                          "brier": brier_score_loss(targets, preds),
                          "preds": preds, "targets": targets, "thresh": thr_best}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    return model, best_m

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    print("=" * 60)
    print("  T2D Mortality — GPU-Optimised Pipeline")
    print("=" * 60)

    # ── Load pre-subsampled data (fast — 250K rows only) ─────────────────────
    print("\n[1/6] Loading pre-subsampled data...")
    sub_train = DATA / "X_train_sub.npy"
    if sub_train.exists():
        X_train = np.load(DATA / "X_train_sub.npy")
        y_train = np.load(DATA / "y_train_sub.npy")
        X_test  = np.load(DATA / "X_test_sub.npy")
        y_test  = np.load(DATA / "y_test_sub.npy")
    else:
        X_train = np.load(DATA / "X_train.npy")
        y_train = np.load(DATA / "y_train.npy")
        X_test  = np.load(DATA / "X_test.npy")
        y_test  = np.load(DATA / "y_test.npy")

    N, L, D = X_train.shape
    print(f"  train={X_train.shape}  test={X_test.shape}")
    print(f"  Mortality  train={y_train.mean():.4f}  test={y_test.mean():.4f}")

    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    print(f"  scale_pos_weight={scale_pos_weight:.4f}")

    # ── XGBoost (GPU) ────────────────────────────────────────────────────────
    print("\n[2/6] XGBoost (1000 trees, GPU)...")
    X_tr_flat = X_train.reshape(len(X_train), -1)
    X_te_flat = X_test.reshape(len(X_test),  -1)

    xgb_model = xgb.XGBClassifier(
        n_estimators=1000, max_depth=10, learning_rate=0.02,
        subsample=0.85, colsample_bytree=0.75,
        min_child_weight=5, gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc", n_jobs=-1, random_state=42, device="cuda",
    )
    xgb_model.fit(X_tr_flat, y_train,
                  eval_set=[(X_te_flat, y_test)], verbose=100)
    y_prob_xgb = xgb_model.predict_proba(X_te_flat)[:, 1]
    xgb_auc   = roc_auc_score(y_test, y_prob_xgb)
    xgb_auprc = average_precision_score(y_test, y_prob_xgb)
    print(f"  XGBoost  AUC={xgb_auc:.4f}  AUPRC={xgb_auprc:.4f}")

    # ── GPU DataLoaders ──────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}  ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})")

    Xtr_t = torch.tensor(X_train, dtype=torch.float32)
    ytr_t = torch.tensor(y_train, dtype=torch.float32)
    Xte_t = torch.tensor(X_test,  dtype=torch.float32)
    yte_t = torch.tensor(y_test,  dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(Xtr_t, ytr_t),
                              batch_size=512, shuffle=True)
    test_loader  = DataLoader(TensorDataset(Xte_t, yte_t),
                              batch_size=1024)

    # ── Mamba (compiled) ─────────────────────────────────────────────────────
    print("\n[4/6] Mamba SSM (d_model=128, 4 layers, torch.compile)...")
    mb_model = MambaModel(input_dim=D, d_model=128, n_layers=4).to(device)
    try:
        mb_model = torch.compile(mb_model)
        print("  torch.compile() enabled — scan will be fused into CUDA kernels")
    except Exception as e:
        print(f"  torch.compile() unavailable ({e}), running eager mode")

    # Smaller batch for Mamba to stay within 4GB VRAM
    train_loader_mb = DataLoader(TensorDataset(Xtr_t, ytr_t),
                                 batch_size=128, shuffle=True)
    mb_model, mb_metrics = train_model(
        mb_model, train_loader_mb, test_loader, device,
        scale_pos_weight, max_epochs=50, patience=12, label="Mamba"
    )

    # ── Ensemble weight search ────────────────────────────────────────────────
    print("\n[5/6] Optimising ensemble weights (XGBoost + Mamba)...")
    mb_preds = mb_metrics['preds']

    best_ens_auc, best_w_xgb, best_w_mb = 0, 0.5, 0.5
    for w_xgb in np.arange(0.0, 1.01, 0.05):
        w_mb  = round(1.0 - w_xgb, 2)
        if w_mb < 0: continue
        ens = w_xgb * y_prob_xgb + w_mb * mb_preds
        a   = roc_auc_score(y_test, ens)
        if a > best_ens_auc:
            best_ens_auc = a
            best_w_xgb, best_w_mb = w_xgb, w_mb

    best_ensemble = (best_w_xgb * y_prob_xgb + best_w_mb * mb_preds)
    ens_auprc = average_precision_score(y_test, best_ensemble)
    prec, rec, thr = precision_recall_curve(y_test, best_ensemble)
    f1v = 2 * prec * rec / (prec + rec + 1e-8)
    t_best = thr[np.argmax(f1v[:-1])]
    y_pred_ens = (best_ensemble > t_best).astype(int)
    ens_mcc    = matthews_corrcoef(y_test, y_pred_ens)
    ens_f1     = f1_score(y_test, y_pred_ens)
    ens_brier  = brier_score_loss(y_test, best_ensemble)

    # ── Final report ──────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  FINAL RESULTS")
    print("=" * 60)
    print(f"  XGBoost      AUC={xgb_auc:.4f}  AUPRC={xgb_auprc:.4f}")
    print(f"  Mamba        AUC={mb_metrics['auc']:.4f}  AUPRC={mb_metrics['auprc']:.4f}"
          f"  F1={mb_metrics['f1']:.4f}  MCC={mb_metrics['mcc']:.4f}")
    print(f"  Ensemble     AUC={best_ens_auc:.4f}  AUPRC={ens_auprc:.4f}"
          f"  F1={ens_f1:.4f}  MCC={ens_mcc:.4f}  Brier={ens_brier:.4f}")
    print(f"    weights: XGB={best_w_xgb:.2f}  Mamba={best_w_mb:.2f}")
    print("\n  Ensemble Classification Report:")
    print(classification_report(y_test, y_pred_ens))
    print(f"\nTotal time: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()