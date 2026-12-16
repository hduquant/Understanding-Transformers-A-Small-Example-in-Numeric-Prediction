"""One-layer Transformer regression with 20 feature tokens.

This is the fitted-model demonstration (d_model=32, nhead=4, FFN=64).
It is distinct from the manuscript's hand-calculated numerical walkthrough
(d=3, one head, FFN=4).

Step 1: read data; Step 2: embeddings; Steps 3-4: Transformer block;
Step 5: mean pooling; Step 6: prediction; Step 7: MSE;
Step 8: back-propagation and parameter updates.
"""
from pathlib import Path
import json
import math
import platform

import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data.csv"
PREDICTIONS_OUT = BASE_DIR / "transformer_predictions.csv"
MODEL_OUT = BASE_DIR / "tabular_transformer_model.pt"
HISTORY_OUT = BASE_DIR / "training_history.csv"
SUMMARY_OUT = BASE_DIR / "training_summary.json"

TARGET_COL = "y"
FEATURE_COLS = [f"X{i}" for i in range(1, 21)]
SEED = 42


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TabularDataset(Dataset):
    """Individuals: 20 numerical predictors and one continuous outcome."""
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class TransformerRegressor(nn.Module):
    def __init__(self, num_features=20, d_model=32, nhead=4,
                 dim_feedforward=64, dropout=0.1):
        super().__init__()
        self.num_features = num_features

        # Step 2: Embedding of predictor values, and feature identity embeddings.
        # These are names we define; nn.Linear/nn.Embedding are PyTorch classes.
        self.value_embedding = nn.Linear(1, d_model)
        self.feature_embedding = nn.Embedding(num_features, d_model)

        # Steps 3-4: self-attention + FFN + residual connections + LayerNorm.
        # PyTorch's TransformerEncoderLayer implements Q/K/V projections,
        # multi-head attention, GELU FFN, two residual connections, two LayerNorms.
        # norm_first=False means post-LayerNorm, matching the manuscript.
        # Fitted script: 4 heads, d=32, d2=64; hand walkthrough: 1 head,
        # d=3, d2=4. The code does not reproduce the hypothetical hand weights.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # Step 6: linear prediction from pooled person representation.
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        # Step 1: treat each of the 20 predictors as its own feature token.
        _, F = x.shape
        if F != self.num_features:
            raise ValueError(f"Expected {self.num_features} features, got {F}")

        # Step 2: value embedding + identity embedding.
        x = x.unsqueeze(-1)                        # [B, 20] -> [B, 20, 1]
        h = self.value_embedding(x)                 # [B, 20, d]
        feature_ids = torch.arange(F, device=x.device)
        h = h + self.feature_embedding(feature_ids).unsqueeze(0)

        # Steps 3-4: all Transformer block operations run inside encoder.
        h = self.encoder(h)                         # [B, 20, d]

        # Step 5: mean pooling across 20 predictor tokens.
        h = h.mean(dim=1)                           # [B, d]

        # Step 6: one continuous outcome per individual.
        return self.head(h).squeeze(-1)             # [B]


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_n = 0
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad()
        pred = model(X_batch)
        loss = criterion(pred, y_batch)             # Step 7: batch MSE
        loss.backward()                             # Step 8: back-propagation
        optimizer.step()                            # Step 8: parameter update
        batch_size = X_batch.size(0)
        total_loss += loss.item() * batch_size
        total_n += batch_size
    return total_loss / total_n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_n = 0
    preds, ys = [], []
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        pred = model(X_batch)
        loss = criterion(pred, y_batch)
        batch_size = X_batch.size(0)
        total_loss += loss.item() * batch_size
        total_n += batch_size
        preds.append(pred.cpu().numpy())
        ys.append(y_batch.cpu().numpy())
    preds, ys = np.concatenate(preds), np.concatenate(ys)
    mse = np.mean((preds - ys) ** 2)
    rmse = math.sqrt(mse)
    mae = np.mean(np.abs(preds - ys))
    return total_loss / total_n, rmse, mae, preds, ys


def main():
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | "
          f"pandas {pd.__version__} | PyTorch {torch.__version__} | "
          f"scikit-learn {sklearn.__version__}")
    print("device:", device)

    # Step 1: load accompanying simulated data (no scaling in this script).
    df = pd.read_csv(DATA_PATH)
    print("data shape:", df.shape)
    required_cols = [TARGET_COL] + FEATURE_COLS
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values

    # 70% training, 15% validation, 15% test (seed 42).
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED)

    train_ds = TabularDataset(X_train, y_train)
    val_ds = TabularDataset(X_val, y_val)
    test_ds = TabularDataset(X_test, y_test)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    model = TransformerRegressor(num_features=20, d_model=32, nhead=4,
                                 dim_feedforward=64, dropout=0.1).to(device)
    criterion = nn.MSELoss()                         # Step 7: MSE loss
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3,
                                   weight_decay=1e-4)

    best_val_loss = float("inf")
    best_state, best_epoch = None, None
    patience, num_epochs, bad_epochs = 20, 200, 0
    stopped_early = False
    history = []

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer,
                                     criterion, device)
        val_loss, val_rmse, val_mae, _, _ = evaluate(
            model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_mse": train_loss,
                        "val_mse": val_loss, "val_rmse": val_rmse,
                        "val_mae": val_mae})
        print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | "
              f"val_loss={val_loss:.4f} | val_rmse={val_rmse:.4f} | "
              f"val_mae={val_mae:.4f}")

        if val_loss < best_val_loss:
            best_val_loss, best_epoch = val_loss, epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
        if bad_epochs >= patience:
            stopped_early = True
            print(f"Early stopping at epoch {epoch}; best epoch {best_epoch}.")
            break

    if best_state is None:
        raise RuntimeError("Training failed: no best model state was saved.")

    # Restore best validation-loss checkpoint, not final-epoch weights.
    model.load_state_dict(best_state)
    torch.save(best_state, MODEL_OUT)
    pd.DataFrame(history).to_csv(HISTORY_OUT, index=False)

    # Evaluate training and validation MSE under the *selected* checkpoint.
    train_eval_loader = DataLoader(train_ds, batch_size=256, shuffle=False)
    train_mse_selected, _, _, _, _ = evaluate(
        model, train_eval_loader, criterion, device)
    val_mse_selected, _, _, _, _ = evaluate(
        model, val_loader, criterion, device)
    test_mse, test_rmse, test_mae, test_preds, test_y = evaluate(
        model, test_loader, criterion, device)

    stop_epoch = len(history)
    summary = {
        "seed": SEED, "n_train": len(train_ds), "n_val": len(val_ds),
        "n_test": len(test_ds), "best_epoch": best_epoch,
        "stopping_epoch": stop_epoch, "stopped_early": stopped_early,
        "max_epochs": num_epochs, "patience": patience, "batch_size": 64,
        "best_val_mse": best_val_loss,
        "train_mse_selected_model": train_mse_selected,
        "val_mse_selected_model": val_mse_selected,
        "test_mse": float(test_mse), "test_rmse": float(test_rmse),
        "test_mae": float(test_mae),
        "environment": {"python": platform.python_version(),
                        "numpy": np.__version__, "pandas": pd.__version__,
                        "torch": torch.__version__,
                        "scikit_learn": sklearn.__version__}
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame({"y_true": test_y, "y_pred": test_preds,
                  "error": test_preds - test_y}).to_csv(PREDICTIONS_OUT, index=False)
    print(f"Selected epoch: {best_epoch}; stopping epoch: {stop_epoch}; "
          f"early stopping triggered: {stopped_early}")
    print(f"Selected-model train MSE={train_mse_selected:.4f}, "
          f"validation MSE={val_mse_selected:.4f}")
    print(f"Test MSE={test_mse:.4f}, RMSE={test_rmse:.4f}, MAE={test_mae:.4f}")
    print(f"Saved: {MODEL_OUT.name}, {HISTORY_OUT.name}, "
          f"{SUMMARY_OUT.name}, {PREDICTIONS_OUT.name}")
    print("First 10 predictions:")
    print(pd.read_csv(PREDICTIONS_OUT).head(10))


if __name__ == "__main__":
    main()
