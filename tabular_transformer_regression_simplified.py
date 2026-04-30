from pathlib import Path
#Call functions
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data.csv"
PREDICTIONS_OUT = BASE_DIR / "transformer_predictions.csv"
MODEL_OUT = BASE_DIR / "tabular_transformer_model.pt"

TARGET_COL = "y"
FEATURE_COLS = [f"X{i}" for i in range(1, 21)]


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# Define dataset: (Dataset is the PyTorch parent class we use
class TabularDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# Define the Transformer regression model
class TransformerRegressor(nn.Module):
    def __init__(
        self,
        num_features=20,
        d_model=32,
        nhead=4,
        dim_feedforward=64,
        dropout=0.1,
    ):
        #Run the initializer of the parent class nn.Module
        super().__init__()

        # Step 2: Embedding
        self.num_features = num_features
        # Embedding: a scalar embedded into a d-dimension vector e=W*x+b
        self.value_embedding = nn.Linear(1, d_model)
        # Learned feature identity embedding
        self.feature_embedding = nn.Embedding(num_features, d_model)

        # Exactly one Transformer layer: Steps 3-4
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

        # Step 6 preidction
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: [B, F]
        _, F = x.shape
         # if number of feature is not 20, report error
        if F != self.num_features:
            raise ValueError(f"Expected {self.num_features} features, got {F}")

        # Step 2: embedding
        x = x.unsqueeze(-1)  # [B, F] -> [B, F, 1]
        # Scalar embedding
        h = self.value_embedding(x)  # [B, F, d_model]
        # Add feature identity embedding
        feature_ids = torch.arange(F, device=x.device)
        #h=e^value+e^ind
        h = h + self.feature_embedding(feature_ids).unsqueeze(0)

        # Steps 3-4: One Transformer block 
        h = self.encoder(h)      # [B, F, d_model]

        # Step 5: Pooling across predictors/features (e.g, 20 features)
        h = h.mean(dim=1)        # [B, d_model]
        # Step 6: Prediction
        out = self.head(h).squeeze(-1)  # [B]
        return out


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_n = 0

    #loops over the training data batch by batch
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        # forward
        pred = model(X_batch)
        # loss function
        loss = criterion(pred, y_batch)
        loss.backward()
        optimizer.step()

        batch_size = X_batch.size(0)
        total_loss += loss.item() * batch_size
        total_n += batch_size

    return total_loss / total_n


@torch.no_grad()#Do not store extra information for backpropagation
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_n = 0

    preds = []
    ys = []

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        # forward
        pred = model(X_batch)
        loss = criterion(pred, y_batch)

        batch_size = X_batch.size(0)
        total_loss += loss.item() * batch_size
        total_n += batch_size

        preds.append(pred.cpu().numpy())
        ys.append(y_batch.cpu().numpy())

    # compile across batches
    preds = np.concatenate(preds)
    ys = np.concatenate(ys)

    mse = np.mean((preds - ys) ** 2)
    rmse = math.sqrt(mse)
    mae = np.mean(np.abs(preds - ys))

    return total_loss / total_n, rmse, mae, preds, ys


def main():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    # Load CSV
    df = pd.read_csv(DATA_PATH)
    print("data shape:", df.shape)

    required_cols = [TARGET_COL] + FEATURE_COLS
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values

    # Train/val/test split
    # Validation is used to evaluate the current model after each epoch and decide when to stop training.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42
    )

    train_ds = TabularDataset(X_train, y_train)
    val_ds = TabularDataset(X_val, y_val)
    test_ds = TabularDataset(X_test, y_test)

     # shuffle=True put different batches to have different participants
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    # Use our defined tranformer regression model
    model = TransformerRegressor(
        num_features=20,
        d_model=32,
        nhead=4,
        dim_feedforward=64,
        dropout=0.1,
    ).to(device)

    criterion = nn.MSELoss()
    # optimizer AdamW, lr is learning rate
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_state = None
     # If validation loss fails to improve for 20 consecutive epochs, stop training
    patience = 20
    bad_epochs = 0
    num_epochs = 200

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        # DO not return preds, ys
        val_loss, val_rmse, val_mae, _, _ = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_rmse={val_rmse:.4f} | "
            f"val_mae={val_mae:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # save the current model coefficients
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        if bad_epochs >= patience:
            print("Early stopping.")
            break

    if best_state is None:
        raise RuntimeError("Training failed: no best model state was saved.")

    model.load_state_dict(best_state)
    torch.save(best_state, MODEL_OUT)
    print(f"Saved model to: {MODEL_OUT}")

     # Evaluate on test set
    test_loss, test_rmse, test_mae, test_preds, test_y = evaluate(
        model, test_loader, criterion, device
    )

    print("\\nTest set:")
    print(f"test_loss={test_loss:.4f}, test_rmse={test_rmse:.4f}, test_mae={test_mae:.4f}")

    # Save predictions CSV
    pred_df = pd.DataFrame({
        "y_true": test_y,
        "y_pred": test_preds,
        "error": test_preds - test_y,
    })
    pred_df.to_csv(PREDICTIONS_OUT, index=False)
    print(f"Saved predictions to: {PREDICTIONS_OUT}")

    print("\\nFirst 10 predictions:")
    print(pred_df.head(10))


if __name__ == "__main__":
    main()
