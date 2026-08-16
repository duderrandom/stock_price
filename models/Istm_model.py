"""
LSTM model module.

Builds a two-layer LSTM network in PyTorch for time-series forecasting
of the NIFTY 50 Close price using a sliding window of past observations.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import config
import os


MODEL_PATH = os.path.join(config.OUTPUT_DIR, "lstm_model.pt")


def save_lstm_model(model: LSTMModel, path: str = MODEL_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"[lstm_model] Model state dict saved to {path}")


def load_lstm_model(input_dim: int, path: str = MODEL_PATH) -> LSTMModel | None:
    if os.path.exists(path):
        print(f"[lstm_model] Loading model from {path}")
        model = LSTMModel(input_dim=input_dim)
        model.load_state_dict(torch.load(path, weights_only=True))
        return model
    return None


class SlidingWindowDataset(Dataset):
    """Convert tabular time-series data into LSTM-ready sequences.

    Each sample is a window of ``lookback`` consecutive rows used to
    predict the next Close price.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, lookback: int) -> None:
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        self.lookback = lookback

    def __len__(self) -> int:
        return max(0, len(self.X) - self.lookback)

    def __getitem__(self, idx: int):
        x = self.X[idx : idx + self.lookback]
        target = self.y[idx + self.lookback]
        return x, target


class LSTMModel(nn.Module):
    """Two-layer LSTM regressor.

    Architecture:
        LSTM_1 (units=UNITS_1) -> Dropout -> LSTM_2 (units=UNITS_2) ->
        Dropout -> Dense(UNITS_DENSE) -> ReLU -> Dense(1)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_1: int = config.LSTM_UNITS_1,
        hidden_2: int = config.LSTM_UNITS_2,
        dense_units: int = config.LSTM_DENSE_UNITS,
        dropout: float = config.LSTM_DROPOUT,
    ) -> None:
        super().__init__()
        self.lstm1 = nn.LSTM(input_dim, hidden_1, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden_1, hidden_2, batch_first=True)
        self.dropout2 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_2, dense_units)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(dense_units, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.lstm1(x)
        x = self.dropout1(x)
        x, _ = self.lstm2(x)
        x = self.dropout2(x[:, -1, :])
        x = self.relu(self.fc1(x))
        return self.fc2(x)


def create_dataloaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    lookback: int = config.LSTM_LOOKBACK,
    batch_size: int = config.LSTM_BATCH_SIZE,
) -> tuple[DataLoader, DataLoader]:
    """Build PyTorch DataLoaders for train and test sets.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.
        X_test: Test feature matrix.
        y_test: Test target vector.
        lookback: Number of past days used as input.
        batch_size: Mini-batch size.

    Returns:
        (train_loader, test_loader)
    """
    train_ds = SlidingWindowDataset(X_train, y_train, lookback)
    test_ds = SlidingWindowDataset(X_test, y_test, lookback)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    print(
        f"[lstm_model] Train sequences: {len(train_ds)}, "
        f"Test sequences: {len(test_ds)}"
    )
    return train_loader, test_loader


def train_lstm(
    model: LSTMModel,
    train_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int = config.LSTM_EPOCHS,
    patience: int = config.LSTM_PATIENCE,
    device: str | None = None,
) -> LSTMModel:
    """Train the LSTM model with early stopping.

    Args:
        model: LSTMModel instance.
        train_loader: DataLoader for training data.
        test_loader: DataLoader for validation/test data.
        epochs: Maximum training epochs.
        patience: EarlyStopping patience (epochs without improvement).
        device: Compute device (auto-detected if None).

    Returns:
        Trained model (best checkpoint restored).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters())

    best_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                loss = criterion(pred, yb)
                val_loss += loss.item() * xb.size(0)
        val_loss /= len(test_loader.dataset)

        print(
            f"[lstm_model] Epoch {epoch:03d} | "
            f"Train MSE: {train_loss:.4f} | Val MSE: {val_loss:.4f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            best_state = model.state_dict()
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(
                f"[lstm_model] Early stopping at epoch {epoch} "
                f"(best val MSE: {best_loss:.4f})"
            )
            break

    model.load_state_dict(best_state)
    return model


def predict(model: LSTMModel, loader: DataLoader, device: str | None = None) -> np.ndarray:
    """Generate predictions for a DataLoader.

    Args:
        model: Trained LSTMModel.
        loader: DataLoader to predict on.
        device: Compute device (auto-detected if None).

    Returns:
        NumPy array of predicted values.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device)
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device)
            pred = model(xb).cpu().numpy()
            preds.append(pred)

    return np.concatenate(preds, axis=0).flatten()


if __name__ == "__main__":
    from data_ingestion import fetch_data
    from feature_engineering import engineer_features, split_data

    raw = fetch_data()
    df = engineer_features(raw)
    X_tr, X_te, y_tr, y_te, feat_names = split_data(df)

    X_tr = X_tr.values
    X_te = X_te.values
    y_tr = y_tr.values
    y_te = y_te.values

    train_loader, test_loader = create_dataloaders(X_tr, y_tr, X_te, y_te)
    model = LSTMModel(input_dim=len(feat_names))
    model = train_lstm(model, train_loader, test_loader)

    preds = predict(model, test_loader)
    print(f"Predictions shape: {preds.shape}")