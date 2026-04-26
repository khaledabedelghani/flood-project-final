from pathlib import Path
import json
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
)


SEED = 42
SEQ_LEN = 96
BATCH_SIZE = 512
EPOCHS = 20
LEARNING_RATE = 1e-3
PATIENCE = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SequenceDataset(Dataset):
    def __init__(self, npz_path: Path):
        data = np.load(npz_path)
        self.X_seq = data["X_seq"].astype(np.float32)
        self.X_static = data["X_static"].astype(np.float32)
        self.y = data["y"].astype(np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X_seq[idx]),
            torch.from_numpy(self.X_static[idx]),
            torch.tensor(self.y[idx], dtype=torch.float32),
        )


class SequenceCNN(nn.Module):
    def __init__(self, seq_channels: int, static_dim: int):
        super().__init__()

        self.seq_branch = nn.Sequential(
            nn.Conv1d(seq_channels, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(32),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(0.15),

            nn.Conv1d(64, 96, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(96),

            nn.Conv1d(96, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.AdaptiveAvgPool1d(1),
        )

        self.static_branch = nn.Sequential(
            nn.Linear(static_dim, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.10),
        )

        self.head = nn.Sequential(
            nn.Linear(128 + 32, 96),
            nn.ReLU(),
            nn.BatchNorm1d(96),
            nn.Dropout(0.20),

            nn.Linear(96, 32),
            nn.ReLU(),
            nn.Dropout(0.10),

            nn.Linear(32, 1),
        )

    def forward(self, x_seq, x_static):
        # x_seq: (B, T, C) -> Conv1d expects (B, C, T)
        x_seq = x_seq.transpose(1, 2)
        seq_feat = self.seq_branch(x_seq).squeeze(-1)

        static_feat = self.static_branch(x_static)

        fused = torch.cat([seq_feat, static_feat], dim=1)
        logits = self.head(fused).squeeze(1)
        return logits


def fill_nan_with_train_means(train_arr, other_arrs):
    train_copy = train_arr.copy()
    train_means = np.nanmean(train_copy, axis=0)
    train_means = np.where(np.isnan(train_means), 0.0, train_means)

    train_inds = np.where(np.isnan(train_copy))
    train_copy[train_inds] = np.take(train_means, train_inds[1])

    filled_others = []
    for arr in other_arrs:
        arr_copy = arr.copy()
        inds = np.where(np.isnan(arr_copy))
        arr_copy[inds] = np.take(train_means, inds[1])
        filled_others.append(arr_copy)

    return train_copy, filled_others, train_means


def load_npz(npz_path: Path):
    data = np.load(npz_path)
    X_seq = data["X_seq"].astype(np.float32)
    X_static = data["X_static"].astype(np.float32)
    y = data["y"].astype(np.float32)
    return X_seq, X_static, y


def compute_pos_weight(y_train: np.ndarray) -> float:
    pos = float((y_train == 1).sum())
    neg = float((y_train == 0).sum())
    return neg / max(pos, 1.0)


def get_scores(model, loader):
    model.eval()
    all_probs = []
    all_targets = []

    with torch.no_grad():
        for x_seq, x_static, y in loader:
            x_seq = x_seq.to(DEVICE)
            x_static = x_static.to(DEVICE)

            logits = model(x_seq, x_static)
            probs = torch.sigmoid(logits).cpu().numpy()

            all_probs.append(probs)
            all_targets.append(y.numpy())

    probs = np.concatenate(all_probs)
    targets = np.concatenate(all_targets)
    return probs, targets


def compute_metrics(y_true, y_score, threshold):
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    y_pred = (y_score >= threshold).astype(int)

    metrics = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, y_score),
        "roc_auc": roc_auc_score(y_true, y_score),
        "positive_predictions": int(y_pred.sum()),
        "positive_true": int((y_true == 1).sum()),
        "rows": int(len(y_true)),
    }
    return metrics


def find_best_threshold(y_true, y_score):
    best = None

    for threshold in np.arange(0.20, 0.951, 0.01):
        threshold = float(round(threshold, 3))
        metrics = compute_metrics(y_true, y_score, threshold)

        row = {
            "threshold": threshold,
            **metrics,
        }

        key = (row["f1"], row["precision"], row["recall"])
        if best is None or key > (best["f1"], best["precision"], best["recall"]):
            best = row

    return best


def main():
    set_seed()

    project_root = Path(__file__).resolve().parents[2]
    seq_dir = project_root / "data" / "processed" / "sequence_v1"
    results_dir = project_root / "data" / "results"
    models_dir = project_root / "models"

    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    train_npz = seq_dir / "train_sequence_v1.npz"
    val_npz = seq_dir / "validation_sequence_v1.npz"
    test_npz = seq_dir / "test_sequence_v1.npz"

    print("Loading sequence datasets ...", flush=True)
    X_seq_train, X_static_train, y_train = load_npz(train_npz)
    X_seq_val, X_static_val, y_val = load_npz(val_npz)
    X_seq_test, X_static_test, y_test = load_npz(test_npz)

    # Fill NaN in static with train means
    X_static_train, [X_static_val, X_static_test], static_means = fill_nan_with_train_means(
        X_static_train,
        [X_static_val, X_static_test],
    )

    # Fill sequence NaN/inf with 0
    X_seq_train = np.nan_to_num(X_seq_train, nan=0.0, posinf=0.0, neginf=0.0)
    X_seq_val = np.nan_to_num(X_seq_val, nan=0.0, posinf=0.0, neginf=0.0)
    X_seq_test = np.nan_to_num(X_seq_test, nan=0.0, posinf=0.0, neginf=0.0)

    # Save prepared arrays
    train_prepared = seq_dir / "train_sequence_v1_prepared.npz"
    val_prepared = seq_dir / "validation_sequence_v1_prepared.npz"
    test_prepared = seq_dir / "test_sequence_v1_prepared.npz"

    np.savez_compressed(train_prepared, X_seq=X_seq_train, X_static=X_static_train, y=y_train)
    np.savez_compressed(val_prepared, X_seq=X_seq_val, X_static=X_static_val, y=y_val)
    np.savez_compressed(test_prepared, X_seq=X_seq_test, X_static=X_static_test, y=y_test)

    train_ds = SequenceDataset(train_prepared)
    val_ds = SequenceDataset(val_prepared)
    test_ds = SequenceDataset(test_prepared)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    pos_weight_value = compute_pos_weight(y_train)
    print(f"Positive class weight: {pos_weight_value:.4f}", flush=True)

    model = SequenceCNN(seq_channels=4, static_dim=10).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_value], dtype=torch.float32, device=DEVICE)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_f1 = -1.0
    best_state = None
    best_threshold = 0.5
    patience_counter = 0

    history_rows = []

    print(f"Training on device: {DEVICE}", flush=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []

        for x_seq, x_static, y in train_loader:
            x_seq = x_seq.to(DEVICE)
            x_static = x_static.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()
            logits = model(x_seq, x_static)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        avg_train_loss = float(np.mean(train_losses))

        val_probs, val_targets = get_scores(model, val_loader)
        best_val = find_best_threshold(val_targets.astype(int), val_probs)

        history_rows.append({
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_threshold": best_val["threshold"],
            "val_precision": best_val["precision"],
            "val_recall": best_val["recall"],
            "val_f1": best_val["f1"],
            "val_pr_auc": best_val["pr_auc"],
            "val_roc_auc": best_val["roc_auc"],
        })

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={avg_train_loss:.6f} | "
            f"val_f1={best_val['f1']:.6f} | "
            f"val_precision={best_val['precision']:.6f} | "
            f"val_recall={best_val['recall']:.6f} | "
            f"val_pr_auc={best_val['pr_auc']:.6f} | "
            f"val_roc_auc={best_val['roc_auc']:.6f} | "
            f"thr={best_val['threshold']:.3f}",
            flush=True
        )

        if best_val["f1"] > best_val_f1:
            best_val_f1 = best_val["f1"]
            best_threshold = best_val["threshold"]
            best_state = {
                "model_state_dict": model.state_dict(),
                "best_threshold": best_threshold,
                "best_val_f1": best_val_f1,
                "pos_weight": pos_weight_value,
                "static_means": static_means.tolist(),
            }
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print("Early stopping triggered.", flush=True)
            break

    if best_state is None:
        raise ValueError("No best model state was saved.")

    model.load_state_dict(best_state["model_state_dict"])

    val_probs, val_targets = get_scores(model, val_loader)
    test_probs, test_targets = get_scores(model, test_loader)

    val_metrics = compute_metrics(val_targets.astype(int), val_probs, best_threshold)
    test_metrics = compute_metrics(test_targets.astype(int), test_probs, best_threshold)

    val_row = {"split": "validation", "threshold": best_threshold, **val_metrics}
    test_row = {"split": "test", "threshold": best_threshold, **test_metrics}

    metrics_df = pd.DataFrame([val_row, test_row])
    history_df = pd.DataFrame(history_rows)

    model_path = models_dir / "sequence_cnn_v1.pt"
    config_path = models_dir / "sequence_cnn_v1_config.json"
    metrics_path = results_dir / "sequence_cnn_v1_metrics.csv"
    history_path = results_dir / "sequence_cnn_v1_training_history.csv"

    torch.save(best_state, model_path)
    metrics_df.to_csv(metrics_path, index=False)
    history_df.to_csv(history_path, index=False)

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seq_len": 96,
                "seq_channels": 4,
                "static_dim": 10,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "epochs_requested": EPOCHS,
                "best_threshold": best_threshold,
                "best_val_f1": best_val_f1,
                "device": DEVICE,
            },
            f,
            indent=2,
        )

    print("\n✅ Sequence CNN v1 trained successfully.", flush=True)
    print(f"Saved model to: {model_path}", flush=True)
    print(f"Saved config to: {config_path}", flush=True)
    print(f"Saved metrics to: {metrics_path}", flush=True)
    print(f"Saved training history to: {history_path}", flush=True)
    print("\nFinal metrics:", flush=True)
    print(metrics_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()