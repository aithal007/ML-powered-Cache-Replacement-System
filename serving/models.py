"""PyTorch LSTM & LightGBM cache reuse-distance models and training pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

FEATURE_COLUMNS: List[str] = [
    "recency",
    "frequency",
    "log_recency",
    "log_frequency",
    "interval_variance",
    "avg_interval",
    "age",
    "recent_access_rate",
]


class CacheReuseLSTM(nn.Module):
    """PyTorch 2-layer LSTM (128 -> 64 -> 32 -> 1) for cache reuse-distance prediction."""

    def __init__(self, input_dim: int = 8) -> None:
        super().__init__()
        self.lstm1 = nn.LSTM(input_dim, 128, batch_first=True)
        self.drop1 = nn.Dropout(0.15)
        self.lstm2 = nn.LSTM(128, 64, batch_first=True)
        self.drop2 = nn.Dropout(0.15)
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm1(x)
        out = torch.relu(out)
        out = self.drop1(out)
        out, _ = self.lstm2(out)
        out = torch.relu(out[:, -1, :])
        out = self.drop2(out)
        return self.fc(out).squeeze(-1)


def compute_8_features_from_trace(trace: Sequence[int | str]) -> pd.DataFrame:
    """Compute the 8 temporal behavioral features and ground-truth reuse distances."""
    n = len(trace)
    next_access: Dict[int | str, int] = {}
    reuse_distances = np.empty(n, dtype=np.float32)

    for i in range(n - 1, -1, -1):
        bid = trace[i]
        if bid in next_access:
            reuse_distances[i] = float(next_access[bid] - i)
        else:
            reuse_distances[i] = float(n * 2)
        next_access[bid] = i

    last_seen: Dict[int | str, int] = {}
    first_seen: Dict[int | str, int] = {}
    frequency: Dict[int | str, int] = {}
    recent_times: Dict[int | str, List[int]] = {}
    # Running Welford-style interval tracking for O(1) mean/variance
    interval_count: Dict[int | str, int] = {}
    interval_mean: Dict[int | str, float] = {}
    interval_m2: Dict[int | str, float] = {}

    rows = np.empty((n, 9), dtype=np.float32)
    for i, bid in enumerate(trace):
        prev = last_seen.get(bid)
        recency = float(i - prev) if prev is not None else float(i + n)
        freq = frequency.get(bid, 0) + 1
        frequency[bid] = freq

        if prev is not None:
            gap = float(i - prev)
            c = interval_count.get(bid, 0) + 1
            interval_count[bid] = c
            old_m = interval_mean.get(bid, 0.0)
            new_m = old_m + (gap - old_m) / c
            interval_mean[bid] = new_m
            interval_m2[bid] = interval_m2.get(bid, 0.0) + (gap - old_m) * (gap - new_m)

        if freq >= 3 and interval_count.get(bid, 0) >= 1:
            cnt = interval_count[bid]
            avg_int = interval_mean[bid]
            int_var = interval_m2[bid] / cnt if cnt > 1 else 0.0
        else:
            int_var = 0.0
            avg_int = recency if recency > 0 else float(n)

        if bid not in first_seen:
            first_seen[bid] = i
        age = float(i - first_seen[bid])

        hist = recent_times.setdefault(bid, [])
        hist.append(i)
        window_start = i - min(100, i)
        while hist and hist[0] < window_start:
            hist.pop(0)
        recent_rate = float(len(hist))

        rows[i] = (
            recency,
            float(freq),
            math.log1p(max(recency, 0.0)),
            math.log1p(freq),
            float(int_var),
            float(avg_int),
            age,
            recent_rate,
            reuse_distances[i],
        )
        last_seen[bid] = i

    return pd.DataFrame(rows, columns=FEATURE_COLUMNS + ["reuse_distance"])


def train_serving_models(
    project_root: Path,
    target_trace_size: int = 100_000,
    epochs: int = 8,
    seed: int = 42,
) -> Dict[str, float]:
    """Train LightGBM, Random Forest, and PyTorch LSTM on 100K+ Azure LLM accesses."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    csv_path = project_root / "AzureLLMInferenceTrace_code.csv"
    df_raw = pd.read_csv(csv_path)
    original_blocks = df_raw["ContextTokens"].tolist()
    unique_blocks = np.unique(original_blocks)
    block_freq = pd.Series(original_blocks).value_counts()
    hot_th = block_freq.quantile(0.8)
    warm_th = block_freq.quantile(0.5)
    hot_blocks = block_freq[block_freq >= hot_th].index.tolist()
    warm_blocks = block_freq[(block_freq < hot_th) & (block_freq >= warm_th)].index.tolist()
    cold_blocks = block_freq[block_freq < warm_th].index.tolist()

    rng = np.random.default_rng(seed)
    trace = list(original_blocks)
    last_b = None
    while len(trace) < target_trace_size:
        r = rng.random()
        if last_b is not None and r < 0.25:
            trace.append(last_b)
        elif r < 0.60 and hot_blocks:
            last_b = hot_blocks[int(rng.integers(0, len(hot_blocks)))]
            trace.append(last_b)
        elif r < 0.85 and warm_blocks:
            last_b = warm_blocks[int(rng.integers(0, len(warm_blocks)))]
            trace.append(last_b)
        else:
            pool = cold_blocks if cold_blocks else list(unique_blocks)
            last_b = pool[int(rng.integers(0, len(pool)))]
            trace.append(last_b)

    feat_df = compute_8_features_from_trace(trace)
    split = int(len(feat_df) * 0.8)
    train_df = feat_df.iloc[:split]

    X = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = train_df["reuse_distance"].to_numpy(dtype=np.float32)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=seed)

    # 1. LightGBM
    lgbm_model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=250,
        learning_rate=0.05,
        max_depth=8,
        num_leaves=64,
        min_child_samples=10,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )
    lgbm_model.fit(X_train, y_train)
    rmse_lgbm = float(np.sqrt(mean_squared_error(y_val, lgbm_model.predict(X_val))))

    # 2. Random Forest (lightweight footprint)
    rf_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=8,
        min_samples_split=10,
        random_state=seed,
        n_jobs=1,
    )
    rf_model.fit(X_train, y_train)
    rmse_rf = float(np.sqrt(mean_squared_error(y_val, rf_model.predict(X_val))))

    # 3. PyTorch LSTM
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train).astype(np.float32)
    X_va_sc = scaler.transform(X_val).astype(np.float32)

    # Log-scale target stabilizes LSTM regression convergence
    y_tr_log = np.log1p(np.maximum(y_train, 0.0)).astype(np.float32)
    lstm_model = CacheReuseLSTM(input_dim=len(FEATURE_COLUMNS))
    opt = torch.optim.AdamW(lstm_model.parameters(), lr=2e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_sc[:, None, :]), torch.from_numpy(y_tr_log)),
        batch_size=512,
        shuffle=True,
    )
    lstm_model.train()
    for _ in range(epochs):
        for bx, by in loader:
            opt.zero_grad(set_to_none=True)
            pred = lstm_model(bx)
            loss = loss_fn(pred, by)
            loss.backward()
            opt.step()

    lstm_model.eval()
    with torch.inference_mode():
        va_log_pred = lstm_model(torch.from_numpy(X_va_sc[:, None, :])).numpy()
    va_pred = np.expm1(np.clip(va_log_pred, 0.0, 20.0))
    rmse_lstm = float(np.sqrt(mean_squared_error(y_val, va_pred)))

    artifacts_dir = project_root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(lgbm_model, artifacts_dir / "cache_model_lgbm.pkl")
    joblib.dump(rf_model, artifacts_dir / "cache_model_rf.pkl")
    joblib.dump(scaler, artifacts_dir / "cache_model_lstm_scaler.pkl")
    torch.save(lstm_model.state_dict(), artifacts_dir / "cache_model_lstm.pt")

    metrics = {
        "trace_accesses": int(len(trace)),
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "rmse_lgbm": round(rmse_lgbm, 2),
        "rmse_rf": round(rmse_rf, 2),
        "rmse_lstm": round(rmse_lstm, 2),
    }
    with open(artifacts_dir / "serving_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(train_serving_models(root), indent=2))
