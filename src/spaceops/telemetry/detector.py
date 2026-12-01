"""NASA JPL Telemanom Stacked LSTM + Non-Parametric Dynamic Thresholding (NDT).

Faithful integration of `telemanom/modeling.py` and `telemanom/errors.py`:
- 2-layer stacked LSTM predictor (`layers=[80, 80]`, `dropout=0.3`, `n_predictions=10`)
  with diagonal multi-horizon prediction aggregation and early stopping
- EWMA error smoothing via pandas
- Forward & inverse `ErrorWindow` dynamic threshold search (`z in [2.5, 12.0)`)
- Error buffer sequence grouping (`more_itertools.consecutive_groups`)
- Minimum percent-decrease pruning (`p=0.13`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import more_itertools as mit
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class AnomalySequence:
    channel_id: str
    start_idx: int
    end_idx: int
    max_error: float
    anomaly_score: float
    sequence_type: str  # 'point' or 'contextual'


@dataclass
class DetectorConfig:
    batch_size: int = 70
    window_size: int = 30
    smoothing_perc: float = 0.05
    error_buffer: int = 35
    pruning_pct: float = 0.13
    z_min: float = 2.5
    z_max: float = 12.0
    z_step: float = 0.5
    # Stacked LSTM parameters (from telemanom config.yaml)
    use_lstm: bool = True
    l_s: int = 40
    n_predictions: int = 10
    hidden_layers: Tuple[int, int] = (80, 80)
    dropout: float = 0.3
    epochs: int = 12
    lstm_batch_size: int = 64
    patience: int = 4
    min_delta: float = 0.0003


class TelemanomLSTM(nn.Module):
    """Two-layer stacked LSTM matching telemanom/modeling.py architecture."""

    def __init__(
        self,
        input_dim: int = 1,
        hidden1: int = 80,
        hidden2: int = 80,
        dropout: float = 0.3,
        n_predictions: int = 10,
    ):
        super().__init__()
        self.lstm1 = nn.LSTM(input_dim, hidden1, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden2, n_predictions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm1(x)
        out = self.drop1(out)
        out, _ = self.lstm2(out)
        out = self.drop2(out[:, -1, :])
        return self.fc(out)


def _create_sequences(values: np.ndarray, l_s: int, n_preds: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    limit = len(values) - l_s - n_preds + 1
    for i in range(max(0, limit)):
        xs.append(values[i: i + l_s])
        ys.append(values[i + l_s: i + l_s + n_preds])
    if not xs:
        return np.empty((0, l_s, 1)), np.empty((0, n_preds))
    return np.array(xs, dtype=np.float32)[:, :, None], np.array(ys, dtype=np.float32)


def _aggregate_predictions(y_hat_batch: np.ndarray, n_preds: int) -> np.ndarray:
    """Diagonal aggregation matching telemanom/modeling.py `aggregate_predictions`."""
    agg = []
    for t in range(len(y_hat_batch)):
        start_idx = max(0, t - n_preds)
        y_hat_t = np.flipud(y_hat_batch[start_idx: t + 1]).diagonal()
        agg.append(float(y_hat_t[0]))
    return np.array(agg, dtype=np.float64)


class NonParametricDynamicThresholding:
    def __init__(self, config: DetectorConfig = DetectorConfig()):
        self.config = config

    def predict_lstm_residuals(self, channel_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Trains Telemanom stacked LSTM on nominal prefix and returns (y_hat, raw_errors)."""
        n = len(channel_values)
        l_s = min(self.config.l_s, max(10, n // 10))
        n_preds = min(self.config.n_predictions, max(2, n // 20))

        # Standardize using first 25% (nominal commissioning window)
        train_end = max(l_s + n_preds + 20, int(n * 0.25))
        train_slice = channel_values[:train_end]
        mu = float(np.mean(train_slice))
        sigma = float(np.std(train_slice))
        if sigma < 1e-6:
            sigma = 1.0
        scaled = (channel_values - mu) / sigma

        x_train, y_train = _create_sequences(scaled[:train_end], l_s, n_preds)
        if len(x_train) < 16:
            # Series too short for LSTM windows; use rolling mean fallback
            rolling = pd.Series(channel_values).rolling(window=max(5, l_s // 2), min_periods=1).mean().values
            return rolling, np.abs(channel_values - rolling)

        torch.manual_seed(42)
        split = max(1, int(len(x_train) * 0.8))
        train_ds = TensorDataset(torch.from_numpy(x_train[:split]), torch.from_numpy(y_train[:split]))
        val_x = torch.from_numpy(x_train[split:]) if split < len(x_train) else torch.from_numpy(x_train[:split])
        val_y = torch.from_numpy(y_train[split:]) if split < len(y_train) else torch.from_numpy(y_train[:split])

        loader = DataLoader(train_ds, batch_size=min(self.config.lstm_batch_size, len(train_ds)), shuffle=True)

        model = TelemanomLSTM(
            input_dim=1,
            hidden1=self.config.hidden_layers[0],
            hidden2=self.config.hidden_layers[1],
            dropout=self.config.dropout,
            n_predictions=n_preds,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()

        best_val = float("inf")
        patience_left = self.config.patience
        best_state = None

        for _ in range(self.config.epochs):
            model.train()
            for bx, by in loader:
                optimizer.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_loss = float(criterion(model(val_x), val_y).item())
            if val_loss < best_val - self.config.min_delta:
                best_val = val_loss
                patience_left = self.config.patience
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        # Batch predict across entire stream
        x_all, _ = _create_sequences(scaled, l_s, 1)
        model.eval()
        with torch.no_grad():
            y_hat_mat = model(torch.from_numpy(x_all)).numpy()

        agg_scaled = _aggregate_predictions(y_hat_mat, n_preds)
        y_hat = np.empty(n, dtype=np.float64)
        y_hat[:l_s] = channel_values[:l_s]
        pred_len = min(len(agg_scaled), n - l_s)
        y_hat[l_s: l_s + pred_len] = agg_scaled[:pred_len] * sigma + mu
        if l_s + pred_len < n:
            y_hat[l_s + pred_len:] = channel_values[l_s + pred_len:]

        raw_errors = np.abs(channel_values - y_hat)
        return y_hat, raw_errors

    def smooth_errors(self, raw_errors: np.ndarray) -> np.ndarray:
        """Applies EWMA smoothing matching telemanom/errors.py."""
        span = min(60, max(5, int(len(raw_errors) * self.config.smoothing_perc)))
        e_s = pd.DataFrame(raw_errors).ewm(span=span).mean().values.flatten()
        warmup = min(self.config.l_s, len(e_s) // 10)
        if warmup > 0 and len(e_s) > warmup * 2:
            e_s[:warmup] = float(np.mean(e_s[warmup: warmup * 2]))
        return e_s

    def _find_epsilon(self, e_s: np.ndarray) -> tuple[float, float]:
        """Dynamic threshold search matching ErrorWindow.find_epsilon in errors.py."""
        mean_e = float(np.mean(e_s))
        sd_e = float(np.std(e_s))
        best_z = self.config.z_max
        best_eps = mean_e + best_z * sd_e
        if sd_e < 1e-9 or mean_e < 1e-9:
            return best_eps, best_z

        max_score = -1e9
        buffer = np.arange(1, self.config.error_buffer)

        for z in np.arange(self.config.z_min, self.config.z_max, self.config.z_step):
            eps = mean_e + sd_e * float(z)
            pruned = e_s[e_s < eps]
            if len(pruned) == 0:
                continue

            i_anom = np.argwhere(e_s >= eps).reshape(-1)
            if len(i_anom) == 0:
                continue

            buffered = np.concatenate([i_anom] + [i_anom + b for b in buffer] + [i_anom - b for b in buffer])
            buffered = buffered[(buffered >= 0) & (buffered < len(e_s))]
            buffered = np.sort(np.unique(buffered))

            groups = [list(g) for g in mit.consecutive_groups(buffered)]
            e_seq = [(g[0], g[-1]) for g in groups if g[0] != g[-1]]
            if not e_seq:
                e_seq = [(int(g[0]), int(g[-1])) for g in groups]

            mean_perc_dec = (mean_e - float(np.mean(pruned))) / mean_e
            sd_perc_dec = (sd_e - float(np.std(pruned))) / sd_e
            denom = (len(e_seq) ** 2) + len(buffered)
            score = (mean_perc_dec + sd_perc_dec) / max(1, denom)

            if score >= max_score and len(e_seq) <= 5 and len(buffered) < len(e_s) * 0.5:
                max_score = score
                best_z = float(z)
                best_eps = eps

        return best_eps, best_z

    def _extract_and_prune(
        self,
        e_s: np.ndarray,
        epsilon: float,
        inter_range: float,
    ) -> tuple[np.ndarray, list[tuple[int, int]]]:
        """Compares against epsilon, buffers, groups, and applies p=0.13 pruning."""
        warmup = min(self.config.l_s, len(e_s) // 10)
        i_anom = np.argwhere((e_s >= epsilon) & (e_s > 0.05 * max(inter_range, 1e-6))).reshape(-1)
        i_anom = i_anom[i_anom >= warmup]
        if len(i_anom) == 0:
            return np.array([], dtype=int), []

        buffer = np.arange(1, self.config.error_buffer + 1)
        buffered = np.concatenate([i_anom] + [i_anom + b for b in buffer] + [i_anom - b for b in buffer])
        buffered = np.sort(np.unique(buffered[(buffered >= 0) & (buffered < len(e_s))]))

        non_anom_mask = np.ones(len(e_s), dtype=bool)
        non_anom_mask[buffered] = False
        non_anom_max = float(np.max(e_s[non_anom_mask])) if np.any(non_anom_mask) else 0.0

        groups = [list(g) for g in mit.consecutive_groups(buffered)]
        e_seq = [(int(g[0]), int(g[-1])) for g in groups]

        if not e_seq:
            return np.array([], dtype=int), []

        # Pruning step (matching telemanom/errors.py `prune_anoms`)
        e_seq_max = np.array([float(np.max(e_s[s: e + 1])) for s, e in e_seq])
        sorted_max = np.append(np.sort(e_seq_max)[::-1], [non_anom_max])

        to_remove: list[int] = []
        for i in range(len(sorted_max) - 1):
            denom = sorted_max[i]
            if denom > 1e-9 and (sorted_max[i] - sorted_max[i + 1]) / denom < self.config.pruning_pct:
                matches = np.argwhere(e_seq_max == sorted_max[i]).reshape(-1)
                to_remove.extend(int(m) for m in matches)
            else:
                to_remove = []

        keep_seqs = [seq for idx, seq in enumerate(e_seq) if idx not in set(to_remove)]
        if not keep_seqs:
            return np.array([], dtype=int), []

        keep_indices = np.concatenate([np.arange(s, e + 1) for s, e in keep_seqs])
        return np.sort(np.unique(buffered[np.isin(buffered, keep_indices)])), keep_seqs

    def detect_anomalies(
        self,
        channel_values: np.ndarray,
        channel_id: str,
    ) -> list[AnomalySequence]:
        """Runs Telemanom stacked LSTM + forward/inverse NDT + pruning on one channel."""
        n = len(channel_values)
        if n < 50:
            return []

        if self.config.use_lstm:
            _, raw_errors = self.predict_lstm_residuals(channel_values)
        else:
            window = min(30, max(5, int(n * 0.02)))
            padded = np.pad(channel_values, (window, 0), mode="edge")
            rolling_mean = np.convolve(padded, np.ones(window) / window, mode="valid")[:n]
            raw_errors = np.abs(channel_values - rolling_mean)

        e_s = self.smooth_errors(raw_errors)
        mean_e_s = float(np.mean(e_s))
        sd_e_s = float(np.std(e_s))
        e_s_inv = mean_e_s + (mean_e_s - e_s)

        sd_values = float(np.std(channel_values))
        p95, p05 = np.percentile(channel_values, [95, 5])
        inter_range = float(p95 - p05)

        if not (sd_e_s > 0.05 * sd_values or float(np.max(e_s)) > 0.05 * inter_range) or float(np.max(e_s)) <= 0.05:
            return []

        eps_fwd, _ = self._find_epsilon(e_s)
        eps_inv, _ = self._find_epsilon(e_s_inv)

        idx_fwd, _ = self._extract_and_prune(e_s, eps_fwd, inter_range)
        idx_inv, _ = self._extract_and_prune(e_s_inv, eps_inv, inter_range)

        combined = np.sort(np.unique(np.concatenate([idx_fwd, idx_inv]).astype(int)))
        if len(combined) == 0:
            return []

        groups = [list(g) for g in mit.consecutive_groups(combined)]
        results: list[AnomalySequence] = []
        denom = max(1e-6, mean_e_s + sd_e_s)

        for g in groups:
            s_idx, e_idx = int(g[0]), int(g[-1])
            score_fwd = float(np.max(np.abs(e_s[s_idx: e_idx + 1] - eps_fwd) / denom))
            score_inv = float(np.max(np.abs(e_s_inv[s_idx: e_idx + 1] - eps_inv) / denom))
            score = max(score_fwd, score_inv)
            seq_max = float(np.max(e_s[s_idx: e_idx + 1]))
            seq_type = "point" if (e_idx - s_idx) <= (2 * self.config.error_buffer + 3) and score > 2.0 else "contextual"
            results.append(
                AnomalySequence(
                    channel_id=channel_id,
                    start_idx=s_idx,
                    end_idx=e_idx,
                    max_error=round(seq_max, 4),
                    anomaly_score=round(score, 2),
                    sequence_type=seq_type,
                )
            )
        return results
