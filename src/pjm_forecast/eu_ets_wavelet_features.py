from __future__ import annotations

from math import log, sqrt

import numpy as np
import pandas as pd


WAVELET_FEATURE_COLUMNS = [
    "wavelet_denoised_y",
    "wavelet_residual_y",
    "wavelet_detail_energy_y",
    "wavelet_trend_slope_y",
]


def _soft_threshold(values: np.ndarray, threshold: float) -> np.ndarray:
    if threshold <= 0.0:
        return values.copy()
    return np.sign(values) * np.maximum(np.abs(values) - threshold, 0.0)


def _haar_decompose(values: np.ndarray, level: int) -> tuple[np.ndarray, list[np.ndarray]]:
    approximation = values.astype(float, copy=True)
    details: list[np.ndarray] = []
    root_two = sqrt(2.0)
    for _ in range(level):
        pairs = approximation.reshape(-1, 2)
        left = pairs[:, 0]
        right = pairs[:, 1]
        details.append((left - right) / root_two)
        approximation = (left + right) / root_two
    return approximation, details


def _haar_reconstruct(approximation: np.ndarray, details: list[np.ndarray]) -> np.ndarray:
    reconstructed = approximation.astype(float, copy=True)
    root_two = sqrt(2.0)
    for detail in reversed(details):
        left = (reconstructed + detail) / root_two
        right = (reconstructed - detail) / root_two
        merged = np.empty(left.size * 2, dtype=float)
        merged[0::2] = left
        merged[1::2] = right
        reconstructed = merged
    return reconstructed


def haar_wavelet_tail_features(
    values: np.ndarray | pd.Series | list[float],
    *,
    level: int = 3,
    threshold_scale: float = 1.0,
) -> dict[str, float]:
    """Return leakage-safe wavelet features for a single historical window."""

    if level < 1:
        raise ValueError("level must be positive.")
    series = pd.Series(values, dtype="float64").dropna()
    minimum_length = 2**level
    if len(series) < minimum_length:
        return {column: np.nan for column in WAVELET_FEATURE_COLUMNS}

    usable_length = len(series) - (len(series) % minimum_length)
    window = series.iloc[-usable_length:].to_numpy(dtype=float)
    approximation, details = _haar_decompose(window, level)
    all_details = np.concatenate(details) if details else np.array([], dtype=float)
    detail_energy = float(np.mean(all_details**2)) if all_details.size else 0.0

    finest = details[0] if details else np.array([], dtype=float)
    if finest.size:
        sigma = float(np.median(np.abs(finest - np.median(finest))) / 0.6745) if finest.size > 1 else 0.0
        threshold = float(threshold_scale * sigma * sqrt(2.0 * log(max(len(window), 2))))
    else:
        threshold = 0.0
    denoised_details = [_soft_threshold(detail, threshold) for detail in details]
    denoised = _haar_reconstruct(approximation, denoised_details)

    denoised_last = float(denoised[-1])
    raw_last = float(window[-1])
    denoised_prev = float(denoised[-2]) if len(denoised) >= 2 else denoised_last
    return {
        "wavelet_denoised_y": denoised_last,
        "wavelet_residual_y": raw_last - denoised_last,
        "wavelet_detail_energy_y": detail_energy,
        "wavelet_trend_slope_y": denoised_last - denoised_prev,
    }


def add_rolling_wavelet_features(
    frame: pd.DataFrame,
    *,
    price_column: str = "y",
    window: int = 32,
    level: int = 3,
    threshold_scale: float = 1.0,
) -> pd.DataFrame:
    """Append wavelet features computed only from each row's visible history."""

    if price_column not in frame.columns:
        raise ValueError(f"price column {price_column!r} is missing.")
    if window < 2**level:
        raise ValueError("window must be at least 2 ** level.")

    out = frame.copy()
    values = out[price_column].astype(float).to_numpy()
    feature_rows: list[dict[str, float]] = []
    for row_index in range(len(out)):
        start = max(0, row_index - window + 1)
        feature_rows.append(
            haar_wavelet_tail_features(
                values[start : row_index + 1],
                level=level,
                threshold_scale=threshold_scale,
            )
        )
    features = pd.DataFrame(feature_rows, index=out.index)
    for column in WAVELET_FEATURE_COLUMNS:
        out[column] = features[column]
    return out
