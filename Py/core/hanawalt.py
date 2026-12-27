from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from core.stripping import estimate_background


def _parabolic_refine(x: np.ndarray, y: np.ndarray, idx: int) -> tuple[float, float]:
    n = len(x)
    if idx <= 0 or idx >= n - 1:
        return float(x[idx]), float(y[idx])

    y0 = float(y[idx - 1])
    y1 = float(y[idx])
    y2 = float(y[idx + 1])
    denom = y0 - 2.0 * y1 + y2
    if denom >= -1e-12:
        return float(x[idx]), y1

    delta = 0.5 * (y0 - y2) / denom
    if abs(delta) > 0.5:
        return float(x[idx]), y1

    step = float(x[idx + 1] - x[idx]) if delta >= 0.0 else float(x[idx] - x[idx - 1])
    tth = float(x[idx]) + delta * step
    peak_y = y1 - 0.25 * (y0 - y2) * delta
    return tth, max(peak_y, y1)


def extract_all_peaks(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    wl_k1: float,
    min_rel_prominence: float = 0.03,
    min_distance_deg: float = 0.16,
) -> list[dict]:
    x = np.asarray(two_theta, dtype=np.float64)
    y = np.asarray(intensity, dtype=np.float64)
    n = len(x)
    if n < 5 or n != len(y):
        return []

    bg = estimate_background(x, y)
    net = np.maximum(y - bg, 0.0)
    max_net = float(np.max(net))
    if max_net <= 0.0:
        return []

    diffs = np.diff(x)
    pos_diffs = diffs[diffs > 0.0]
    step = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 0.02
    distance_pts = max(2, int(round(min_distance_deg / step)))

    dy = np.diff(y)
    noise_sigma = 1.4826 * float(np.median(np.abs(dy - np.median(dy)))) / np.sqrt(2.0)
    prominence_thr = max(max_net * min_rel_prominence, noise_sigma * 6.0, 1e-6)

    peaks_indices, _ = find_peaks(net, prominence=prominence_thr, distance=distance_pts)
    if len(peaks_indices) == 0:
        return []

    extracted = []
    for raw_idx in peaks_indices:
        idx = int(raw_idx)
        tth, net_val = _parabolic_refine(x, net, idx)
        if tth <= 0.0 or tth >= 180.0:
            continue
        sin_th = float(np.sin(np.radians(tth / 2.0)))
        if sin_th <= 0.0:
            continue
        d_spacing = wl_k1 / (2.0 * sin_th)
        extracted.append({
            "two_theta": round(tth, 4),
            "d_spacing": round(float(d_spacing), 4),
            "intensity": round(float(y[idx]), 2),
            "net_intensity": round(float(net_val), 2),
        })

    if not extracted:
        return []

    extracted.sort(key=lambda p: p["net_intensity"], reverse=True)
    top_net = extracted[0]["net_intensity"]
    for p in extracted:
        p["rel_intensity"] = round(float(p["net_intensity"] / top_net), 4) if top_net > 0.0 else 0.0
    return extracted


def extract_top_peaks(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    wl_k1: float,
    num_peaks: int = 9,
) -> list[dict]:
    return extract_all_peaks(two_theta, intensity, wl_k1)[:num_peaks]
