import numpy as np


def estimate_background(two_theta: np.ndarray, intensity: np.ndarray, half_width_deg: float = 0.8) -> np.ndarray:
    y = np.asarray(intensity, dtype=np.float64)
    n = len(y)
    if n < 5:
        return np.zeros_like(y)

    x = np.asarray(two_theta, dtype=np.float64)
    diffs = np.diff(x)
    positive_diffs = diffs[diffs > 0.0]
    step = float(np.median(positive_diffs)) if len(positive_diffs) > 0 else 0.02
    iterations = max(8, min(n // 4, int(round(half_width_deg / step))))

    y_pos = np.maximum(y, 0.0)
    v = np.log(np.log(np.sqrt(y_pos + 1.0) + 1.0) + 1.0)

    for m in range(iterations, 0, -1):
        avg = 0.5 * (v[:-2 * m] + v[2 * m:])
        v[m:-m] = np.minimum(v[m:-m], avg)

    bg = (np.exp(np.exp(v) - 1.0) - 1.0) ** 2 - 1.0
    return np.clip(bg, 0.0, y_pos)


def rachinger_correction(two_theta: np.ndarray, intensity: np.ndarray, wl_k1: float, wl_k2: float) -> np.ndarray:
    x = np.asarray(two_theta, dtype=np.float64)
    y = np.asarray(intensity, dtype=np.float64)
    n = len(x)
    if n < 2:
        return np.clip(y, 0.0, None)

    bg = estimate_background(x, y)
    sig = np.maximum(y - bg, 0.0)

    theta_rad = np.radians(x / 2.0)
    sin_val = np.clip((wl_k1 / wl_k2) * np.sin(theta_rad), -1.0, 1.0)
    two_theta_shifted = np.degrees(np.arcsin(sin_val)) * 2.0

    idx = np.searchsorted(x, two_theta_shifted, side="right") - 1
    in_bounds = (idx >= 0) & (idx < n - 1)
    safe_idx = np.clip(idx, 0, n - 2)
    denom = x[safe_idx + 1] - x[safe_idx]
    safe_denom = np.where(denom > 0.0, denom, 1.0)
    frac = np.where(denom > 0.0, (two_theta_shifted - x[safe_idx]) / safe_denom, 0.0)

    i_clean = np.empty(n, dtype=np.float64)
    ratio = 0.5

    for i in range(n):
        if not in_bounds[i]:
            i_clean[i] = sig[i]
            continue

        j = int(safe_idx[i])
        f = float(frac[i])

        if j + 1 < i:
            i_ka1_prev = i_clean[j] + f * (i_clean[j + 1] - i_clean[j])
            val = sig[i] - ratio * i_ka1_prev
        elif j + 1 == i:
            val = (sig[i] - ratio * (1.0 - f) * i_clean[j]) / (1.0 + ratio * f)
        else:
            val = sig[i]

        i_clean[i] = val if val > 0.0 else 0.0

    return np.clip(bg + i_clean, 0.0, None)
