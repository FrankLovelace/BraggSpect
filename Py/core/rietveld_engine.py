from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.stats import pearsonr
from numpy.polynomial.chebyshev import Chebyshev


def _metric_tensor_inv(a, b, c, alpha, beta, gamma) -> np.ndarray | None:
    if any(v is None or not np.isfinite(v) for v in (a, b, c, alpha, beta, gamma)):
        return None
    if a <= 0.0 or b <= 0.0 or c <= 0.0:
        return None
    if not (0.0 < alpha < 180.0 and 0.0 < beta < 180.0 and 0.0 < gamma < 180.0):
        return None

    ar, br, gr = np.radians([alpha, beta, gamma])
    G = np.array([
        [a**2, a * b * np.cos(gr), a * c * np.cos(br)],
        [a * b * np.cos(gr), b**2, b * c * np.cos(ar)],
        [a * c * np.cos(br), b * c * np.cos(ar), c**2],
    ], dtype=np.float64)

    det = float(np.linalg.det(G))
    if not np.isfinite(det) or det <= 1e-6:
        return None
    return np.linalg.inv(G)


def generate_hkl_reflections(
    a, b, c, alpha, beta, gamma, wl, tth_max
) -> tuple[np.ndarray, np.ndarray]:
    G_inv = _metric_tensor_inv(a, b, c, alpha, beta, gamma)
    if G_inv is None:
        return np.array([]), np.array([])

    tth_cap = min(float(tth_max), 179.9)
    max_sin_th = float(np.sin(np.radians(tth_cap / 2.0)))
    max_inv_d2 = (2.0 * max_sin_th / wl) ** 2

    limit = min(int(np.ceil(2.0 * max(a, b, c) * max_sin_th / wl)) + 1, 20)
    r = np.arange(-limit, limit + 1, dtype=np.float64)
    h, k, l = np.meshgrid(r, r, r, indexing="ij")
    hkl = np.stack((h.ravel(), k.ravel(), l.ravel()), axis=1)
    hkl = hkl[np.any(hkl != 0.0, axis=1)]

    inv_d2 = np.sum((hkl @ G_inv) * hkl, axis=1)
    valid = (inv_d2 > 0.0) & (inv_d2 <= max_inv_d2)
    if not np.any(valid):
        return np.array([]), np.array([])

    d_vals = np.round(1.0 / np.sqrt(inv_d2[valid]), 4)
    d_arr, counts = np.unique(d_vals, return_counts=True)
    sin_th = wl / (2.0 * d_arr)
    mask = (sin_th > 0.0) & (sin_th <= 1.0)
    if not np.any(mask):
        return np.array([]), np.array([])

    tth = np.degrees(np.arcsin(sin_th[mask])) * 2.0
    mult = counts[mask].astype(np.float64)
    order = np.argsort(tth)
    return tth[order], mult[order]


def _caglioti_fwhm(tth_deg: np.ndarray, U, V, W) -> np.ndarray:
    th = np.radians(tth_deg / 2.0)
    tan_th = np.tan(th)
    return np.sqrt(np.clip(U * tan_th**2 + V * tan_th + W, 1e-8, None))


def _lp_correction(tth_deg: np.ndarray) -> np.ndarray:
    th = np.radians(tth_deg / 2.0)
    cos2th = np.cos(np.radians(tth_deg))
    lp = (1.0 + cos2th**2) / np.clip(np.sin(th)**2 * np.cos(th), 1e-10, None)
    max_lp = float(lp.max())
    return lp / max_lp if max_lp > 0.0 else lp


def _build_unscaled_pattern(
    x_exp: np.ndarray,
    tth_arr: np.ndarray,
    mult_arr: np.ndarray,
    zero: float = 0.0,
    U: float = 0.01,
    V: float = -0.01,
    W: float = 0.04,
    eta: float = 0.3,
) -> np.ndarray:
    if len(tth_arr) == 0:
        return np.zeros_like(x_exp, dtype=np.float64)

    centers = tth_arr + zero
    x_min, x_max = float(x_exp[0]), float(x_exp[-1])
    in_range = (centers >= x_min - 2.0) & (centers <= x_max + 2.0)
    if not np.any(in_range):
        return np.zeros_like(x_exp, dtype=np.float64)

    tth_sel = tth_arr[in_range]
    centers_sel = centers[in_range]
    weights_sel = mult_arr[in_range] * _lp_correction(tth_sel)
    fwhm_sel = _caglioti_fwhm(tth_sel, U, V, W)
    sigma_sel = fwhm_sel / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    half_fwhm_sel = fwhm_sel / 2.0

    y_sim = np.zeros_like(x_exp, dtype=np.float64)
    chunk_size = 128
    for start in range(0, len(centers_sel), chunk_size):
        end = start + chunk_size
        dx = x_exp[np.newaxis, :] - centers_sel[start:end, np.newaxis]
        sig = sigma_sel[start:end, np.newaxis]
        hf = half_fwhm_sel[start:end, np.newaxis]
        w = weights_sel[start:end, np.newaxis]

        G = np.exp(-(dx * dx) / (2.0 * sig * sig))
        L = 1.0 / (1.0 + (dx / hf) ** 2)
        y_sim += np.sum(w * (eta * L + (1.0 - eta) * G), axis=0)

    peak = float(y_sim.max())
    return y_sim / peak if peak > 0.0 else y_sim


def _estimate_zero_and_scale(
    x_exp: np.ndarray,
    y_exp: np.ndarray,
    tth_arr: np.ndarray,
    mult_arr: np.ndarray,
) -> tuple[float, float]:
    if len(tth_arr) == 0:
        return 0.0, max(float(np.max(y_exp)), 1.0)

    offsets = np.arange(-0.5, 0.51, 0.02)
    best_offset = 0.0
    best_corr = -np.inf

    y_mean = float(np.mean(y_exp))
    y_centered = y_exp - y_mean
    y_norm = float(np.linalg.norm(y_centered))

    if y_norm > 0.0:
        for offset in offsets:
            y_sim = _build_unscaled_pattern(x_exp, tth_arr, mult_arr, zero=float(offset))
            s_centered = y_sim - float(np.mean(y_sim))
            s_norm = float(np.linalg.norm(s_centered))
            if s_norm == 0.0:
                continue
            corr = float(np.dot(y_centered, s_centered) / (y_norm * s_norm))
            if corr > best_corr:
                best_corr = corr
                best_offset = float(offset)

    bg_est = float(np.percentile(y_exp, 5))
    y_exp_c = y_exp - bg_est
    y_sim = _build_unscaled_pattern(x_exp, tth_arr, mult_arr, zero=best_offset)

    denom = float(np.dot(y_sim, y_sim))
    scale0 = float(np.dot(y_exp_c, y_sim)) / denom if denom > 0.0 else float(np.max(y_exp))
    scale0 = max(scale0, 1.0)

    return best_offset, scale0


def _count_exp_peaks(y_exp: np.ndarray) -> int:
    noise = float(np.percentile(y_exp, 25))
    height_thr = noise + (float(y_exp.max()) - noise) * 0.05
    peaks, _ = find_peaks(y_exp, height=height_thr, distance=5)
    return max(len(peaks), 1)


def _intensity_correlation(
    x_exp: np.ndarray,
    y_signal: np.ndarray,
    tth_theor: np.ndarray,
    theor_weight: np.ndarray,
    window: float = 0.15,
) -> float:
    tw, ew = [], []
    for i, tth_c in enumerate(tth_theor):
        mask = (x_exp >= tth_c - window) & (x_exp <= tth_c + window)
        if mask.any():
            tw.append(theor_weight[i])
            ew.append(float(np.max(y_signal[mask])))
    if len(tw) < 3:
        return 0.0
    if np.std(tw) == 0.0 or np.std(ew) == 0.0:
        return 0.0
    r, _ = pearsonr(tw, ew)
    return 0.0 if np.isnan(r) else max(0.0, float(r))


def _density_penalty(n_theor: int, n_exp: int, k: float = 0.5) -> float:
    ratio = max(1.0, n_theor / n_exp)
    return float(1.0 / (1.0 + k * np.log(ratio)))


def composite_fom(
    r_wp: float,
    r_exp: float,
    i_corr: float,
    density: float,
    w_gof: float = 0.50,
    w_corr: float = 0.30,
    w_density: float = 0.20,
) -> float:
    gof = r_wp / max(r_exp, 0.1)
    gof_score = min(1.0 / max(gof, 0.1), 1.0)
    return float((w_gof * gof_score + w_corr * i_corr + w_density * density) * 100.0)


def refine_candidate(
    x_exp: np.ndarray,
    y_exp: np.ndarray,
    lattice: dict,
    anode_wl: float,
    cell_tolerance: float = 0.03,
    n_bg_terms: int = 4,
) -> tuple[float, list, list, dict]:
    try:
        a0 = float(lattice["a"])
        b0 = float(lattice["b"])
        c0 = float(lattice["c"])
        al = float(lattice.get("alpha", 90.0))
        be = float(lattice.get("beta", 90.0))
        ga = float(lattice.get("gamma", 90.0))
    except (KeyError, TypeError, ValueError):
        return 999.0, [], [], {"error": "invalid lattice", "fom": 0.0}

    if _metric_tensor_inv(a0, b0, c0, al, be, ga) is None:
        return 999.0, [], [], {"error": "degenerate lattice", "fom": 0.0}

    x_exp = np.asarray(x_exp, dtype=np.float64)
    y_exp = np.asarray(y_exp, dtype=np.float64)
    if len(x_exp) < 10 or len(x_exp) != len(y_exp):
        return 999.0, [], [], {"error": "invalid spectrum", "fom": 0.0}

    x_min, x_max = float(x_exp[0]), float(x_exp[-1])
    if x_max <= x_min:
        return 999.0, [], [], {"error": "invalid 2theta range", "fom": 0.0}

    x_norm = 2.0 * (x_exp - x_min) / (x_max - x_min) - 1.0

    n_exp_peaks = _count_exp_peaks(y_exp)
    weights = 1.0 / np.maximum(y_exp, 1.0)
    sqrt_weights = np.sqrt(weights)
    weighted_y2_sum = float(np.sum(weights * y_exp**2))
    if weighted_y2_sum <= 0.0:
        return 999.0, [], [], {"error": "zero intensity spectrum", "fom": 0.0}

    tth_arr0, mult_arr0 = generate_hkl_reflections(a0, b0, c0, al, be, ga, anode_wl, x_max + 2.0)
    if len(tth_arr0) == 0:
        return 999.0, [], [], {"error": "no reflections in range", "fom": 0.0}

    cache = {
        "cell": (a0, b0, c0),
        "tth": tth_arr0,
        "mult": mult_arr0,
    }

    zero_est, scale_est = _estimate_zero_and_scale(x_exp, y_exp, tth_arr0, mult_arr0)
    bg0 = float(np.percentile(y_exp, 5))
    bg_bound = max(5000.0, float(np.max(y_exp)) * 2.0)
    scale_hi = max(scale_est * 5.0, float(np.max(y_exp)) * 5.0, 10.0)

    def _ycalc(p: np.ndarray) -> np.ndarray:
        a, b, c, zero, scale, U, V, W, eta = p[:9]
        bg = p[9:]

        if not np.allclose([a, b, c], cache["cell"], rtol=1e-5):
            t, m = generate_hkl_reflections(a, b, c, al, be, ga, anode_wl, x_max + 2.0)
            cache["cell"] = (float(a), float(b), float(c))
            cache["tth"] = t
            cache["mult"] = m

        bg_curve = Chebyshev(bg)(x_norm)
        if len(cache["tth"]) == 0:
            return bg_curve

        y_sim = _build_unscaled_pattern(x_exp, cache["tth"], cache["mult"], zero, U, V, W, eta)
        return y_sim * scale + bg_curve

    def objective(p):
        return (y_exp - _ycalc(p)) * sqrt_weights

    lo = [
        a0 * (1.0 - cell_tolerance),
        b0 * (1.0 - cell_tolerance),
        c0 * (1.0 - cell_tolerance),
        -0.5,
        1.0,
        0.0,
        -0.1,
        0.001,
        0.0,
        *([-bg_bound] * n_bg_terms),
    ]
    hi = [
        a0 * (1.0 + cell_tolerance),
        b0 * (1.0 + cell_tolerance),
        c0 * (1.0 + cell_tolerance),
        0.5,
        scale_hi,
        0.2,
        0.05,
        0.2,
        1.0,
        *([bg_bound] * n_bg_terms),
    ]

    zero_starts = sorted({zero_est, 0.0, zero_est + 0.1, zero_est - 0.1})

    best_res = None
    best_rwp = np.inf

    for z_start in zero_starts:
        z_init = float(np.clip(z_start, lo[3], hi[3]))
        bg0_clipped = float(np.clip(bg0, lo[9], hi[9]))
        scale_init = float(np.clip(scale_est, lo[4], hi[4]))
        p0 = [
            a0,
            b0,
            c0,
            z_init,
            scale_init,
            0.01,
            -0.01,
            0.04,
            0.3,
            bg0_clipped,
            *([0.0] * (n_bg_terms - 1)),
        ]
        try:
            res = least_squares(
                objective,
                p0,
                bounds=(lo, hi),
                method="trf",
                ftol=1e-3,
                xtol=1e-3,
                gtol=1e-3,
                max_nfev=400,
            )
            residuals_raw = res.fun / sqrt_weights
            rwp_this = float(np.sqrt(np.sum(weights * residuals_raw**2) / weighted_y2_sum) * 100.0)
            if rwp_this < best_rwp:
                best_rwp = rwp_this
                best_res = res
        except Exception:
            continue

    if best_res is None:
        return 999.0, [], [], {"error": "all starts failed", "fom": 0.0}

    res = best_res
    y_fit_arr = _ycalc(res.x)
    tth_arr, mult_arr = generate_hkl_reflections(
        float(res.x[0]), float(res.x[1]), float(res.x[2]), al, be, ga, anode_wl, x_max + 2.0
    )

    residuals_raw = y_exp - y_fit_arr
    r_wp = float(np.sqrt(np.sum(weights * residuals_raw**2) / weighted_y2_sum) * 100.0)
    dof = max(len(y_exp) - len(lo), 1)
    r_exp = float(np.sqrt(dof / weighted_y2_sum) * 100.0)
    gof = r_wp / max(r_exp, 0.1)

    bg_fit = Chebyshev(res.x[9:])(x_norm)
    y_signal = np.maximum(y_exp - bg_fit, 0.0)
    tth_shifted = tth_arr + float(res.x[3])
    lp_arr = _lp_correction(tth_arr) if len(tth_arr) > 0 else np.array([])
    theor_w = mult_arr * lp_arr if len(tth_arr) > 0 else np.array([])

    i_corr = _intensity_correlation(x_exp, y_signal, tth_shifted, theor_w)
    density = _density_penalty(len(tth_arr), n_exp_peaks)
    fom = composite_fom(r_wp, r_exp, i_corr, density)

    return r_wp, y_fit_arr.tolist(), res.x.tolist(), {
        "r_wp": round(r_wp, 3),
        "r_exp": round(r_exp, 3),
        "gof": round(gof, 3),
        "intensity_corr": round(i_corr, 3),
        "density_penalty": round(density, 3),
        "fom": round(fom, 2),
        "n_theor_peaks": int(len(tth_arr)),
        "n_exp_peaks": int(n_exp_peaks),
        "zero_shift": round(float(res.x[3]), 4),
        "zero_initial": round(zero_est, 4),
        "scale_initial": round(scale_est, 2),
        "cell": {"a": float(res.x[0]), "b": float(res.x[1]), "c": float(res.x[2])},
    }
