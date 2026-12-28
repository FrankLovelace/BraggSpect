from __future__ import annotations

from typing import Any
import numpy as np
from numpy.polynomial.chebyshev import Chebyshev
from scipy.optimize import least_squares
from scipy.stats import pearsonr

from core.accel import (
    batched_grid_init_gpu,
    resolve_torch_device,
)
from core.cif_loader import load_cif_reflections
from core.hanawalt import extract_all_peaks
from core.stripping import estimate_background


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


def _caglioti_fwhm(tth_deg: np.ndarray, U: float, V: float, W: float) -> np.ndarray:
    th = np.radians(tth_deg / 2.0)
    tan_th = np.tan(th)
    return np.sqrt(np.clip(U * tan_th**2 + V * tan_th + W, 1e-6, None))


def _lp_raw(tth_deg: np.ndarray) -> np.ndarray:
    th = np.radians(tth_deg / 2.0)
    cos2th = np.cos(np.radians(tth_deg))
    return (1.0 + cos2th**2) / np.clip(np.sin(th) ** 2 * np.cos(th), 1e-10, None)


def _cell_mode(crystal_system: str, a0: float, b0: float, c0: float, al0: float, be0: float, ga0: float) -> str:
    cs = (crystal_system or "").lower()
    if cs == "cubic":
        return "cubic"
    if cs == "tetragonal":
        return "tetragonal"
    if cs == "hexagonal":
        return "hexagonal"
    if cs == "trigonal":
        return "hexagonal" if abs(ga0 - 120.0) < 1.0 else "rhombohedral"
    if cs == "orthorhombic":
        return "orthorhombic"
    if cs == "monoclinic":
        if abs(be0 - 90.0) >= abs(al0 - 90.0) and abs(be0 - 90.0) >= abs(ga0 - 90.0):
            return "monoclinic_b"
        if abs(ga0 - 90.0) >= abs(al0 - 90.0):
            return "monoclinic_c"
        return "monoclinic_a"
    return "triclinic"


def _pack_cell(
    mode: str,
    a0: float,
    b0: float,
    c0: float,
    al0: float,
    be0: float,
    ga0: float,
    cell_tol: float,
    angle_tol: float = 1.5,
) -> tuple[list[float], list[float], list[float]]:
    if mode == "cubic":
        vals = [a0]
        lo = [a0 * (1.0 - cell_tol)]
        hi = [a0 * (1.0 + cell_tol)]
    elif mode in ("tetragonal", "hexagonal"):
        vals = [a0, c0]
        lo = [a0 * (1.0 - cell_tol), c0 * (1.0 - cell_tol)]
        hi = [a0 * (1.0 + cell_tol), c0 * (1.0 + cell_tol)]
    elif mode == "rhombohedral":
        vals = [a0, al0]
        lo = [a0 * (1.0 - cell_tol), max(30.0, al0 - angle_tol)]
        hi = [a0 * (1.0 + cell_tol), min(150.0, al0 + angle_tol)]
    elif mode == "orthorhombic":
        vals = [a0, b0, c0]
        lo = [a0 * (1.0 - cell_tol), b0 * (1.0 - cell_tol), c0 * (1.0 - cell_tol)]
        hi = [a0 * (1.0 + cell_tol), b0 * (1.0 + cell_tol), c0 * (1.0 + cell_tol)]
    elif mode == "monoclinic_b":
        vals = [a0, b0, c0, be0]
        lo = [a0 * (1.0 - cell_tol), b0 * (1.0 - cell_tol), c0 * (1.0 - cell_tol), max(30.0, be0 - angle_tol)]
        hi = [a0 * (1.0 + cell_tol), b0 * (1.0 + cell_tol), c0 * (1.0 + cell_tol), min(150.0, be0 + angle_tol)]
    elif mode == "monoclinic_c":
        vals = [a0, b0, c0, ga0]
        lo = [a0 * (1.0 - cell_tol), b0 * (1.0 - cell_tol), c0 * (1.0 - cell_tol), max(30.0, ga0 - angle_tol)]
        hi = [a0 * (1.0 + cell_tol), b0 * (1.0 + cell_tol), c0 * (1.0 + cell_tol), min(150.0, ga0 + angle_tol)]
    elif mode == "monoclinic_a":
        vals = [a0, b0, c0, al0]
        lo = [a0 * (1.0 - cell_tol), b0 * (1.0 - cell_tol), c0 * (1.0 - cell_tol), max(30.0, al0 - angle_tol)]
        hi = [a0 * (1.0 + cell_tol), b0 * (1.0 + cell_tol), c0 * (1.0 + cell_tol), min(150.0, al0 + angle_tol)]
    else:
        vals = [a0, b0, c0, al0, be0, ga0]
        lo = [
            a0 * (1.0 - cell_tol),
            b0 * (1.0 - cell_tol),
            c0 * (1.0 - cell_tol),
            max(30.0, al0 - angle_tol),
            max(30.0, be0 - angle_tol),
            max(30.0, ga0 - angle_tol),
        ]
        hi = [
            a0 * (1.0 + cell_tol),
            b0 * (1.0 + cell_tol),
            c0 * (1.0 + cell_tol),
            min(150.0, al0 + angle_tol),
            min(150.0, be0 + angle_tol),
            min(150.0, ga0 + angle_tol),
        ]
    return vals, lo, hi


def _scale_cell_lengths(
    mode: str,
    cell_p0: list[float],
    cell_lo: list[float],
    cell_hi: list[float],
    factor: float,
) -> list[float]:
    n_len = 1 if mode in ("cubic", "rhombohedral") else (2 if mode in ("tetragonal", "hexagonal") else 3)
    scaled = list(cell_p0)
    for i in range(min(n_len, len(scaled))):
        scaled[i] = float(np.clip(scaled[i] * factor, cell_lo[i] + 1e-5, cell_hi[i] - 1e-5))
    return scaled


def _unpack_cell(mode: str, params: np.ndarray) -> tuple[float, float, float, float, float, float]:
    if mode == "cubic":
        a = float(params[0])
        return a, a, a, 90.0, 90.0, 90.0
    if mode == "tetragonal":
        a, c = float(params[0]), float(params[1])
        return a, a, c, 90.0, 90.0, 90.0
    if mode == "hexagonal":
        a, c = float(params[0]), float(params[1])
        return a, a, c, 90.0, 90.0, 120.0
    if mode == "rhombohedral":
        a, al = float(params[0]), float(params[1])
        return a, a, a, al, al, al
    if mode == "orthorhombic":
        return float(params[0]), float(params[1]), float(params[2]), 90.0, 90.0, 90.0
    if mode == "monoclinic_b":
        return float(params[0]), float(params[1]), float(params[2]), 90.0, float(params[3]), 90.0
    if mode == "monoclinic_c":
        return float(params[0]), float(params[1]), float(params[2]), 90.0, 90.0, float(params[3])
    if mode == "monoclinic_a":
        return float(params[0]), float(params[1]), float(params[2]), float(params[3]), 90.0, 90.0
    return (
        float(params[0]),
        float(params[1]),
        float(params[2]),
        float(params[3]),
        float(params[4]),
        float(params[5]),
    )


def _march_dollase(
    hkl_arr: np.ndarray,
    G_inv: np.ndarray,
    pref_hkl: np.ndarray | None,
    r_pref: float,
) -> np.ndarray:
    if pref_hkl is None or abs(r_pref - 1.0) < 1e-4:
        return np.ones(len(hkl_arr), dtype=np.float64)

    g_pref_norm2 = float(pref_hkl @ G_inv @ pref_hkl)
    if g_pref_norm2 <= 0.0:
        return np.ones(len(hkl_arr), dtype=np.float64)

    hkl_Ginv = hkl_arr @ G_inv
    g_norm2 = np.sum(hkl_Ginv * hkl_arr, axis=1)
    dots = hkl_Ginv @ pref_hkl
    denom = np.sqrt(np.maximum(g_norm2 * g_pref_norm2, 1e-12))
    cos2_phi = np.clip((dots / denom) ** 2, 0.0, 1.0)
    sin2_phi = 1.0 - cos2_phi
    term = (r_pref**2) * cos2_phi + sin2_phi / r_pref
    return np.power(np.maximum(term, 1e-6), -1.5)


def _reflections_from_hkl(
    hkl_arr: np.ndarray,
    f2_mult: np.ndarray,
    a: float,
    b: float,
    c: float,
    al: float,
    be: float,
    ga: float,
    wl: float,
    x_min: float,
    x_max: float,
    pref_hkl: np.ndarray | None = None,
    r_pref: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    G_inv = _metric_tensor_inv(a, b, c, al, be, ga)
    if G_inv is None or len(hkl_arr) == 0:
        return np.array([]), np.array([])

    inv_d2 = np.sum((hkl_arr @ G_inv) * hkl_arr, axis=1)
    valid = inv_d2 > 0.0
    if not np.any(valid):
        return np.array([]), np.array([])

    sin_th = 0.5 * wl * np.sqrt(np.maximum(inv_d2, 0.0))
    valid &= (sin_th > 0.0) & (sin_th <= 1.0)
    if not np.any(valid):
        return np.array([]), np.array([])

    tth = np.degrees(np.arcsin(sin_th[valid])) * 2.0
    in_scan = (tth >= x_min - 2.0) & (tth <= x_max + 2.0)
    if not np.any(in_scan):
        return np.array([]), np.array([])

    hkl_sel = hkl_arr[valid][in_scan]
    tth_sel = tth[in_scan]
    f2_sel = f2_mult[valid][in_scan]
    md = _march_dollase(hkl_sel, G_inv, pref_hkl, r_pref)
    intensities = f2_sel * _lp_raw(tth_sel) * md
    return tth_sel, intensities


def _build_unscaled_pattern(
    x_exp: np.ndarray,
    tth_arr: np.ndarray,
    weights_arr: np.ndarray,
    zero: float = 0.0,
    U: float = 0.01,
    V: float = -0.01,
    W: float = 0.04,
    eta: float = 0.35,
    normalize: bool = True,
) -> tuple[np.ndarray, float]:
    if len(tth_arr) == 0:
        return np.zeros_like(x_exp, dtype=np.float64), 0.0

    centers = tth_arr + zero
    x_min, x_max = float(x_exp[0]), float(x_exp[-1])
    in_range = (centers >= x_min - 2.0) & (centers <= x_max + 2.0)
    if not np.any(in_range):
        return np.zeros_like(x_exp, dtype=np.float64), 0.0

    tth_sel = tth_arr[in_range]
    centers_sel = centers[in_range]
    weights_sel = weights_arr[in_range]

    if len(centers_sel) > 320:
        top_idx = np.argpartition(weights_sel, -320)[-320:]
        tth_sel = tth_sel[top_idx]
        centers_sel = centers_sel[top_idx]
        weights_sel = weights_sel[top_idx]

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
    if normalize and peak > 0.0:
        return y_sim / peak, peak
    return y_sim, peak


def _estimate_zero_and_scale(
    x_exp: np.ndarray,
    y_net_exp: np.ndarray,
    tth_arr: np.ndarray,
    weights_arr: np.ndarray,
) -> tuple[float, float]:
    if len(tth_arr) == 0:
        return 0.0, max(float(np.max(y_net_exp)), 1.0)

    offsets = np.arange(-0.5, 0.51, 0.02)
    best_offset = 0.0
    best_corr = -np.inf

    y_norm = float(np.linalg.norm(y_net_exp))
    if y_norm > 0.0:
        for offset in offsets:
            y_sim, _ = _build_unscaled_pattern(x_exp, tth_arr, weights_arr, zero=float(offset))
            s_norm = float(np.linalg.norm(y_sim))
            if s_norm == 0.0:
                continue
            corr = float(np.dot(y_net_exp, y_sim) / (y_norm * s_norm))
            if corr > best_corr:
                best_corr = corr
                best_offset = float(offset)

    y_sim, _ = _build_unscaled_pattern(x_exp, tth_arr, weights_arr, zero=best_offset)
    denom = float(np.dot(y_sim, y_sim))
    scale0 = float(np.dot(y_net_exp, y_sim)) / denom if denom > 0.0 else float(np.max(y_net_exp))
    return best_offset, max(scale0, 1e-3)


def _compute_exp_coverage(
    x_exp: np.ndarray,
    y_net_obs: np.ndarray,
    y_net_calc: np.ndarray,
    exp_peaks: list[dict[str, Any]],
    window: float = 0.20,
) -> float:
    if not exp_peaks:
        return 0.0
    total_w = 0.0
    explained_w = 0.0
    for p in exp_peaks:
        tth = float(p["two_theta"])
        w = float(p["rel_intensity"])
        mask = (x_exp >= tth - window) & (x_exp <= tth + window)
        if not np.any(mask):
            continue
        obs_pk = float(np.max(y_net_obs[mask]))
        calc_pk = float(np.max(y_net_calc[mask]))
        total_w += w
        if obs_pk > 0.0 and calc_pk >= 0.05 * obs_pk:
            explained_w += w * min(1.0, calc_pk / obs_pk)
    return float(explained_w / total_w) if total_w > 0.0 else 0.0


def _compute_ghost_fraction(
    y_net_obs: np.ndarray,
    y_net_calc: np.ndarray,
    noise_floor: float,
) -> float:
    calc_sum = float(np.sum(y_net_calc))
    if calc_sum <= 1e-9:
        return 1.0
    excess = np.maximum(y_net_calc - 1.5 * y_net_obs - noise_floor, 0.0)
    return float(min(1.0, np.sum(excess) / calc_sum))


def _intensity_correlation(
    x_exp: np.ndarray,
    y_net_obs: np.ndarray,
    tth_shifted: np.ndarray,
    theor_weights: np.ndarray,
    window: float = 0.16,
) -> float:
    if len(tth_shifted) == 0:
        return 0.0
    max_w = float(np.max(theor_weights))
    if max_w <= 0.0:
        return 0.0

    sig_mask = theor_weights >= 0.02 * max_w
    tth_sel = tth_shifted[sig_mask]
    w_sel = theor_weights[sig_mask]

    tw: list[float] = []
    ew: list[float] = []
    for tth_c, w_val in zip(tth_sel, w_sel):
        mask = (x_exp >= tth_c - window) & (x_exp <= tth_c + window)
        if np.any(mask):
            tw.append(float(w_val))
            ew.append(float(np.max(y_net_obs[mask])))
    if len(tw) < 3 or np.std(tw) == 0.0 or np.std(ew) == 0.0:
        return 0.0
    r, _ = pearsonr(tw, ew)
    return 0.0 if np.isnan(r) else max(0.0, float(r))


def _parsimony_factor(n_sig_theor: int, n_exp_peaks: int, n_cell_params: int) -> float:
    ratio = max(1.0, n_sig_theor / max(n_exp_peaks * 2.0, 12.0))
    cell_pen = 1.0 + 0.015 * max(0, n_cell_params - 2)
    return float(1.0 / ((1.0 + 0.35 * np.log(ratio)) * cell_pen))


def _compute_profile_fom(
    profile_r2: float,
    profile_cosine: float,
    exp_coverage: float,
    ghost_fraction: float,
    parsimony: float,
    has_structure_factors: bool,
) -> float:
    raw = (
        0.35 * profile_r2
        + 0.25 * profile_cosine
        + 0.20 * exp_coverage
        + 0.20 * (1.0 - ghost_fraction)
    ) * parsimony
    if not has_structure_factors:
        raw *= 0.85
    return float(max(0.0, min(100.0, raw * 100.0)))


def refine_candidate(
    x_exp: np.ndarray,
    y_exp: np.ndarray,
    lattice: dict,
    anode_wl: float,
    cell_tolerance: float = 0.025,
    n_bg_terms: int = 3,
    cod_id: int | None = None,
    allow_cif_download: bool = True,
    device: str = "cpu",
) -> tuple[float, list, list, dict]:
    x_exp = np.asarray(x_exp, dtype=np.float64)
    y_exp = np.asarray(y_exp, dtype=np.float64)
    if len(x_exp) < 10 or len(x_exp) != len(y_exp):
        return 999.0, [], [], {"error": "invalid spectrum", "fom": 0.0}

    x_min, x_max = float(x_exp[0]), float(x_exp[-1])
    if x_max <= x_min:
        return 999.0, [], [], {"error": "invalid 2theta range", "fom": 0.0}

    cif_data = None
    if cod_id is not None:
        cif_data = load_cif_reflections(cod_id, anode_wl, x_max, allow_download=allow_cif_download)

    if cif_data is not None:
        a0 = cif_data["cell"]["a"]
        b0 = cif_data["cell"]["b"]
        c0 = cif_data["cell"]["c"]
        al0 = cif_data["cell"]["alpha"]
        be0 = cif_data["cell"]["beta"]
        ga0 = cif_data["cell"]["gamma"]
        crystal_system = cif_data["crystal_system"]
        space_group = cif_data["space_group"]
        hkl_arr = cif_data["hkl"]
        f2_mult = cif_data["f2_mult"]
        has_sf = True
    else:
        try:
            a0 = float(lattice["a"])
            b0 = float(lattice["b"])
            c0 = float(lattice["c"])
            al0 = float(lattice.get("alpha", 90.0))
            be0 = float(lattice.get("beta", 90.0))
            ga0 = float(lattice.get("gamma", 90.0))
        except (KeyError, TypeError, ValueError):
            return 999.0, [], [], {"error": "invalid lattice", "fom": 0.0}
        crystal_system = str(lattice.get("crystal_system") or "triclinic")
        space_group = str(lattice.get("space_group") or "")
        hkl_arr = np.array([])
        f2_mult = np.array([])
        has_sf = False

    if _metric_tensor_inv(a0, b0, c0, al0, be0, ga0) is None:
        return 999.0, [], [], {"error": "degenerate lattice", "fom": 0.0}

    x_norm = 2.0 * (x_exp - x_min) / (x_max - x_min) - 1.0
    bg_snip = estimate_background(x_exp, y_exp)
    y_net_init = np.maximum(y_exp - bg_snip, 0.0)
    max_net = float(np.max(y_net_init))
    if max_net <= 0.0:
        return 999.0, [], [], {"error": "flat spectrum", "fom": 0.0}

    stride = max(1, len(x_exp) // 3000)
    x_opt = x_exp[::stride]
    y_opt = y_exp[::stride]
    x_norm_opt = x_norm[::stride]
    bg_snip_opt = bg_snip[::stride]
    y_net_opt = y_net_init[::stride]
    sqrt_weights_opt = 1.0 / np.sqrt(np.maximum(y_opt, 1.0))

    dy = np.diff(y_exp)
    noise_sigma = 1.4826 * float(np.median(np.abs(dy - np.median(dy)))) / np.sqrt(2.0)
    noise_floor = max(noise_sigma * 3.0, max_net * 0.015)

    exp_peaks = extract_all_peaks(x_exp, y_exp, anode_wl)
    n_exp_peaks = max(len(exp_peaks), 1)

    weights = 1.0 / np.maximum(y_exp, 1.0)
    sqrt_weights = np.sqrt(weights)
    weighted_y2_sum = float(np.sum(weights * y_exp**2))
    if weighted_y2_sum <= 0.0:
        return 999.0, [], [], {"error": "zero intensity spectrum", "fom": 0.0}

    mode = _cell_mode(crystal_system, a0, b0, c0, al0, be0, ga0)
    cell_p0, cell_lo, cell_hi = _pack_cell(mode, a0, b0, c0, al0, be0, ga0, cell_tolerance)
    n_cell = len(cell_p0)

    pref_hkl: np.ndarray | None = None
    if has_sf:
        tth0, w0 = _reflections_from_hkl(hkl_arr, f2_mult, a0, b0, c0, al0, be0, ga0, anode_wl, x_min, x_max)
        if len(tth0) == 0:
            return 999.0, [], [], {"error": "no reflections in scan range", "fom": 0.0}
        G_inv0 = _metric_tensor_inv(a0, b0, c0, al0, be0, ga0)
        inv_d2_0 = np.sum((hkl_arr @ G_inv0) * hkl_arr, axis=1)
        sin_th_0 = 0.5 * anode_wl * np.sqrt(np.maximum(inv_d2_0, 0.0))
        valid_0 = (inv_d2_0 > 0.0) & (sin_th_0 > 0.0) & (sin_th_0 <= 1.0)
        tth_valid_0 = np.degrees(np.arcsin(sin_th_0[valid_0])) * 2.0
        in_scan_0 = (tth_valid_0 >= x_min - 2.0) & (tth_valid_0 <= x_max + 2.0)
        hkl_scan_0 = hkl_arr[valid_0][in_scan_0]
        if len(hkl_scan_0) == len(w0) and len(w0) > 0:
            pref_hkl = hkl_scan_0[int(np.argmax(w0))]
    else:
        tth0, mult0 = generate_hkl_reflections(a0, b0, c0, al0, be0, ga0, anode_wl, x_max + 2.0)
        if len(tth0) == 0:
            return 999.0, [], [], {"error": "no reflections in scan range", "fom": 0.0}
        w0 = mult0 * _lp_raw(tth0)

    torch_mod, torch_dev, backend_tag, device_label = resolve_torch_device(device)
    use_gpu = torch_mod is not None and torch_dev is not None

    gpu_init: tuple[float, float, float, float, float] | None = None
    if use_gpu:
        gpu_stride = max(1, len(x_exp) // 1500)
        x_gpu_t = torch_mod.as_tensor(x_exp[::gpu_stride], device=torch_dev, dtype=torch_mod.float32)
        y_net_gpu_t = torch_mod.as_tensor(y_net_init[::gpu_stride], device=torch_dev, dtype=torch_mod.float32)
        wt_gpu_t = torch_mod.as_tensor(
            1.0 / np.maximum(y_exp[::gpu_stride], 1.0), device=torch_dev, dtype=torch_mod.float32
        )
        gpu_init = batched_grid_init_gpu(x_gpu_t, y_net_gpu_t, wt_gpu_t, tth0, w0, torch_mod, torch_dev)
        zero_est, _, _, _, scale_est = gpu_init
    else:
        zero_est, scale_est = _estimate_zero_and_scale(x_opt, y_net_opt, tth0, w0)
    bg_delta_bound = max(max_net * 0.20, float(np.median(bg_snip)) * 0.40, 15.0)
    scale_hi = max(scale_est * 4.0, max_net * 4.0, 10.0)

    fallback_cache = {"cell": (a0, b0, c0, al0, be0, ga0), "tth": tth0, "w": w0}

    def _get_reflections(cell_vec: np.ndarray, r_pref: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        a, b, c, al, be, ga = _unpack_cell(mode, cell_vec)
        if has_sf:
            return _reflections_from_hkl(
                hkl_arr, f2_mult, a, b, c, al, be, ga, anode_wl, x_min, x_max, pref_hkl, r_pref
            )
        cur = (a, b, c, al, be, ga)
        if not np.allclose(cur, fallback_cache["cell"], rtol=1e-5):
            t, m = generate_hkl_reflections(a, b, c, al, be, ga, anode_wl, x_max + 2.0)
            fallback_cache["cell"] = cur
            fallback_cache["tth"] = t
            fallback_cache["w"] = m * _lp_raw(t) if len(t) > 0 else np.array([])
        return fallback_cache["tth"], fallback_cache["w"]

    def _eval_on_grid(
        p: np.ndarray,
        gx: np.ndarray,
        gx_norm: np.ndarray,
        gbg: np.ndarray,
        r_pref: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cell_vec = p[:n_cell]
        zero, scale, U, V, W, eta = p[n_cell : n_cell + 6]
        bg_delta = p[n_cell + 6 :]
        tth_arr, w_arr = _get_reflections(cell_vec, r_pref)
        bg_curve = np.maximum(gbg + Chebyshev(bg_delta)(gx_norm), 0.0)
        if len(tth_arr) == 0:
            return bg_curve, np.zeros_like(gx), bg_curve
        y_sim, _ = _build_unscaled_pattern(gx, tth_arr, w_arr, zero, U, V, W, eta)
        y_sig = y_sim * scale
        return y_sig + bg_curve, y_sig, bg_curve

    def _eval_opt(p: np.ndarray, r_pref: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return _eval_on_grid(p, x_opt, x_norm_opt, bg_snip_opt, r_pref)

    def _eval_full(p: np.ndarray, r_pref: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return _eval_on_grid(p, x_exp, x_norm, bg_snip, r_pref)

    lo_s2 = [*cell_lo, -0.5, 0.0, 0.0, -0.1, 0.0005, 0.0, *([-bg_delta_bound] * n_bg_terms)]
    hi_s2 = [*cell_hi, 0.5, scale_hi, 0.25, 0.05, 0.25, 1.0, *([bg_delta_bound] * n_bg_terms)]

    if gpu_init is not None:
        z_g, sc_g, w_g, eta_g, scale_g = gpu_init
        cell_init_g = _scale_cell_lengths(mode, cell_p0, cell_lo, cell_hi, sc_g)
        p0_s2 = np.array(
            [
                *cell_init_g,
                float(np.clip(z_g, -0.49, 0.49)),
                float(np.clip(scale_g, 0.0, scale_hi)),
                0.01,
                -0.01,
                float(np.clip(w_g, 0.0006, 0.24)),
                float(np.clip(eta_g, 0.01, 0.99)),
                *([0.0] * n_bg_terms),
            ],
            dtype=np.float64,
        )
        s2_max_nfev = 140
    else:
        lo_s1 = [*cell_lo, -0.5, 0.0, 0.0005, *([-bg_delta_bound] * n_bg_terms)]
        hi_s1 = [*cell_hi, 0.5, scale_hi, 0.25, *([bg_delta_bound] * n_bg_terms)]

        def _obj_s1(p_s1: np.ndarray) -> np.ndarray:
            full_p = np.concatenate([
                p_s1[: n_cell + 2],
                np.array([0.01, -0.01, p_s1[n_cell + 2], 0.35], dtype=np.float64),
                p_s1[n_cell + 3 :],
            ])
            y_calc, _, _ = _eval_opt(full_p)
            return (y_opt - y_calc) * sqrt_weights_opt

        zero_starts = sorted({round(zero_est, 4), 0.0})
        best_s1 = None
        best_s1_cost = np.inf

        for z_start in zero_starts:
            p0_s1 = [
                *cell_p0,
                float(np.clip(z_start, -0.49, 0.49)),
                float(np.clip(scale_est, 0.0, scale_hi)),
                0.03,
                *([0.0] * n_bg_terms),
            ]
            try:
                res_s1 = least_squares(
                    _obj_s1,
                    p0_s1,
                    bounds=(lo_s1, hi_s1),
                    method="trf",
                    ftol=1e-3,
                    xtol=1e-3,
                    gtol=1e-3,
                    max_nfev=120,
                )
                if res_s1.cost < best_s1_cost:
                    best_s1_cost = float(res_s1.cost)
                    best_s1 = res_s1
            except Exception:
                continue

        if best_s1 is None:
            return 999.0, [], [], {"error": "stage 1 failed", "fom": 0.0}

        p0_s2 = np.concatenate([
            best_s1.x[: n_cell + 2],
            np.array([0.01, -0.01, float(np.clip(best_s1.x[n_cell + 2], 0.0006, 0.24)), 0.35], dtype=np.float64),
            best_s1.x[n_cell + 3 :],
        ])
        s2_max_nfev = 250

    def _obj_s2(p_s2: np.ndarray) -> np.ndarray:
        y_calc, _, _ = _eval_opt(p_s2)
        return (y_opt - y_calc) * sqrt_weights_opt

    try:
        res_s2 = least_squares(
            _obj_s2,
            p0_s2,
            bounds=(lo_s2, hi_s2),
            method="trf",
            ftol=1e-4,
            xtol=1e-4,
            gtol=1e-4,
            max_nfev=s2_max_nfev,
        )
        best_p = res_s2.x
    except Exception:
        best_p = p0_s2

    r_pref_best = 1.0
    y_fit_opt, y_net_calc_opt, bg_opt = _eval_opt(best_p, r_pref=1.0)
    y_net_obs_opt = np.maximum(y_opt - bg_opt, 0.0)

    obs_norm = float(np.linalg.norm(y_net_obs_opt))
    calc_norm = float(np.linalg.norm(y_net_calc_opt))
    cos_stage2 = float(np.dot(y_net_obs_opt, y_net_calc_opt) / (obs_norm * calc_norm)) if obs_norm > 0.0 and calc_norm > 0.0 else 0.0

    if has_sf and pref_hkl is not None and cos_stage2 >= 0.65:
        reg_scale = max(float(np.sqrt(np.sum(((y_opt - y_fit_opt) * sqrt_weights_opt) ** 2))) * 0.15, 1.0)
        p0_md = [1.0, float(best_p[n_cell + 1])]
        lo_md = [0.65, 0.0]
        hi_md = [1.55, scale_hi]

        def _obj_md(p_md: np.ndarray) -> np.ndarray:
            p_try = best_p.copy()
            p_try[n_cell + 1] = p_md[1]
            yc, _, _ = _eval_opt(p_try, r_pref=float(p_md[0]))
            res_vec = (y_opt - yc) * sqrt_weights_opt
            return np.append(res_vec, reg_scale * (float(p_md[0]) - 1.0))

        try:
            res_md = least_squares(
                _obj_md, p0_md, bounds=(lo_md, hi_md), method="trf", ftol=1e-4, max_nfev=80
            )
            p_cand = best_p.copy()
            p_cand[n_cell + 1] = float(res_md.x[1])
            yc_md, _, _ = _eval_opt(p_cand, r_pref=float(res_md.x[0]))
            err_before = float(np.sum(((y_opt - y_fit_opt) * sqrt_weights_opt) ** 2))
            err_after = float(np.sum(((y_opt - yc_md) * sqrt_weights_opt) ** 2))
            if err_after < err_before * 0.96:
                best_p = p_cand
                r_pref_best = float(res_md.x[0])
        except Exception:
            pass

    y_fit_arr, y_net_calc, bg_total = _eval_full(best_p, r_pref=r_pref_best)
    y_net_obs = np.maximum(y_exp - bg_total, 0.0)

    residuals_raw = y_exp - y_fit_arr
    r_wp = float(np.sqrt(np.sum(weights * residuals_raw**2) / weighted_y2_sum) * 100.0)
    dof = max(len(y_exp) - len(lo_s2), 1)
    r_exp = float(np.sqrt(dof / weighted_y2_sum) * 100.0)
    gof = r_wp / max(r_exp, 0.1)

    obs_net_sq = float(np.sum(y_net_obs**2))
    net_diff_sq = float(np.sum((y_net_obs - y_net_calc) ** 2))
    r_wp_net = float(np.sqrt(net_diff_sq / obs_net_sq) * 100.0) if obs_net_sq > 0.0 else 999.0
    profile_r2 = float(max(0.0, 1.0 - net_diff_sq / obs_net_sq)) if obs_net_sq > 0.0 else 0.0

    obs_norm = float(np.linalg.norm(y_net_obs))
    calc_norm = float(np.linalg.norm(y_net_calc))
    profile_cosine = float(np.dot(y_net_obs, y_net_calc) / (obs_norm * calc_norm)) if obs_norm > 0.0 and calc_norm > 0.0 else 0.0

    exp_coverage = _compute_exp_coverage(x_exp, y_net_obs, y_net_calc, exp_peaks)
    ghost_fraction = _compute_ghost_fraction(y_net_obs, y_net_calc, noise_floor)

    tth_final, w_final = _get_reflections(best_p[:n_cell], r_pref_best)
    tth_shifted = tth_final + float(best_p[n_cell])
    i_corr = _intensity_correlation(x_exp, y_net_obs, tth_shifted, w_final)

    max_wf = float(np.max(w_final)) if len(w_final) > 0 else 0.0
    if max_wf > 0.0:
        sig_tth = tth_final[w_final >= 0.01 * max_wf]
        n_sig_theor = int(len(np.unique(np.round(sig_tth, 1))))
    else:
        n_sig_theor = 0
    parsimony = _parsimony_factor(n_sig_theor, n_exp_peaks, n_cell)

    fom = _compute_profile_fom(profile_r2, profile_cosine, exp_coverage, ghost_fraction, parsimony, has_sf)
    a_f, b_f, c_f, al_f, be_f, ga_f = _unpack_cell(mode, best_p[:n_cell])

    return r_wp, y_fit_arr.tolist(), best_p.tolist(), {
        "r_wp": round(r_wp, 3),
        "r_wp_net": round(r_wp_net, 2),
        "r_exp": round(r_exp, 3),
        "gof": round(gof, 3),
        "profile_r2": round(profile_r2, 4),
        "profile_cosine": round(profile_cosine, 4),
        "exp_coverage": round(exp_coverage, 4),
        "ghost_fraction": round(ghost_fraction, 4),
        "intensity_corr": round(i_corr, 3),
        "density_penalty": round(parsimony, 3),
        "fom": round(fom, 2),
        "n_theor_peaks": int(n_sig_theor),
        "n_exp_peaks": int(n_exp_peaks),
        "zero_shift": round(float(best_p[n_cell]), 4),
        "zero_initial": round(zero_est, 4),
        "scale_initial": round(scale_est, 2),
        "r_pref": round(r_pref_best, 3),
        "has_structure_factors": has_sf,
        "crystal_system": crystal_system,
        "space_group": space_group,
        "compute_backend": backend_tag,
        "compute_device": device_label,
        "cell": {
            "a": round(a_f, 5),
            "b": round(b_f, 5),
            "c": round(c_f, 5),
            "alpha": round(al_f, 3),
            "beta": round(be_f, 3),
            "gamma": round(ga_f, 3),
        },
    }


def refine_multiphase(
    x_exp: np.ndarray,
    y_exp: np.ndarray,
    candidates: list[dict[str, Any]],
    anode_wl: float,
    cell_tolerance: float = 0.02,
    n_bg_terms: int = 3,
    allow_cif_download: bool = True,
) -> dict[str, Any]:
    x_exp = np.asarray(x_exp, dtype=np.float64)
    y_exp = np.asarray(y_exp, dtype=np.float64)
    x_min, x_max = float(x_exp[0]), float(x_exp[-1])
    x_norm = 2.0 * (x_exp - x_min) / (x_max - x_min) - 1.0

    bg_snip = estimate_background(x_exp, y_exp)
    y_net_init = np.maximum(y_exp - bg_snip, 0.0)
    max_net = float(np.max(y_net_init))
    if max_net <= 0.0:
        return {"error": "flat spectrum", "phases": []}

    dy = np.diff(y_exp)
    noise_sigma = 1.4826 * float(np.median(np.abs(dy - np.median(dy)))) / np.sqrt(2.0)
    noise_floor = max(noise_sigma * 3.0, max_net * 0.015)

    exp_peaks = extract_all_peaks(x_exp, y_exp, anode_wl)
    weights = 1.0 / np.maximum(y_exp, 1.0)
    sqrt_weights = np.sqrt(weights)
    weighted_y2_sum = float(np.sum(weights * y_exp**2))

    phase_specs = []
    for c in candidates:
        cid = c.get("id")
        cif = load_cif_reflections(cid, anode_wl, x_max, allow_download=allow_cif_download) if cid is not None else None
        if cif is not None:
            cell = cif["cell"]
            mode = _cell_mode(
                cif["crystal_system"],
                cell["a"], cell["b"], cell["c"], cell["alpha"], cell["beta"], cell["gamma"],
            )
            p0_c, lo_c, hi_c = _pack_cell(
                mode, cell["a"], cell["b"], cell["c"], cell["alpha"], cell["beta"], cell["gamma"], cell_tolerance
            )
            phase_specs.append({
                "candidate": c,
                "mode": mode,
                "p0_cell": p0_c,
                "lo_cell": lo_c,
                "hi_cell": hi_c,
                "hkl": cif["hkl"],
                "f2_mult": cif["f2_mult"],
                "density": cif["density"],
                "volume": cif["volume"],
                "space_group": cif["space_group"],
                "crystal_system": cif["crystal_system"],
                "has_sf": True,
            })
        else:
            try:
                a0 = float(c.get("a") if c.get("a") is not None else c.get("A"))
                b0 = float(c.get("b") if c.get("b") is not None else c.get("B"))
                c0 = float(c.get("c") if c.get("c") is not None else c.get("C"))
                al0 = float(c.get("alpha") or c.get("Alpha") or 90.0)
                be0 = float(c.get("beta") or c.get("Beta") or 90.0)
                ga0 = float(c.get("gamma") or c.get("Gamma") or 90.0)
            except (TypeError, ValueError):
                continue
            if _metric_tensor_inv(a0, b0, c0, al0, be0, ga0) is None:
                continue
            mode = "triclinic"
            p0_c, lo_c, hi_c = _pack_cell(mode, a0, b0, c0, al0, be0, ga0, cell_tolerance)
            phase_specs.append({
                "candidate": c,
                "mode": mode,
                "p0_cell": p0_c,
                "lo_cell": lo_c,
                "hi_cell": hi_c,
                "hkl": np.array([]),
                "f2_mult": np.array([]),
                "density": 0.0,
                "volume": 0.0,
                "space_group": str(c.get("spaceGroup") or ""),
                "crystal_system": "triclinic",
                "has_sf": False,
            })

    if not phase_specs:
        return {"error": "no valid phases", "phases": []}

    bg_delta_bound = max(max_net * 0.20, float(np.median(bg_snip)) * 0.40, 15.0)
    scale_hi = max(max_net * 4.0, 10.0)

    p0 = [0.0, 0.01, -0.01, 0.03, 0.35, *([0.0] * n_bg_terms)]
    lo = [-0.5, 0.0, -0.1, 0.0005, 0.0, *([-bg_delta_bound] * n_bg_terms)]
    hi = [0.5, 0.25, 0.05, 0.25, 1.0, *([bg_delta_bound] * n_bg_terms)]

    slices: list[tuple[int, int, int]] = []
    for sp in phase_specs:
        scale_idx = len(p0)
        p0.append(max_net / len(phase_specs))
        lo.append(0.0)
        hi.append(scale_hi)
        cell_start = len(p0)
        p0.extend(sp["p0_cell"])
        lo.extend(sp["lo_cell"])
        hi.extend(sp["hi_cell"])
        slices.append((scale_idx, cell_start, len(p0)))

    def _eval_multi(p: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[float], np.ndarray]:
        zero, U, V, W, eta = p[:5]
        bg_delta = p[5 : 5 + n_bg_terms]
        bg_curve = np.maximum(bg_snip + Chebyshev(bg_delta)(x_norm), 0.0)
        curves: list[np.ndarray] = []
        norm_peaks: list[float] = []
        total_sig = np.zeros_like(x_exp, dtype=np.float64)

        for sp, (s_idx, c_start, c_end) in zip(phase_specs, slices):
            scale_k = float(p[s_idx])
            a, b, c, al, be, ga = _unpack_cell(sp["mode"], p[c_start:c_end])
            if sp["has_sf"]:
                tth_k, w_k = _reflections_from_hkl(
                    sp["hkl"], sp["f2_mult"], a, b, c, al, be, ga, anode_wl, x_min, x_max
                )
            else:
                tth_k, mult_k = generate_hkl_reflections(a, b, c, al, be, ga, anode_wl, x_max + 2.0)
                w_k = mult_k * _lp_raw(tth_k) if len(tth_k) > 0 else np.array([])
            y_sim_k, raw_peak = _build_unscaled_pattern(x_exp, tth_k, w_k, zero, U, V, W, eta)
            y_sig_k = y_sim_k * scale_k
            curves.append(y_sig_k)
            norm_peaks.append(raw_peak)
            total_sig += y_sig_k

        return total_sig + bg_curve, curves, norm_peaks, bg_curve

    def _obj(p: np.ndarray) -> np.ndarray:
        yc, _, _, _ = _eval_multi(p)
        return (y_exp - yc) * sqrt_weights

    res = least_squares(_obj, p0, bounds=(lo, hi), method="trf", ftol=1e-4, xtol=1e-4, gtol=1e-4, max_nfev=300)
    y_fit, curves, raw_peaks, bg_curve = _eval_multi(res.x)
    y_net_obs = np.maximum(y_exp - bg_curve, 0.0)
    y_net_calc = np.maximum(y_fit - bg_curve, 0.0)

    r_wp = float(np.sqrt(np.sum(weights * (y_exp - y_fit) ** 2) / weighted_y2_sum) * 100.0)
    obs_sq = float(np.sum(y_net_obs**2))
    diff_sq = float(np.sum((y_net_obs - y_net_calc) ** 2))
    r_wp_net = float(np.sqrt(diff_sq / obs_sq) * 100.0) if obs_sq > 0.0 else 999.0
    profile_r2 = float(max(0.0, 1.0 - diff_sq / obs_sq)) if obs_sq > 0.0 else 0.0
    exp_coverage = _compute_exp_coverage(x_exp, y_net_obs, y_net_calc, exp_peaks)
    ghost_fraction = _compute_ghost_fraction(y_net_obs, y_net_calc, noise_floor)

    areas = [float(np.trapezoid(cv, x_exp)) for cv in curves]
    total_area = sum(areas)

    raw_wt = []
    for sp, (s_idx, _, _), raw_pk in zip(phase_specs, slices, raw_peaks):
        scale_k = float(res.x[s_idx])
        if sp["has_sf"] and raw_pk > 0.0 and sp["density"] > 0.0 and sp["volume"] > 0.0:
            raw_wt.append((scale_k / raw_pk) * sp["density"] * (sp["volume"] ** 2))
        else:
            raw_wt.append(0.0)
    total_wt = sum(raw_wt)

    phases_out = []
    for sp, (s_idx, c_start, c_end), cv, area, wt in zip(phase_specs, slices, curves, areas, raw_wt):
        a_f, b_f, c_f, al_f, be_f, ga_f = _unpack_cell(sp["mode"], res.x[c_start:c_end])
        phases_out.append({
            **sp["candidate"],
            "space_group": sp["space_group"],
            "crystal_system": sp["crystal_system"],
            "has_structure_factors": sp["has_sf"],
            "intensity_share_pct": round((area / total_area) * 100.0, 2) if total_area > 0.0 else 0.0,
            "approx_wt_pct": round((wt / total_wt) * 100.0, 2) if total_wt > 0.0 else None,
            "phase_y": (cv + bg_curve).tolist(),
            "cell": {
                "a": round(a_f, 5),
                "b": round(b_f, 5),
                "c": round(c_f, 5),
                "alpha": round(al_f, 3),
                "beta": round(be_f, 3),
                "gamma": round(ga_f, 3),
            },
        })

    return {
        "r_wp": round(r_wp, 3),
        "r_wp_net": round(r_wp_net, 2),
        "profile_r2": round(profile_r2, 4),
        "exp_coverage": round(exp_coverage, 4),
        "ghost_fraction": round(ghost_fraction, 4),
        "zero_shift": round(float(res.x[0]), 4),
        "refined_y": y_fit.tolist(),
        "background_y": bg_curve.tolist(),
        "phases": phases_out,
    }


def extract_candidate_profile_data(
    x_min: float,
    x_max: float,
    candidate: dict[str, Any],
    anode_wl: float,
    use_cif: bool = True,
    allow_cif_download: bool = False,
    max_reflections: int = 240,
) -> dict[str, Any] | None:
    cid = candidate.get("id") if use_cif else None
    cif_data = (
        load_cif_reflections(cid, anode_wl, x_max, allow_download=allow_cif_download)
        if cid is not None
        else None
    )

    if cif_data is not None:
        a0 = cif_data["cell"]["a"]
        b0 = cif_data["cell"]["b"]
        c0 = cif_data["cell"]["c"]
        al0 = cif_data["cell"]["alpha"]
        be0 = cif_data["cell"]["beta"]
        ga0 = cif_data["cell"]["gamma"]
        crystal_system = cif_data["crystal_system"]
        space_group = cif_data["space_group"]
        hkl_arr = cif_data["hkl"]
        f2_mult = cif_data["f2_mult"]
        has_sf = True
    else:
        try:
            a0 = float(candidate.get("a") if candidate.get("a") is not None else candidate.get("A"))
            b0 = float(candidate.get("b") if candidate.get("b") is not None else candidate.get("B"))
            c0 = float(candidate.get("c") if candidate.get("c") is not None else candidate.get("C"))
            al0 = float(candidate.get("alpha") or candidate.get("Alpha") or 90.0)
            be0 = float(candidate.get("beta") or candidate.get("Beta") or 90.0)
            ga0 = float(candidate.get("gamma") or candidate.get("Gamma") or 90.0)
        except (KeyError, TypeError, ValueError):
            return None
        crystal_system = str(candidate.get("crystal_system") or "triclinic")
        space_group = str(candidate.get("spaceGroup") or candidate.get("space_group") or "")
        hkl_arr = np.array([])
        f2_mult = np.array([])
        has_sf = False

    if _metric_tensor_inv(a0, b0, c0, al0, be0, ga0) is None:
        return None

    mode = _cell_mode(crystal_system, a0, b0, c0, al0, be0, ga0)
    cell_p0, _, _ = _pack_cell(mode, a0, b0, c0, al0, be0, ga0, 0.025)
    n_cell = len(cell_p0)

    if has_sf:
        tth_arr, w_arr = _reflections_from_hkl(
            hkl_arr, f2_mult, a0, b0, c0, al0, be0, ga0, anode_wl, x_min, x_max
        )
    else:
        tth_raw, mult_raw = generate_hkl_reflections(a0, b0, c0, al0, be0, ga0, anode_wl, x_max + 2.0)
        if len(tth_raw) == 0:
            return None
        in_scan = (tth_raw >= x_min - 2.0) & (tth_raw <= x_max + 2.0)
        tth_arr = tth_raw[in_scan]
        w_arr = mult_raw[in_scan] * _lp_raw(tth_arr) if len(tth_arr) > 0 else np.array([])

    if len(tth_arr) == 0:
        return None

    max_w = float(np.max(w_arr))
    if max_w <= 0.0:
        return None

    w_norm = w_arr / max_w
    sig_tth = tth_arr[w_norm >= 0.01]
    n_sig_theor = int(len(np.unique(np.round(sig_tth, 1)))) if len(sig_tth) > 0 else 0

    keep = w_norm >= 0.002
    tth_keep = tth_arr[keep]
    w_keep = w_norm[keep]
    if len(tth_keep) > max_reflections:
        top_idx = np.argpartition(w_keep, -max_reflections)[-max_reflections:]
        tth_keep = tth_keep[top_idx]
        w_keep = w_keep[top_idx]

    order = np.argsort(tth_keep)
    tth_keep = tth_keep[order]
    w_keep = w_keep[order]

    return {
        **candidate,
        "space_group": space_group or candidate.get("spaceGroup") or "",
        "crystal_system": crystal_system,
        "has_structure_factors": has_sf,
        "n_cell_params": n_cell,
        "n_sig_theor": n_sig_theor,
        "cell": {
            "a": round(a0, 5),
            "b": round(b0, 5),
            "c": round(c0, 5),
            "alpha": round(al0, 3),
            "beta": round(be0, 3),
            "gamma": round(ga0, 3),
        },
        "tth": np.round(tth_keep, 5).tolist(),
        "weights": np.round(w_keep, 6).tolist(),
    }
