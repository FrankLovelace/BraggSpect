from __future__ import annotations

from typing import Any
import numpy as np

from core.dedup import deduplicate_by_peaks
from core.hanawalt import extract_all_peaks


def dynamic_window(tth: np.ndarray, base_tol: float = 0.15) -> np.ndarray:
    return base_tol * (1.0 + tth / 120.0)


def prepare_experimental_peaks(
    x_exp: np.ndarray,
    y_exp: np.ndarray,
    anode_wl: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    x = np.asarray(x_exp, dtype=np.float64)
    y = np.asarray(y_exp, dtype=np.float64)
    if len(x) < 5 or len(x) != len(y):
        return np.array([]), np.array([]), 0.0, 0.0

    peaks = extract_all_peaks(x, y, anode_wl)
    if not peaks:
        return np.array([]), np.array([]), float(x[0]), float(x[-1])

    exp_tth = np.array([p["two_theta"] for p in peaks], dtype=np.float64)
    exp_rel = np.array([p["rel_intensity"] for p in peaks], dtype=np.float64)
    return exp_tth, exp_rel, float(x[0]), float(x[-1])


def _extract_in_range_theoretical(
    peaks: list[dict[str, Any]],
    anode_wl: float,
    x_min: float,
    x_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    tth_list: list[float] = []
    int_list: list[float] = []
    margin = 0.30

    for p in peaks:
        d = p.get("d_spacing") or p.get("dSpacing") or p.get("DSpacing") or p.get("d")
        raw_i = p.get("intensity") or p.get("Intensity")
        if d is None or raw_i is None:
            continue
        try:
            df = float(d)
            iv = float(raw_i)
        except (TypeError, ValueError):
            continue
        if df <= 0.0 or iv <= 0.0:
            continue
        sin_th = anode_wl / (2.0 * df)
        if not (0.0 < sin_th <= 1.0):
            continue
        tth = float(np.degrees(np.arcsin(sin_th)) * 2.0)
        if x_min - margin <= tth <= x_max + margin:
            tth_list.append(tth)
            int_list.append(iv)

    if not tth_list:
        return np.array([]), np.array([])

    tth_arr = np.array(tth_list, dtype=np.float64)
    int_arr = np.array(int_list, dtype=np.float64)
    order = np.argsort(int_arr)[::-1]
    tth_arr = tth_arr[order]
    int_arr = int_arr[order]
    max_i = float(int_arr[0])
    if max_i > 0.0:
        int_arr = int_arr / max_i
    return tth_arr, int_arr


def _estimate_zero_shift(
    theor_tth: np.ndarray,
    theor_rel: np.ndarray,
    exp_tth: np.ndarray,
    max_shift: float = 0.40,
) -> float:
    k = min(len(theor_tth), 5)
    diffs: list[float] = []
    weights: list[float] = []
    search_tol = max_shift + 0.05

    for i in range(k):
        d = exp_tth - theor_tth[i]
        abs_d = np.abs(d)
        best_j = int(np.argmin(abs_d))
        if abs_d[best_j] <= search_tol:
            diffs.append(float(d[best_j]))
            weights.append(float(theor_rel[i]))

    if not diffs:
        return 0.0

    w_arr = np.array(weights, dtype=np.float64)
    d_arr = np.array(diffs, dtype=np.float64)
    shift = float(np.sum(w_arr * d_arr) / np.sum(w_arr))
    return float(np.clip(shift, -max_shift, max_shift))


def score_candidate_peaks(
    exp_tth: np.ndarray,
    exp_rel: np.ndarray,
    x_min: float,
    x_max: float,
    candidate_peaks: list[dict[str, Any]],
    anode_wl: float,
    base_tol: float = 0.16,
    n_peaks_90: int | None = None,
) -> dict[str, Any] | None:
    if len(exp_tth) == 0 or not candidate_peaks:
        return None

    theor_tth, theor_rel = _extract_in_range_theoretical(candidate_peaks, anode_wl, x_min, x_max)
    n_valid = len(theor_tth)
    if n_valid == 0:
        return None

    zero_shift = _estimate_zero_shift(theor_tth, theor_rel, exp_tth)
    shifted_tth = theor_tth + zero_shift
    windows = dynamic_window(theor_tth, base_tol=base_tol)

    diff_mat = np.abs(shifted_tth[:, np.newaxis] - exp_tth[np.newaxis, :])
    hit_mat = diff_mat <= windows[:, np.newaxis]

    matched_mask = np.zeros(n_valid, dtype=bool)
    matched_exp_rel = np.zeros(n_valid, dtype=np.float64)
    matched_err = np.zeros(n_valid, dtype=np.float64)
    explained_exp_indices: set[int] = set()

    for i in range(n_valid):
        hits = np.where(hit_mat[i])[0]
        if len(hits) == 0:
            continue
        best_pos = hits[int(np.argmin(diff_mat[i, hits] / (exp_rel[hits] + 0.1)))]
        matched_mask[i] = True
        matched_exp_rel[i] = float(exp_rel[best_pos])
        matched_err[i] = float(diff_mat[i, best_pos])
        explained_exp_indices.add(int(best_pos))

    n_matched = int(np.sum(matched_mask))
    if n_matched == 0:
        return None

    theor_sum = float(np.sum(theor_rel))
    theor_precision = float(np.sum(theor_rel[matched_mask]) / theor_sum) if theor_sum > 0.0 else 0.0

    ref_k = min(len(exp_rel), max(n_valid, 3))
    exp_ref_sum = float(np.sum(exp_rel[:ref_k]))
    explained_sum = float(sum(exp_rel[j] for j in explained_exp_indices))
    exp_recall = min(1.0, explained_sum / exp_ref_sum) if exp_ref_sum > 0.0 else 0.0

    denom = float(np.linalg.norm(theor_rel) * np.linalg.norm(matched_exp_rel))
    cos_sim = float(np.dot(theor_rel, matched_exp_rel) / denom) if denom > 0.0 else 0.0
    exp_max_matched = float(np.max(matched_exp_rel)) if n_matched > 0 else 0.0
    if exp_max_matched > 0.0:
        exp_scaled = matched_exp_rel / exp_max_matched
        l1_err = float(np.sum(np.abs(theor_rel - exp_scaled)) / np.sum(theor_rel + exp_scaled))
        l1_sim = max(0.0, 1.0 - l1_err)
    else:
        l1_sim = 0.0
    intensity_sim = 0.5 * cos_sim + 0.5 * l1_sim
    if n_matched == 1 and n_valid > 1:
        intensity_sim *= 0.5

    matched_w = theor_rel[matched_mask]
    mean_abs_err = float(np.sum(matched_w * matched_err[matched_mask]) / np.sum(matched_w))
    eff_err = mean_abs_err + 0.25 * abs(zero_shift)
    pos_score = float(np.exp(-((eff_err / 0.12) ** 2)))

    raw_score = (
        0.30 * theor_precision
        + 0.25 * exp_recall
        + 0.25 * intensity_sim
        + 0.20 * pos_score
    )

    if not matched_mask[0]:
        raw_score *= 0.5

    if n_peaks_90 is not None and n_peaks_90 > 0:
        excess = max(1.0, n_peaks_90 / max(len(exp_tth) * 2.5, 15.0))
        if excess > 1.0:
            raw_score /= 1.0 + 0.25 * float(np.log(excess))

    final_score = round(max(0.0, min(100.0, raw_score * 100.0)), 1)
    return {
        "match_score": final_score,
        "theor_precision": round(theor_precision, 3),
        "exp_recall": round(exp_recall, 3),
        "intensity_sim": round(intensity_sim, 3),
        "pos_error": round(mean_abs_err, 4),
        "zero_shift_est": round(zero_shift, 4),
        "peaks_matched": n_matched,
        "peaks_valid": n_valid,
        "match_ratio": round(n_matched / n_valid, 3),
    }


def calculate_fast_match(
    x_exp: np.ndarray,
    y_exp: np.ndarray,
    candidates: list[dict[str, Any]],
    anode_wl: float,
    deduplicate: bool = True,
) -> list[dict[str, Any]]:
    exp_tth, exp_rel, x_min, x_max = prepare_experimental_peaks(x_exp, y_exp, anode_wl)
    if len(exp_tth) == 0:
        return []

    survivors: list[dict[str, Any]] = []
    for c in candidates:
        peaks = c.get("theoreticalPeaks") or c.get("TheoreticalPeaks") or []
        metrics = score_candidate_peaks(
            exp_tth, exp_rel, x_min, x_max, peaks, anode_wl, base_tol=0.18, n_peaks_90=c.get("n_peaks_90")
        )
        if metrics is None or metrics["match_score"] < 15.0:
            continue
        survivors.append({**c, **metrics})

    survivors.sort(key=lambda item: item["match_score"], reverse=True)
    if deduplicate:
        survivors = deduplicate_by_peaks(survivors)
    return survivors[:50]
