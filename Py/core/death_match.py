from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from core.dedup import deduplicate_by_peaks
from core.scoring import prepare_experimental_peaks, score_candidate_peaks


@dataclass
class Rigor:
    base_tol: float = 0.24
    min_score: float = 20.0
    min_theor_precision: float = 0.30
    min_exp_recall: float = 0.20
    min_matches: int = 1

    def tighten(self, step: int, max_matches_cap: int) -> "Rigor":
        t = min(step / 20.0, 1.0)
        return Rigor(
            base_tol=max(0.24 - 0.17 * t, 0.07),
            min_score=min(20.0 + 55.0 * t, 75.0),
            min_theor_precision=min(0.30 + 0.55 * t, 0.85),
            min_exp_recall=min(0.20 + 0.55 * t, 0.75),
            min_matches=min(1 + step // 4, max_matches_cap),
        )


def _apply_rigor(
    exp_tth: np.ndarray,
    exp_rel: np.ndarray,
    x_min: float,
    x_max: float,
    candidates: list[dict[str, Any]],
    wl: float,
    r: Rigor,
) -> list[dict[str, Any]]:
    survivors: list[dict[str, Any]] = []
    for c in candidates:
        peaks = c.get("theoreticalPeaks") or c.get("TheoreticalPeaks") or []
        if not peaks:
            continue
        metrics = score_candidate_peaks(
            exp_tth, exp_rel, x_min, x_max, peaks, wl, base_tol=r.base_tol, n_peaks_90=c.get("n_peaks_90")
        )
        if metrics is None:
            continue
        if (
            metrics["match_score"] < r.min_score
            or metrics["theor_precision"] < r.min_theor_precision
            or metrics["exp_recall"] < r.min_exp_recall
            or metrics["peaks_matched"] < min(r.min_matches, metrics["peaks_valid"])
        ):
            continue
        survivors.append({**c, **metrics})

    survivors.sort(key=lambda x: x["match_score"], reverse=True)
    return deduplicate_by_peaks(survivors)


def run_adaptive_death_match(
    x_exp: np.ndarray,
    y_exp: np.ndarray,
    candidates: list[dict[str, Any]],
    anode_wl: float,
    target_k: int = 40,
    max_steps: int = 20,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    exp_tth, exp_rel, x_min, x_max = prepare_experimental_peaks(x_exp, y_exp, anode_wl)
    if len(exp_tth) == 0:
        return []

    max_peaks_in_pool = max(
        (len(c.get("theoreticalPeaks") or c.get("TheoreticalPeaks") or []) for c in candidates),
        default=1,
    )
    max_matches_cap = max(1, min(max_peaks_in_pool, 5))

    rigor = Rigor()
    last_stable: list[dict[str, Any]] = []

    for step in range(max_steps + 1):
        result = _apply_rigor(exp_tth, exp_rel, x_min, x_max, candidates, anode_wl, rigor)
        n = len(result)

        if n >= target_k:
            last_stable = result[:target_k]

        if n == target_k:
            return last_stable

        if n < target_k:
            if last_stable:
                return last_stable
            return result

        rigor = rigor.tighten(step + 1, max_matches_cap)

    if last_stable:
        return last_stable
    return _apply_rigor(exp_tth, exp_rel, x_min, x_max, candidates, anode_wl, Rigor())[:target_k]
