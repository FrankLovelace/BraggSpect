from __future__ import annotations

import re
from typing import Any
import numpy as np

from core.dedup import _normalize_sg, _sg_compatible
from core.hanawalt import extract_all_peaks
from core.stripping import estimate_background


_ELEMENT_RE = re.compile(r"[A-Z][a-z]?")
_FLOAT_STOICH_RE = re.compile(r"\d+\.\d+")


def normalize_element_symbol(symbol: str) -> str:
    s = symbol.strip()
    if not s:
        return ""
    return s[0].upper() + s[1:].lower()


def extract_elements(formula: str | None) -> set[str]:
    if not formula:
        return set()
    cleaned = formula.strip()
    if not cleaned or cleaned.upper() == "N/A":
        return set()
    return set(_ELEMENT_RE.findall(cleaned))


def is_stoichiometric_simple(formula: str | None) -> bool:
    if not formula:
        return False
    return _FLOAT_STOICH_RE.search(formula) is None


def filter_by_elements(
    candidates: list[dict[str, Any]],
    required_elements: list[str] | None = None,
    excluded_elements: list[str] | None = None,
    allowed_elements: list[str] | None = None,
) -> list[dict[str, Any]]:
    req = {normalize_element_symbol(e) for e in (required_elements or []) if e.strip()}
    exc = {normalize_element_symbol(e) for e in (excluded_elements or []) if e.strip()}
    allw = {normalize_element_symbol(e) for e in (allowed_elements or []) if e.strip()}

    if not req and not exc and not allw:
        return candidates

    filtered: list[dict[str, Any]] = []
    for c in candidates:
        elems = extract_elements(c.get("formula"))
        if not elems:
            if not req and not allw:
                filtered.append(c)
            continue
        if req and not req.issubset(elems):
            continue
        if exc and (elems & exc):
            continue
        if allw and not elems.issubset(allw):
            continue
        filtered.append(c)
    return filtered


def _norm_sg(sg: str | None) -> str:
    return _normalize_sg(sg)


def _cells_close(cell_a: dict[str, Any] | None, cell_b: dict[str, Any] | None, rel_tol: float = 0.015) -> bool:
    if not cell_a or not cell_b:
        return False
    try:
        la = sorted([float(cell_a["a"]), float(cell_a["b"]), float(cell_a["c"])])
        lb = sorted([float(cell_b["a"]), float(cell_b["b"]), float(cell_b["c"])])
    except (KeyError, TypeError, ValueError):
        return False
    return all(abs(x - y) / max(x, y, 1e-6) <= rel_tol for x, y in zip(la, lb))


def rank_refined_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(candidates) <= 1:
        return list(candidates)

    ordered = sorted(candidates, key=lambda c: float(c.get("fom", 0.0)), reverse=True)
    changed = True
    while changed:
        changed = False
        for i in range(len(ordered) - 1):
            a = ordered[i]
            b = ordered[i + 1]
            if float(a.get("fom", 0.0)) - float(b.get("fom", 0.0)) <= 0.8:
                a_simple = is_stoichiometric_simple(a.get("formula"))
                b_simple = is_stoichiometric_simple(b.get("formula"))
                a_n = len(extract_elements(a.get("formula"))) or 99
                b_n = len(extract_elements(b.get("formula"))) or 99
                b_better = (b_simple and not a_simple) or (b_simple == a_simple and b_n < a_n)
                if b_better:
                    ordered[i], ordered[i + 1] = b, a
                    changed = True
    return ordered


def collapse_defect_variants(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ranked = rank_refined_candidates(candidates)
    kept: list[dict[str, Any]] = []

    for c in ranked:
        elems = frozenset(extract_elements(c.get("formula")))
        sg = _norm_sg(c.get("space_group") or c.get("spaceGroup"))
        cell = c.get("refined_cell") or c.get("details", {}).get("cell") or {
            "a": c.get("a"), "b": c.get("b"), "c": c.get("c")
        }

        merged = False
        if elems and sg:
            for rep in kept:
                rep_elems = frozenset(extract_elements(rep.get("formula")))
                rep_sg = _norm_sg(rep.get("space_group") or rep.get("spaceGroup"))
                rep_cell = rep.get("refined_cell") or rep.get("details", {}).get("cell") or {
                    "a": rep.get("a"), "b": rep.get("b"), "c": rep.get("c")
                }
                if elems == rep_elems and _sg_compatible(sg, rep_sg) and _cells_close(cell, rep_cell):
                    rep["cluster_size"] = int(rep.get("cluster_size") or 1) + int(c.get("cluster_size") or 1)
                    variants = list(rep.get("variant_ids") or [])
                    cid = c.get("id")
                    if cid is not None and cid not in variants and len(variants) < 20:
                        variants.append(cid)
                    rep["variant_ids"] = variants
                    merged = True
                    break

        if not merged:
            kept.append(dict(c))

    return kept


def compute_residual_spectrum(
    x_exp: np.ndarray,
    y_exp: np.ndarray,
    y_fit: np.ndarray,
    anode_wl: float,
    min_rel_to_orig: float = 0.06,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    x = np.asarray(x_exp, dtype=np.float64)
    y = np.asarray(y_exp, dtype=np.float64)
    yf = np.asarray(y_fit, dtype=np.float64)

    bg = estimate_background(x, y)
    y_obs_net = np.maximum(y - bg, 0.0)
    y_fit_net = np.maximum(yf - bg, 0.0)
    y_res_net = np.maximum(y_obs_net - y_fit_net, 0.0)
    y_res_full = bg + y_res_net

    max_orig = float(np.max(y_obs_net))
    if max_orig <= 0.0:
        return y_res_full, []

    raw_peaks = extract_all_peaks(x, y_res_full, anode_wl, min_rel_prominence=0.05)
    significant: list[dict[str, Any]] = []
    for p in raw_peaks:
        if float(p["net_intensity"]) >= max_orig * min_rel_to_orig:
            significant.append({
                **p,
                "rel_to_original": round(float(p["net_intensity"] / max_orig), 4),
            })

    return y_res_full, significant[:9]


def evaluate_decision(
    refined_candidates: list[dict[str, Any]],
    x_exp: np.ndarray,
    y_exp: np.ndarray,
    anode_wl: float,
) -> dict[str, Any]:
    if not refined_candidates:
        return {
            "status": "NO_CONFIDENT_MATCH",
            "winner_id": None,
            "winner_name": None,
            "winner_formula": None,
            "confidence": 0.0,
            "fom_margin": 0.0,
            "rwp_ratio": 1.0,
            "tied_ids": [],
            "distinguishing_elements": [],
            "residual_peaks": [],
            "message": "Ningún candidato superó el refinamiento físico.",
        }

    top1 = refined_candidates[0]
    fom1 = float(top1.get("fom", 0.0))
    details1 = top1.get("details") or {}
    r2_1 = float(details1.get("profile_r2", 0.0))
    cov1 = float(details1.get("exp_coverage", 0.0))
    ghost1 = float(details1.get("ghost_fraction", 1.0))
    cos1 = float(details1.get("profile_cosine", 0.0))
    icorr1 = float(details1.get("intensity_corr", 0.0))
    rwp_net_1 = float(details1.get("r_wp_net", 999.0))
    fom_margin_raw = round(fom1 - float(refined_candidates[1].get("fom", 0.0)), 2) if len(refined_candidates) > 1 else round(fom1, 2)

    residual_peaks: list[dict[str, Any]] = []
    if top1.get("refined_y"):
        _, residual_peaks = compute_residual_spectrum(
            x_exp, y_exp, np.asarray(top1["refined_y"], dtype=np.float64), anode_wl
        )

    max_res_rel = max((float(p.get("rel_to_original", 0.0)) for p in residual_peaks), default=0.0)

    if (
        0.25 <= cov1 < 0.78
        and ghost1 <= 0.22
        and cos1 >= 0.45
        and (icorr1 >= 0.60 or r2_1 >= 0.25)
        and len(residual_peaks) >= 2
        and (r2_1 < 0.88 or max_res_rel >= 0.15)
    ):
        return {
            "status": "MULTIPHASE_SUSPECTED",
            "winner_id": top1.get("id"),
            "winner_name": top1.get("name"),
            "winner_formula": top1.get("formula"),
            "confidence": round(fom1, 1),
            "fom_margin": fom_margin_raw,
            "rwp_ratio": 1.0,
            "tied_ids": [],
            "distinguishing_elements": [],
            "residual_peaks": residual_peaks,
            "message": f"Fase primaria {top1.get('formula', '')} detectada (cobertura {cov1*100:.0f}%), pero quedan {len(residual_peaks)} picos residuales sin explicar (posible muestra multifase).",
        }

    if fom1 < 65.0 or r2_1 < 0.50 or ghost1 > 0.35:
        return {
            "status": "NO_CONFIDENT_MATCH",
            "winner_id": top1.get("id"),
            "winner_name": top1.get("name"),
            "winner_formula": top1.get("formula"),
            "confidence": round(fom1, 1),
            "fom_margin": fom_margin_raw,
            "rwp_ratio": 1.0,
            "tied_ids": [],
            "distinguishing_elements": [],
            "residual_peaks": residual_peaks,
            "message": "Ningún candidato alcanza ajuste físico suficiente (R² o cobertura demasiado bajos).",
        }

    tied: list[dict[str, Any]] = []
    for c in refined_candidates[1:]:
        fom_c = float(c.get("fom", 0.0))
        rwp_net_c = float((c.get("details") or {}).get("r_wp_net", 999.0))
        margin = fom1 - fom_c
        ratio = rwp_net_c / max(rwp_net_1, 1.0)
        if margin < 5.0 and ratio < 1.25:
            tied.append(c)

    if len(refined_candidates) > 1:
        fom2 = float(refined_candidates[1].get("fom", 0.0))
        rwp_net_2 = float((refined_candidates[1].get("details") or {}).get("r_wp_net", 999.0))
        fom_margin = round(fom1 - fom2, 2)
        rwp_ratio = round(rwp_net_2 / max(rwp_net_1, 1.0), 3)
    else:
        fom_margin = round(fom1, 2)
        rwp_ratio = 9.99

    if not tied and fom1 >= 75.0 and r2_1 >= 0.70:
        return {
            "status": "CONFIRMED_SINGLE",
            "winner_id": top1.get("id"),
            "winner_name": top1.get("name"),
            "winner_formula": top1.get("formula"),
            "confidence": round(fom1, 1),
            "fom_margin": fom_margin,
            "rwp_ratio": rwp_ratio,
            "tied_ids": [],
            "distinguishing_elements": [],
            "residual_peaks": residual_peaks,
            "message": f"Candidato único confirmado: {top1.get('name') or top1.get('formula')} (FOM {fom1:.1f}%, margen +{fom_margin:.1f}).",
        }

    top_elems = extract_elements(top1.get("formula"))
    diff_elems: set[str] = set()
    for tc in tied:
        diff_elems |= top_elems.symmetric_difference(extract_elements(tc.get("formula")))

    tied_formulas = [tc.get("formula") or str(tc.get("id")) for tc in tied[:3]]
    elems_sorted = sorted(diff_elems)
    elem_hint = f" Elementos diferenciadores: {', '.join(elems_sorted)}." if elems_sorted else ""

    return {
        "status": "AMBIGUOUS_TIE",
        "winner_id": top1.get("id"),
        "winner_name": top1.get("name"),
        "winner_formula": top1.get("formula"),
        "confidence": round(fom1, 1),
        "fom_margin": fom_margin,
        "rwp_ratio": rwp_ratio,
        "tied_ids": [tc.get("id") for tc in tied],
        "distinguishing_elements": elems_sorted,
        "residual_peaks": residual_peaks,
        "message": f"Empate físico entre {top1.get('formula', '')} y {', '.join(tied_formulas)}.{elem_hint}",
    }
