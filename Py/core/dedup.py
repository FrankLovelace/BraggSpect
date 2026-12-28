from __future__ import annotations

from collections import defaultdict
import math
import re
from typing import Any


_TOKEN_RE = re.compile(r"([A-Z][a-z]?|\(|\)|\d*\.?\d+)")


def normalize_formula(formula: str | None) -> str:
    if not formula:
        return ""
    cleaned = formula.strip()
    if not cleaned or cleaned.upper() == "N/A":
        return ""

    tokens = _TOKEN_RE.findall(cleaned)
    if not tokens:
        return re.sub(r"\s+", "", cleaned).lower()

    stack: list[dict[str, float]] = [defaultdict(float)]
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok == "(":
            stack.append(defaultdict(float))
            i += 1
        elif tok == ")":
            group = stack.pop() if len(stack) > 1 else defaultdict(float)
            mult = 1.0
            if i + 1 < n and not tokens[i + 1][0].isalpha() and tokens[i + 1] not in ("(", ")"):
                try:
                    mult = float(tokens[i + 1])
                    i += 1
                except ValueError:
                    mult = 1.0
            for el, cnt in group.items():
                stack[-1][el] += cnt * mult
            i += 1
        elif tok[0].isalpha():
            cnt = 1.0
            if i + 1 < n and not tokens[i + 1][0].isalpha() and tokens[i + 1] not in ("(", ")"):
                try:
                    cnt = float(tokens[i + 1])
                    i += 1
                except ValueError:
                    cnt = 1.0
            stack[-1][tok] += cnt
            i += 1
        else:
            i += 1

    counts = stack[0]
    if not counts:
        return re.sub(r"\s+", "", cleaned).lower()

    vals = [v for v in counts.values() if v > 0.0]
    if not vals:
        return ""
    min_val = min(vals)
    norm_vals = {el: v / min_val for el, v in counts.items() if v > 0.0}

    parts = []
    for el in sorted(norm_vals):
        v = norm_vals[el]
        if abs(v - round(v)) < 1e-2:
            parts.append(f"{el}{int(round(v))}")
        else:
            parts.append(f"{el}{v:.2f}")
    return "".join(parts)


_ENANTIOMORPH_MAP = {
    "p41": "p41/43",
    "p43": "p41/43",
    "p4122": "p4122/4322",
    "p4322": "p4122/4322",
    "p41212": "p41212/43212",
    "p43212": "p41212/43212",
    "p31": "p31/32",
    "p32": "p31/32",
    "p3112": "p3112/3212",
    "p3212": "p3112/3212",
    "p3121": "p3121/3221",
    "p3221": "p3121/3221",
    "p61": "p61/65",
    "p65": "p61/65",
    "p62": "p62/64",
    "p64": "p62/64",
    "p6122": "p6122/6522",
    "p6522": "p6122/6522",
    "p6222": "p6222/6422",
    "p6422": "p6222/6422",
    "p4132": "p4132/4332",
    "p4332": "p4132/4332",
}


def _normalize_sg(sg: str | None) -> str:
    if not sg:
        return ""
    cleaned = re.sub(r"\([^)]*\)", "", str(sg))
    cleaned = cleaned.split(":")[0]
    cleaned = re.sub(r"\s+[sz]\s*$", "", cleaned.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"[\s_]+", "", cleaned).lower()
    return _ENANTIOMORPH_MAP.get(cleaned, cleaned)


def _sg_compatible(sg_a: str, sg_b: str) -> bool:
    if not sg_a or not sg_b:
        return True
    if sg_a == sg_b:
        return True
    return sg_a == "p1" or sg_b == "p1"


def _extract_top_d(candidate: dict[str, Any], k: int = 5) -> list[float]:
    peaks = candidate.get("theoreticalPeaks") or candidate.get("TheoreticalPeaks") or []
    pairs: list[tuple[float, float]] = []
    for p in peaks:
        d = p.get("d_spacing") or p.get("dSpacing") or p.get("DSpacing") or p.get("d")
        inten = p.get("intensity") or p.get("Intensity") or 0.0
        if d is not None:
            try:
                df = float(d)
                if df > 0.0:
                    pairs.append((float(inten), df))
            except (TypeError, ValueError):
                continue
    pairs.sort(key=lambda x: x[0], reverse=True)
    return sorted([d for _, d in pairs[:k]], reverse=True)


def _peaks_similar(d_a: list[float], d_b: list[float], rel_d_tol: float) -> bool:
    if not d_a or not d_b:
        return False
    n = min(len(d_a), len(d_b), 3)
    if n == 0:
        return False
    req_hits = n if n <= 2 else 2
    hits = 0
    used: set[int] = set()
    for da in d_a[:n]:
        best_j = -1
        best_err = rel_d_tol + 1.0
        for j, db in enumerate(d_b[: max(n, len(d_b))]):
            if j in used:
                continue
            err = abs(da - db) / max(da, db)
            if err <= rel_d_tol and err < best_err:
                best_err = err
                best_j = j
        if best_j >= 0:
            used.add(best_j)
            hits += 1
    return hits >= req_hits


def deduplicate_by_peaks(
    candidates: list[dict[str, Any]],
    rel_d_tol: float = 0.015,
    max_variants: int = 20,
) -> list[dict[str, Any]]:
    clusters: list[dict[str, Any]] = []
    by_formula: dict[str, list[int]] = defaultdict(list)

    for c in candidates:
        cid = c.get("id")
        formula_key = normalize_formula(c.get("formula"))
        sg_key = _normalize_sg(c.get("spaceGroup") or c.get("space_group") or c.get("sg"))
        d_list = _extract_top_d(c)

        matched_idx = -1
        if formula_key:
            for cl_idx in by_formula[formula_key]:
                cl = clusters[cl_idx]
                if not _sg_compatible(sg_key, cl["sg_key"]):
                    continue
                if _peaks_similar(d_list, cl["d_list"], rel_d_tol):
                    matched_idx = cl_idx
                    if cl["sg_key"] == "p1" and sg_key and sg_key != "p1":
                        cl["sg_key"] = sg_key
                    break

        if matched_idx >= 0:
            cl = clusters[matched_idx]
            cl["cluster_size"] += 1
            if cid is not None and len(cl["variant_ids"]) < max_variants:
                cl["variant_ids"].append(cid)
        else:
            cl_idx = len(clusters)
            clusters.append({
                "rep": dict(c),
                "sg_key": sg_key,
                "d_list": d_list,
                "cluster_size": 1,
                "variant_ids": [],
            })
            if formula_key:
                by_formula[formula_key].append(cl_idx)

    result = []
    for cl in clusters:
        rep = cl["rep"]
        existing_size = int(rep.get("cluster_size") or 1)
        existing_variants = list(rep.get("variant_ids") or [])
        merged_variants = existing_variants + [v for v in cl["variant_ids"] if v not in existing_variants]
        rep["cluster_size"] = max(existing_size, cl["cluster_size"])
        rep["variant_ids"] = merged_variants[:max_variants]
        result.append(rep)
    return result


def _extract_cell_tuple(candidate: dict[str, Any]) -> tuple[list[float], list[float]] | None:
    try:
        a = float(candidate.get("a") if candidate.get("a") is not None else candidate.get("A"))
        b = float(candidate.get("b") if candidate.get("b") is not None else candidate.get("B"))
        c = float(candidate.get("c") if candidate.get("c") is not None else candidate.get("C"))
        al = float(candidate.get("alpha") or candidate.get("Alpha") or 90.0)
        be = float(candidate.get("beta") or candidate.get("Beta") or 90.0)
        ga = float(candidate.get("gamma") or candidate.get("Gamma") or 90.0)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (a, b, c, al, be, ga)):
        return None
    if a <= 0.0 or b <= 0.0 or c <= 0.0:
        return None
    return sorted([a, b, c]), sorted([al, be, ga])


def _cells_similar(
    cell_a: tuple[list[float], list[float]] | None,
    cell_b: tuple[list[float], list[float]] | None,
    cell_rel_tol: float,
    angle_tol: float,
) -> bool:
    if cell_a is None or cell_b is None:
        return False
    lens_a, angs_a = cell_a
    lens_b, angs_b = cell_b
    for la, lb in zip(lens_a, lens_b):
        if abs(la - lb) / max(la, lb) > cell_rel_tol:
            return False
    for aa, ab in zip(angs_a, angs_b):
        if abs(aa - ab) > angle_tol:
            return False
    return True


def deduplicate_by_cell(
    candidates: list[dict[str, Any]],
    cell_rel_tol: float = 0.02,
    angle_tol: float = 1.5,
    max_variants: int = 20,
) -> list[dict[str, Any]]:
    clusters: list[dict[str, Any]] = []
    by_formula: dict[str, list[int]] = defaultdict(list)

    for c in candidates:
        cid = c.get("id")
        formula_key = normalize_formula(c.get("formula"))
        sg_key = _normalize_sg(c.get("spaceGroup") or c.get("space_group") or c.get("sg"))
        cell = _extract_cell_tuple(c)

        matched_idx = -1
        if formula_key and cell is not None:
            for cl_idx in by_formula[formula_key]:
                cl = clusters[cl_idx]
                if not _sg_compatible(sg_key, cl["sg_key"]):
                    continue
                if _cells_similar(cell, cl["cell"], cell_rel_tol, angle_tol):
                    matched_idx = cl_idx
                    if cl["sg_key"] == "p1" and sg_key and sg_key != "p1":
                        cl["sg_key"] = sg_key
                    break

        if matched_idx >= 0:
            cl = clusters[matched_idx]
            cl["cluster_size"] += int(c.get("cluster_size") or 1)
            if cid is not None and len(cl["variant_ids"]) < max_variants:
                cl["variant_ids"].append(cid)
        else:
            cl_idx = len(clusters)
            clusters.append({
                "rep": dict(c),
                "sg_key": sg_key,
                "cell": cell,
                "cluster_size": int(c.get("cluster_size") or 1),
                "variant_ids": list(c.get("variant_ids") or []),
            })
            if formula_key:
                by_formula[formula_key].append(cl_idx)

    result = []
    for cl in clusters:
        rep = cl["rep"]
        rep["cluster_size"] = cl["cluster_size"]
        rep["variant_ids"] = cl["variant_ids"][:max_variants]
        result.append(rep)
    return result
