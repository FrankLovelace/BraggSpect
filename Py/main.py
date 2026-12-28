from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any, List, Optional

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from pydantic import BaseModel, ConfigDict

from core.accel import get_device_info
from core.cif_loader import prefetch_cifs
from core.constants import ANODES
from core.death_match import run_adaptive_death_match
from core.decision import (
    collapse_defect_variants,
    compute_residual_spectrum,
    evaluate_decision,
    filter_by_elements,
)
from core.dedup import deduplicate_by_cell
from core.hanawalt import extract_all_peaks, extract_top_peaks
from core.rietveld_engine import (
    extract_candidate_profile_data,
    refine_candidate,
    refine_multiphase,
)
from core.scoring import calculate_fast_match
from core.stripping import estimate_background, rachinger_correction


DB_PATH = Path(os.environ.get("HANAWALT_DB_PATH", str(BASE_DIR.parent / "bd" / "HanawaltIndex.db")))

DEFAULT_CORS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
]
cors_env = os.environ.get("CORS_ORIGINS", "")
CORS_ORIGINS = [o.strip() for o in cors_env.split(",") if o.strip()] if cors_env else DEFAULT_CORS

app = FastAPI(title="DRX Math Engine - Adaptive Pipeline")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class DrxRequest(BaseModel):
    anode: str
    two_theta: List[float]
    intensity: List[float]
    is_stripped: bool


class PipelineRequest(BaseModel):
    ids: List[int]
    x: List[float]
    y: List[float]
    anode: str
    required_elements: Optional[List[str]] = None
    excluded_elements: Optional[List[str]] = None
    allowed_elements: Optional[List[str]] = None


class SimulationRequest(BaseModel):
    peaks: List[Any]
    anode: str
    tmin: float
    tmax: float


class CandidateInput(BaseModel):
    model_config = ConfigDict(extra="allow")


class RietveldPruningRequest(BaseModel):
    x: List[float]
    y: List[float]
    candidates: List[CandidateInput]
    anode: str = "Cu"
    required_elements: Optional[List[str]] = None
    excluded_elements: Optional[List[str]] = None
    allowed_elements: Optional[List[str]] = None
    use_cif: bool = True
    device: str = "auto"


class CifReflectionsRequest(BaseModel):
    x: List[float]
    y: List[float]
    candidates: List[CandidateInput]
    anode: str = "Cu"
    required_elements: Optional[List[str]] = None
    excluded_elements: Optional[List[str]] = None
    allowed_elements: Optional[List[str]] = None
    use_cif: bool = True


class ResidualRequest(BaseModel):
    x: List[float]
    y: List[float]
    refined_y: List[float]
    anode: str = "Cu"


class MultiphaseRequest(BaseModel):
    x: List[float]
    y: List[float]
    candidates: List[CandidateInput]
    anode: str = "Cu"
    use_cif: bool = True


def _open_db_readonly() -> sqlite3.Connection:
    if not DB_PATH.is_file():
        raise HTTPException(status_code=503, detail=f"Hanawalt database not found at {DB_PATH}")
    try:
        return sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=10.0)
    except sqlite3.Error as exc:
        raise HTTPException(status_code=503, detail=f"Failed to open database: {exc}") from exc


def _extract_lattice(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "a": candidate.get("a") if candidate.get("a") is not None else candidate.get("A"),
        "b": candidate.get("b") if candidate.get("b") is not None else candidate.get("B"),
        "c": candidate.get("c") if candidate.get("c") is not None else candidate.get("C"),
        "alpha": candidate.get("alpha") or candidate.get("Alpha") or 90.0,
        "beta": candidate.get("beta") or candidate.get("Beta") or 90.0,
        "gamma": candidate.get("gamma") or candidate.get("Gamma") or 90.0,
        "space_group": candidate.get("spaceGroup") or candidate.get("space_group") or "",
    }


def _prefetch_with_fallbacks(candidate_dicts: list[dict[str, Any]]) -> None:
    fetched = prefetch_cifs([c["id"] for c in candidate_dicts if c.get("id") is not None])
    fallback_ids: list[int] = []
    for c in candidate_dicts:
        cid = c.get("id")
        if cid is not None and not fetched.get(int(cid), False):
            for vid in (c.get("variant_ids") or c.get("variantIds") or [])[:2]:
                fallback_ids.append(vid)
    if fallback_ids:
        fb_fetched = prefetch_cifs(fallback_ids)
        for c in candidate_dicts:
            cid = c.get("id")
            if cid is not None and not fetched.get(int(cid), False):
                for vid in (c.get("variant_ids") or c.get("variantIds") or [])[:2]:
                    if fb_fetched.get(int(vid), False):
                        c["id"] = int(vid)
                        break


def _refine_single_candidate(
    payload: tuple[dict[str, Any], np.ndarray, np.ndarray, float, bool, str]
) -> dict[str, Any] | None:
    candidate, x_exp, y_exp, wl, use_cif, device = payload
    try:
        lattice = _extract_lattice(candidate)
        cid = candidate.get("id") if use_cif else None
        r_wp, y_fit, _, stats = refine_candidate(
            x_exp,
            y_exp,
            lattice,
            wl,
            cod_id=cid,
            allow_cif_download=False,
            device=device,
        )
        if r_wp >= 999.0:
            return None
        return {
            **candidate,
            "fom": stats["fom"],
            "matchScore": stats["fom"],
            "gof": stats["gof"],
            "r_wp": stats["r_wp"],
            "r_wp_net": stats["r_wp_net"],
            "space_group": stats["space_group"] or candidate.get("spaceGroup") or "",
            "crystal_system": stats["crystal_system"],
            "has_structure_factors": stats["has_structure_factors"],
            "compute_backend": stats["compute_backend"],
            "compute_device": stats["compute_device"],
            "refined_cell": stats["cell"],
            "refined_y": y_fit,
            "is_refined": True,
            "details": {
                "intensity_corr": stats["intensity_corr"],
                "density_penalty": stats["density_penalty"],
                "n_theor": stats["n_theor_peaks"],
                "zero_shift": stats["zero_shift"],
                "r_wp_net": stats["r_wp_net"],
                "profile_r2": stats["profile_r2"],
                "profile_cosine": stats["profile_cosine"],
                "exp_coverage": stats["exp_coverage"],
                "ghost_fraction": stats["ghost_fraction"],
                "r_pref": stats["r_pref"],
                "has_structure_factors": stats["has_structure_factors"],
                "crystal_system": stats["crystal_system"],
                "space_group": stats["space_group"],
                "compute_backend": stats["compute_backend"],
                "compute_device": stats["compute_device"],
            },
        }
    except Exception:
        return None


def _extract_single_profile(
    payload: tuple[float, float, dict[str, Any], float, bool]
) -> dict[str, Any] | None:
    x_min, x_max, candidate, wl, use_cif = payload
    try:
        return extract_candidate_profile_data(
            x_min, x_max, candidate, wl, use_cif=use_cif, allow_cif_download=False
        )
    except Exception:
        return None


@app.get("/")
def read_root():
    return {"status": "online", "mode": "Adaptive-HPC-Active"}


@app.get("/health")
def health_check():
    with _open_db_readonly() as conn:
        row = conn.execute("SELECT COUNT(*) FROM hanawalt_peaks").fetchone()
    return {
        "status": "healthy",
        "db_path": str(DB_PATH),
        "peaks_indexed": int(row[0]) if row else 0,
    }


@app.get("/api/math/device")
def math_device():
    return get_device_info("auto")


@app.post("/api/math/process")
def process_drx(data: DrxRequest):
    if data.anode not in ANODES:
        raise HTTPException(status_code=400, detail="Ánodo no soportado")
    if len(data.two_theta) == 0 or len(data.two_theta) != len(data.intensity):
        raise HTTPException(status_code=400, detail="Vectores two_theta e intensity inválidos")

    wl_k1 = ANODES[data.anode]["ka1"]
    wl_k2 = ANODES[data.anode]["ka2"]
    x = np.asarray(data.two_theta, dtype=np.float64)
    y = np.asarray(data.intensity, dtype=np.float64)

    y_final = rachinger_correction(x, y, wl_k1, wl_k2) if not data.is_stripped else y
    top_peaks = extract_top_peaks(x, y_final, wl_k1, num_peaks=9)

    return {
        "status": "success",
        "cleaned_intensity": y_final.tolist(),
        "top_peaks": top_peaks,
    }


@app.post("/api/math/pipeline-score")
def pipeline_score(data: PipelineRequest):
    if len(data.x) == 0 or len(data.x) != len(data.y):
        raise HTTPException(status_code=400, detail="Vectores x e y inválidos")
    if not data.ids:
        return {"status": "SUCCESS", "mode": "EMPTY", "candidates": []}

    candidates_dict: dict[int, dict[str, Any]] = {}
    unique_ids = list(dict.fromkeys(data.ids))
    chunk_size = 900

    try:
        with _open_db_readonly() as conn:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(materials)").fetchall()}
            has_sg = "space_group" in cols
            has_np90 = "n_peaks_90" in cols
            extra_select = ""
            if has_sg:
                extra_select += ", m.space_group"
            if has_np90:
                extra_select += ", m.n_peaks_90"
            for start in range(0, len(unique_ids), chunk_size):
                batch = unique_ids[start:start + chunk_size]
                placeholders = ",".join(["?"] * len(batch))
                query = (
                    f"SELECT p.cod_id, p.d_spacing, p.intensity, m.formula{extra_select} "
                    f"FROM hanawalt_peaks p LEFT JOIN materials m ON p.cod_id = m.cod_id "
                    f"WHERE p.cod_id IN ({placeholders})"
                )
                for row in conn.execute(query, batch):
                    cid = int(row[0])
                    if cid not in candidates_dict:
                        entry: dict[str, Any] = {
                            "id": cid,
                            "formula": row[3] or "",
                            "theoreticalPeaks": [],
                        }
                        col_idx = 4
                        if has_sg:
                            if row[col_idx]:
                                entry["spaceGroup"] = str(row[col_idx])
                            col_idx += 1
                        if has_np90:
                            if row[col_idx] is not None:
                                entry["n_peaks_90"] = int(row[col_idx])
                        candidates_dict[cid] = entry
                    candidates_dict[cid]["theoreticalPeaks"].append({
                        "d_spacing": float(row[1]),
                        "intensity": float(row[2]),
                    })
    except HTTPException:
        raise
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail=f"SQLite error: {exc}") from exc

    candidate_list = filter_by_elements(
        list(candidates_dict.values()),
        required_elements=data.required_elements,
        excluded_elements=data.excluded_elements,
        allowed_elements=data.allowed_elements,
    )
    total_input = len(candidate_list)

    x_exp = np.asarray(data.x, dtype=np.float64)
    y_exp = np.asarray(data.y, dtype=np.float64)
    wl = ANODES.get(data.anode, ANODES["Cu"])["ka1"]

    avg_peaks = (
        sum(len(c["theoreticalPeaks"]) for c in candidate_list) / total_input
        if total_input > 0
        else 0.0
    )
    adaptive_target_k = 15 if avg_peaks >= 6.0 else 40

    if total_input > adaptive_target_k:
        survivors = run_adaptive_death_match(x_exp, y_exp, candidate_list, wl, target_k=adaptive_target_k)
        mode = "ADAPTIVE_DEATH_MATCH"
    else:
        survivors = calculate_fast_match(x_exp, y_exp, candidate_list, wl)
        mode = "FAST_MATCH"

    return {
        "status": "SUCCESS",
        "mode": mode,
        "candidates": survivors,
    }


@app.post("/api/math/simulate-peaks")
def simulate_peaks(data: SimulationRequest):
    if data.tmax <= data.tmin:
        raise HTTPException(status_code=400, detail="Rango tmin/tmax inválido")

    wl = ANODES.get(data.anode, ANODES["Cu"])["ka1"]
    x_theor = np.linspace(data.tmin, data.tmax, 2000)
    y_theor = np.zeros_like(x_theor)

    for p in data.peaks:
        if isinstance(p, dict):
            d = p.get("dSpacing") or p.get("d_spacing") or p.get("DSpacing") or p.get("d")
            intensity = p.get("intensity") or p.get("Intensity") or 100.0
        else:
            d = getattr(p, "dSpacing", getattr(p, "d_spacing", getattr(p, "DSpacing", getattr(p, "d", 0))))
            intensity = getattr(p, "intensity", getattr(p, "Intensity", 100.0))

        if d and float(d) > 0.0:
            sin_th = wl / (2.0 * float(d))
            if sin_th <= 1.0:
                tth = float(np.degrees(np.arcsin(sin_th)) * 2.0)
                if data.tmin <= tth <= data.tmax:
                    y_theor += float(intensity) * np.exp(-((x_theor - tth) ** 2) / (2.0 * 0.08**2))

    max_y = float(np.max(y_theor))
    if max_y > 0.0:
        y_theor = (y_theor / max_y) * 1000.0

    return {"x": x_theor.tolist(), "y": y_theor.tolist()}


@app.post("/api/math/rietveld-pruning")
def rietveld_pruning(data: RietveldPruningRequest):
    if len(data.x) == 0 or len(data.x) != len(data.y):
        raise HTTPException(status_code=400, detail="Vectores x e y inválidos")

    x_exp = np.asarray(data.x, dtype=np.float64)
    y_exp = np.asarray(data.y, dtype=np.float64)
    wl = ANODES.get(data.anode, ANODES["Cu"])["ka1"]
    dev_info = get_device_info(data.device)
    active_backend = dev_info["backend"]

    raw_dicts = [c.model_dump() for c in data.candidates]
    filtered = filter_by_elements(
        raw_dicts,
        required_elements=data.required_elements,
        excluded_elements=data.excluded_elements,
        allowed_elements=data.allowed_elements,
    )
    candidate_dicts = deduplicate_by_cell(filtered)

    if not candidate_dicts:
        decision = evaluate_decision([], x_exp, y_exp, wl)
        return {
            "decision": decision,
            "candidates": [],
            "compute_backend": active_backend,
            "compute_device": dev_info["device_name"],
        }

    if data.use_cif:
        _prefetch_with_fallbacks(candidate_dicts)

    tasks = [(c, x_exp, y_exp, wl, data.use_cif, active_backend) for c in candidate_dicts]

    if len(tasks) == 1:
        raw_results = [_refine_single_candidate(tasks[0])]
    elif active_backend != "cpu":
        max_workers = min(os.cpu_count() or 1, len(tasks), 6)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            raw_results = list(executor.map(_refine_single_candidate, tasks))
    else:
        max_workers = min(os.cpu_count() or 1, len(tasks), 8)
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp.get_context("spawn")) as executor:
            raw_results = list(executor.map(_refine_single_candidate, tasks))

    valid_results = [r for r in raw_results if r is not None]
    refined_results = collapse_defect_variants(valid_results)
    decision = evaluate_decision(refined_results, x_exp, y_exp, wl)

    return {
        "decision": decision,
        "candidates": refined_results,
        "compute_backend": active_backend,
        "compute_device": dev_info["device_name"],
    }


@app.post("/api/math/cif-reflections")
def cif_reflections(data: CifReflectionsRequest):
    if len(data.x) == 0 or len(data.x) != len(data.y):
        raise HTTPException(status_code=400, detail="Vectores x e y inválidos")

    x_exp = np.asarray(data.x, dtype=np.float64)
    y_exp = np.asarray(data.y, dtype=np.float64)
    wl = ANODES.get(data.anode, ANODES["Cu"])["ka1"]

    raw_dicts = [c.model_dump() for c in data.candidates]
    filtered = filter_by_elements(
        raw_dicts,
        required_elements=data.required_elements,
        excluded_elements=data.excluded_elements,
        allowed_elements=data.allowed_elements,
    )
    candidate_dicts = deduplicate_by_cell(filtered)

    bg_snip = estimate_background(x_exp, y_exp)
    y_net = np.maximum(y_exp - bg_snip, 0.0)
    max_net = float(np.max(y_net)) if len(y_net) > 0 else 0.0
    dy = np.diff(y_exp)
    noise_sigma = 1.4826 * float(np.median(np.abs(dy - np.median(dy)))) / np.sqrt(2.0) if len(dy) > 0 else 0.0
    noise_floor = max(noise_sigma * 3.0, max_net * 0.015)
    exp_peaks = extract_all_peaks(x_exp, y_exp, wl)

    if not candidate_dicts:
        return {
            "bg_snip": bg_snip.tolist(),
            "noise_floor": round(noise_floor, 4),
            "exp_peaks": exp_peaks,
            "candidates": [],
        }

    if data.use_cif:
        _prefetch_with_fallbacks(candidate_dicts)

    x_min, x_max = float(x_exp[0]), float(x_exp[-1])
    tasks = [(x_min, x_max, c, wl, data.use_cif) for c in candidate_dicts]

    if len(tasks) == 1:
        profiles = [_extract_single_profile(tasks[0])]
    else:
        max_workers = min(os.cpu_count() or 1, len(tasks), 8)
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp.get_context("spawn")) as executor:
            profiles = list(executor.map(_extract_single_profile, tasks))

    valid_profiles = [p for p in profiles if p is not None]
    return {
        "bg_snip": np.round(bg_snip, 4).tolist(),
        "noise_floor": round(noise_floor, 4),
        "exp_peaks": exp_peaks,
        "candidates": valid_profiles,
    }


@app.post("/api/math/residual-peaks")
def residual_peaks(data: ResidualRequest):
    if len(data.x) == 0 or len(data.x) != len(data.y) or len(data.x) != len(data.refined_y):
        raise HTTPException(status_code=400, detail="Vectores x, y y refined_y inválidos")

    wl = ANODES.get(data.anode, ANODES["Cu"])["ka1"]
    x = np.asarray(data.x, dtype=np.float64)
    y = np.asarray(data.y, dtype=np.float64)
    yf = np.asarray(data.refined_y, dtype=np.float64)
    y_res, peaks = compute_residual_spectrum(x, y, yf, wl)

    return {
        "residual_y": y_res.tolist(),
        "residual_peaks": peaks,
    }


@app.post("/api/math/rietveld-multiphase")
def rietveld_multiphase(data: MultiphaseRequest):
    if len(data.x) == 0 or len(data.x) != len(data.y):
        raise HTTPException(status_code=400, detail="Vectores x e y inválidos")
    if len(data.candidates) < 2:
        raise HTTPException(status_code=400, detail="Se requieren al menos 2 fases para refinamiento multifase")

    x_exp = np.asarray(data.x, dtype=np.float64)
    y_exp = np.asarray(data.y, dtype=np.float64)
    wl = ANODES.get(data.anode, ANODES["Cu"])["ka1"]
    candidate_dicts = [c.model_dump() for c in data.candidates]

    if data.use_cif:
        _prefetch_with_fallbacks(candidate_dicts)

    return refine_multiphase(
        x_exp,
        y_exp,
        candidate_dicts,
        wl,
        allow_cif_download=False,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
