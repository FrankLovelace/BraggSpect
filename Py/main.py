from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any, List

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from pydantic import BaseModel, ConfigDict

from core.constants import ANODES
from core.death_match import run_adaptive_death_match
from core.dedup import deduplicate_by_cell
from core.hanawalt import extract_top_peaks
from core.rietveld_engine import refine_candidate
from core.scoring import calculate_fast_match
from core.stripping import rachinger_correction


DB_PATH = Path(os.environ.get("HANAWALT_DB_PATH", str(BASE_DIR / "HanawaltIndex.db")))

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
    }


def _refine_single_candidate(payload: tuple[dict[str, Any], np.ndarray, np.ndarray, float]) -> dict[str, Any] | None:
    candidate, x_exp, y_exp, wl = payload
    try:
        lattice = _extract_lattice(candidate)
        r_wp, y_fit, _, stats = refine_candidate(x_exp, y_exp, lattice, wl)
        if r_wp >= 999.0:
            return None
        return {
            **candidate,
            "fom": stats["fom"],
            "matchScore": stats["fom"],
            "gof": stats["gof"],
            "r_wp": stats["r_wp"],
            "refined_y": y_fit,
            "is_refined": True,
            "details": {
                "intensity_corr": stats["intensity_corr"],
                "density_penalty": stats["density_penalty"],
                "n_theor": stats["n_theor_peaks"],
                "zero_shift": stats["zero_shift"],
            },
        }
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
            sg_select = ", m.space_group" if has_sg else ""
            for start in range(0, len(unique_ids), chunk_size):
                batch = unique_ids[start:start + chunk_size]
                placeholders = ",".join(["?"] * len(batch))
                query = (
                    f"SELECT p.cod_id, p.d_spacing, p.intensity, m.formula{sg_select} "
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
                        if has_sg and row[4]:
                            entry["spaceGroup"] = str(row[4])
                        candidates_dict[cid] = entry
                    candidates_dict[cid]["theoreticalPeaks"].append({
                        "d_spacing": float(row[1]),
                        "intensity": float(row[2]),
                    })
    except HTTPException:
        raise
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail=f"SQLite error: {exc}") from exc

    candidate_list = list(candidates_dict.values())
    total_input = len(candidate_list)

    x_exp = np.asarray(data.x, dtype=np.float64)
    y_exp = np.asarray(data.y, dtype=np.float64)
    wl = ANODES.get(data.anode, ANODES["Cu"])["ka1"]

    if total_input > 40:
        survivors = run_adaptive_death_match(x_exp, y_exp, candidate_list, wl, target_k=40)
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
    if not data.candidates:
        return []

    x_exp = np.asarray(data.x, dtype=np.float64)
    y_exp = np.asarray(data.y, dtype=np.float64)
    wl = ANODES.get(data.anode, ANODES["Cu"])["ka1"]

    candidate_dicts = deduplicate_by_cell([c.model_dump() for c in data.candidates])
    tasks = [(c, x_exp, y_exp, wl) for c in candidate_dicts]

    if len(tasks) == 1:
        raw_results = [_refine_single_candidate(tasks[0])]
    else:
        max_workers = min(os.cpu_count() or 1, len(tasks), 8)
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            raw_results = list(executor.map(_refine_single_candidate, tasks))

    refined_results = [r for r in raw_results if r is not None]
    refined_results.sort(key=lambda item: item["fom"], reverse=True)
    return refined_results


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
