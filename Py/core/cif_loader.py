from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import logging
import os
from pathlib import Path
import time
from typing import Any
import warnings

import httpx
import numpy as np
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.io.cif import CifParser
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

warnings.filterwarnings("ignore")
logging.getLogger("pymatgen").setLevel(logging.CRITICAL)

BASE_DIR = Path(__file__).resolve().parent.parent
CIF_CACHE_DIR = Path(os.environ.get("CIF_CACHE_DIR", str(BASE_DIR / "cif_cache")))
LOCAL_COD_SVN_DIR = Path(os.environ.get("CIF_ROOT", str(BASE_DIR / "SVN" / "cod_cifs")))
COD_CIF_URLS = [
    "https://www.crystallography.net/cod/{cod_id}.cif",
    "https://qiserver.ugr.es/cod/{cod_id}.cif",
]
HTTP_HEADERS = {"User-Agent": "BraggSpect/0.3"}


def _local_svn_path(cod_id: int) -> Path:
    s = str(cod_id).zfill(7)
    return LOCAL_COD_SVN_DIR / s[0] / s[1:3] / s[3:5] / f"{cod_id}.cif"


def _cache_path(cod_id: int) -> Path:
    return CIF_CACHE_DIR / f"{cod_id}.cif"


def _download_cif(cid: int, client: httpx.Client, retries: int = 3) -> str | None:
    for attempt in range(retries):
        url = COD_CIF_URLS[attempt % len(COD_CIF_URLS)].format(cod_id=cid)
        try:
            resp = client.get(url)
            if resp.status_code == 200 and resp.text.strip():
                cached = _cache_path(cid)
                CIF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                tmp_path = cached.with_suffix(f".{os.getpid()}.{attempt}.tmp")
                tmp_path.write_text(resp.text, encoding="utf-8")
                os.replace(tmp_path, cached)
                return resp.text
            if resp.status_code in (404, 410):
                return None
        except Exception:
            pass
        if attempt + 1 < retries:
            time.sleep(0.5 * (2**attempt))
    return None


def get_cif_text(cod_id: int, allow_download: bool = True, timeout: float = 15.0) -> str | None:
    try:
        cid = int(cod_id)
    except (TypeError, ValueError):
        return None
    if cid <= 0:
        return None

    cached = _cache_path(cid)
    if cached.is_file() and cached.stat().st_size > 0:
        return cached.read_text(encoding="utf-8", errors="ignore")

    svn_file = _local_svn_path(cid)
    if svn_file.is_file() and svn_file.stat().st_size > 0:
        return svn_file.read_text(encoding="utf-8", errors="ignore")

    if not allow_download:
        return None

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=HTTP_HEADERS) as client:
        return _download_cif(cid, client)


def prefetch_cifs(cod_ids: list[int], max_workers: int = 2) -> dict[int, bool]:
    unique_ids: list[int] = []
    seen: set[int] = set()
    for raw_id in cod_ids:
        try:
            cid = int(raw_id)
        except (TypeError, ValueError):
            continue
        if cid > 0 and cid not in seen:
            seen.add(cid)
            unique_ids.append(cid)

    if not unique_ids:
        return {}

    missing = [cid for cid in unique_ids if not _cache_path(cid).is_file() and not _local_svn_path(cid).is_file()]
    results = {cid: True for cid in unique_ids if cid not in missing}
    if not missing:
        return results

    workers = min(max_workers, len(missing))
    limits = httpx.Limits(max_connections=workers, max_keepalive_connections=workers)
    with httpx.Client(timeout=15.0, follow_redirects=True, headers=HTTP_HEADERS, limits=limits) as client:
        def _fetch(cid: int) -> tuple[int, bool]:
            return cid, _download_cif(cid, client) is not None

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for cid, ok in pool.map(_fetch, missing):
                results[cid] = ok
    return results


def _lp_raw(tth_deg: np.ndarray) -> np.ndarray:
    th = np.radians(tth_deg / 2.0)
    cos2th = np.cos(np.radians(tth_deg))
    return (1.0 + cos2th**2) / np.clip(np.sin(th) ** 2 * np.cos(th), 1e-10, None)


def _infer_crystal_system_from_cell(a: float, b: float, c: float, al: float, be: float, ga: float) -> str:
    tol_len = 1e-3
    tol_ang = 0.2
    right_al = abs(al - 90.0) < tol_ang
    right_be = abs(be - 90.0) < tol_ang
    right_ga = abs(ga - 90.0) < tol_ang
    eq_ab = abs(a - b) / max(a, b) < tol_len
    eq_bc = abs(b - c) / max(b, c) < tol_len

    if right_al and right_be and right_ga:
        if eq_ab and eq_bc:
            return "cubic"
        if eq_ab:
            return "tetragonal"
        return "orthorhombic"
    if right_al and right_be and abs(ga - 120.0) < tol_ang and eq_ab:
        return "hexagonal"
    if eq_ab and eq_bc and abs(al - be) < tol_ang and abs(be - ga) < tol_ang:
        return "trigonal"
    if (right_al and right_ga) or (right_al and right_be) or (right_be and right_ga):
        return "monoclinic"
    return "triclinic"


def _to_hkl3(raw_hkl: tuple[int, ...]) -> tuple[int, int, int]:
    if len(raw_hkl) == 4:
        return int(raw_hkl[0]), int(raw_hkl[1]), int(raw_hkl[3])
    return int(raw_hkl[0]), int(raw_hkl[1]), int(raw_hkl[2])


def load_cif_reflections(
    cod_id: int,
    anode_wl: float,
    tth_max: float,
    allow_download: bool = True,
) -> dict[str, Any] | None:
    cif_text = get_cif_text(cod_id, allow_download=allow_download)
    if not cif_text:
        return None

    try:
        parser = CifParser(io.StringIO(cif_text))
        structures = parser.parse_structures(primitive=False)
        if not structures:
            return None
        struct = structures[0]
    except Exception:
        return None

    lat = struct.lattice
    cell = {
        "a": float(lat.a),
        "b": float(lat.b),
        "c": float(lat.c),
        "alpha": float(lat.alpha),
        "beta": float(lat.beta),
        "gamma": float(lat.gamma),
    }

    try:
        sga = SpacegroupAnalyzer(struct, symprec=0.1)
        crystal_system = str(sga.get_crystal_system()).lower()
        space_group = str(sga.get_space_group_symbol())
        sg_number = int(sga.get_space_group_number())
    except Exception:
        crystal_system = _infer_crystal_system_from_cell(
            cell["a"], cell["b"], cell["c"], cell["alpha"], cell["beta"], cell["gamma"]
        )
        space_group = ""
        sg_number = 0

    tth_cap = min(float(tth_max) + 3.0, 178.0)
    try:
        xrd_calc = XRDCalculator(wavelength=float(anode_wl))
        pattern = xrd_calc.get_pattern(struct, scaled=False, two_theta_range=(0.0, tth_cap))
    except Exception:
        return None

    if len(pattern.x) == 0:
        return None

    y_arr = np.asarray(pattern.y, dtype=np.float64)
    x_arr = np.asarray(pattern.x, dtype=np.float64)
    max_y = float(np.max(y_arr))
    if max_y <= 0.0:
        return None

    lp_vals = _lp_raw(x_arr)
    f2_total = y_arr / np.maximum(lp_vals, 1e-10)
    thr = max_y * 1e-4

    hkls_out: list[tuple[int, int, int]] = []
    weights_out: list[float] = []

    for i in range(len(x_arr)):
        if y_arr[i] < thr:
            continue
        families = pattern.hkls[i]
        if not families:
            continue
        mult_sum = float(sum(f.get("multiplicity", 1) for f in families))
        if mult_sum <= 0.0:
            mult_sum = float(len(families))
        for fam in families:
            hkl3 = _to_hkl3(fam["hkl"])
            frac = float(fam.get("multiplicity", 1)) / mult_sum
            hkls_out.append(hkl3)
            weights_out.append(float(f2_total[i]) * frac)

    if not hkls_out:
        return None

    hkl_arr = np.asarray(hkls_out, dtype=np.float64)
    weight_arr = np.asarray(weights_out, dtype=np.float64)
    try:
        density = float(struct.density)
    except Exception:
        density = 0.0

    return {
        "cod_id": int(cod_id),
        "formula": struct.composition.reduced_formula,
        "crystal_system": crystal_system,
        "space_group": space_group,
        "sg_number": sg_number,
        "cell": cell,
        "volume": float(struct.volume),
        "density": density,
        "hkl": hkl_arr,
        "f2_mult": weight_arr,
    }
