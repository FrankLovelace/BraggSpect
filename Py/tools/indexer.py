from __future__ import annotations

import argparse
import io
import json
import logging
import multiprocessing as mp
import os
from pathlib import Path
import re
import sqlite3
import sys
import warnings

import numpy as np
from pymatgen.analysis.diffraction.xrd import ATOMIC_SCATTERING_PARAMS, XRDCalculator
from pymatgen.core import Element
from pymatgen.io.cif import CifParser
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from tqdm import tqdm

warnings.filterwarnings("ignore")
logging.getLogger("pymatgen").setLevel(logging.CRITICAL)

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core.accel import ROCM_INSTALL_HINT, resolve_torch_device

DEFAULT_CIF_ROOT = os.environ.get("CIF_ROOT", str(BASE_DIR / "SVN" / "cod_cifs"))
DEFAULT_DB_PATH = os.environ.get("HANAWALT_DB_PATH", str(BASE_DIR.parent / "bd" / "HanawaltIndex.db"))
FAILED_LOG_PATH = str(Path(__file__).resolve().parent / "failed_cifs.json")
WAVELENGTH_CU_KA1 = 1.54060

_SG_RE = re.compile(
    r"(?:_space_group_name_H-M_alt|_symmetry_space_group_name_H-M)\s+['\"]?([^'\"\r\n]+)['\"]?",
    re.IGNORECASE,
)
_NAME_RE = re.compile(
    r"(?:_chemical_name_mineral|_chemical_name_common)\s+['\"]?([^'\"\r\n;]+)['\"]?",
    re.IGNORECASE,
)

_WORKER_SYM_MAP: dict[str, int] = {}


def _init_gpu_parser(sym_map: dict[str, int]) -> None:
    global _WORKER_SYM_MAP
    _WORKER_SYM_MAP = sym_map
    warnings.filterwarnings("ignore")
    logging.getLogger("pymatgen").setLevel(logging.CRITICAL)


def _init_cpu_worker() -> None:
    warnings.filterwarnings("ignore")
    logging.getLogger("pymatgen").setLevel(logging.CRITICAL)


def get_path_for_id(cif_root: str, cod_id: int) -> str:
    s = str(cod_id).zfill(7)
    return os.path.join(cif_root, s[0], s[1:3], s[3:5], f"{cod_id}.cif")


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS materials ("
        "cod_id INTEGER PRIMARY KEY, formula TEXT, name TEXT, space_group TEXT, "
        "a REAL, b REAL, c REAL, alpha REAL, beta REAL, gamma REAL, n_peaks_90 INTEGER)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS hanawalt_peaks ("
        "cod_id INTEGER, d_spacing REAL, intensity REAL, rank INTEGER)"
    )
    existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(materials)").fetchall()}
    for col_name, col_type in [
        ("space_group", "TEXT"),
        ("a", "REAL"),
        ("b", "REAL"),
        ("c", "REAL"),
        ("alpha", "REAL"),
        ("beta", "REAL"),
        ("gamma", "REAL"),
        ("n_peaks_90", "INTEGER"),
    ]:
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE materials ADD COLUMN {col_name} {col_type}")
    conn.commit()


def create_indexes(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE INDEX IF NOT EXISTS idx_d_top5 ON hanawalt_peaks(d_spacing) WHERE rank <= 5")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_d ON hanawalt_peaks(d_spacing)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_cod_id ON hanawalt_peaks(cod_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_formula ON materials(formula)")
    conn.execute("ANALYZE")
    conn.commit()


def discover_local_cifs(cif_root: str) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    root_path = Path(cif_root)
    if not root_path.is_dir():
        return found
    for dirpath, _, filenames in os.walk(root_path):
        for fn in filenames:
            if not fn.endswith(".cif"):
                continue
            stem = fn[:-4]
            if stem.isdigit():
                found.append((int(stem), os.path.join(dirpath, fn)))
    found.sort(key=lambda item: item[0])
    return found


def fetch_cod_names() -> dict[int, str]:
    try:
        import mysql.connector
    except ImportError:
        return {}
    try:
        db = mysql.connector.connect(
            host="sql.crystallography.net",
            user="cod_reader",
            password="",
            database="cod",
            connection_timeout=8,
        )
        cur = db.cursor()
        cur.execute("SELECT file, COALESCE(NULLIF(commonname, ''), NULLIF(chemname, ''), '') FROM data WHERE a IS NOT NULL AND a > 0")
        names = {int(r[0]): str(r[1] or "") for r in cur.fetchall()}
        db.close()
        return names
    except Exception:
        return {}


def _extract_header_meta(content: str) -> tuple[str, str]:
    sg_m = _SG_RE.search(content)
    sg = sg_m.group(1).strip() if sg_m else ""
    if sg in ("?", "."):
        sg = ""
    nm_m = _NAME_RE.search(content)
    nm = nm_m.group(1).strip() if nm_m else ""
    if nm in ("?", "."):
        nm = ""
    return sg, nm


def _extract_struct_meta(struct, content: str) -> tuple[str, str, str, tuple[float, float, float, float, float, float]]:
    sg_symbol, cif_name = _extract_header_meta(content)
    if not sg_symbol and len(struct) <= 200:
        try:
            sg_symbol = SpacegroupAnalyzer(struct, symprec=0.1).get_space_group_symbol()
        except Exception:
            sg_symbol = ""
    lat = struct.lattice
    cell = (
        round(float(lat.a), 5),
        round(float(lat.b), 5),
        round(float(lat.c), 5),
        round(float(lat.alpha), 3),
        round(float(lat.beta), 3),
        round(float(lat.gamma), 3),
    )
    return struct.composition.reduced_formula, cif_name, sg_symbol, cell


def _cpu_worker(task: tuple[int, str, int, float]) -> dict:
    cod_id, path, max_peaks, tth_max = task
    if not os.path.exists(path):
        return {"status": "error", "id": cod_id, "reason": "File not found"}

    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        parser = CifParser(io.StringIO(content))
        structures = parser.parse_structures(primitive=False)
        if not structures:
            return {"status": "error", "id": cod_id, "reason": "No structure in CIF"}
        struct = structures[0]

        xrd_calc = XRDCalculator(wavelength="CuKa1")
        pattern = xrd_calc.get_pattern(struct, two_theta_range=(0.0, tth_max))
        valid_indices = np.where(pattern.y > 1.0)[0]
        if len(valid_indices) == 0:
            return {"status": "error", "id": cod_id, "reason": "No peaks > 1%"}

        n_peaks_90 = int(np.sum((pattern.y > 2.0) & (pattern.x <= 90.0)))
        idx = np.argsort(pattern.y[valid_indices])[::-1]
        top_peaks = []
        for rank_i in range(min(max_peaks, len(idx))):
            sel = valid_indices[idx[rank_i]]
            top_peaks.append((round(float(pattern.d_hkls[sel]), 4), round(float(pattern.y[sel]), 1), rank_i + 1))

        formula, cif_name, sg_symbol, cell = _extract_struct_meta(struct, content)
        return {
            "status": "success",
            "id": cod_id,
            "formula": formula,
            "name": cif_name,
            "space_group": sg_symbol,
            "cell": cell,
            "n_peaks_90": n_peaks_90,
            "peaks": top_peaks,
        }
    except Exception as exc:
        return {"status": "error", "id": cod_id, "reason": f"Parse Error: {str(exc)[:100]}"}


def _parse_for_gpu(task: tuple[int, str]) -> dict:
    cod_id, path = task
    if not os.path.exists(path):
        return {"status": "error", "id": cod_id, "reason": "File not found"}

    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        parser = CifParser(io.StringIO(content))
        structures = parser.parse_structures(primitive=False)
        if not structures:
            return {"status": "error", "id": cod_id, "reason": "No structure in CIF"}
        struct = structures[0]

        coords_list = []
        z_list = []
        occ_list = []
        sym_map = _WORKER_SYM_MAP
        for site in struct:
            fc = site.frac_coords
            for sp, occ in site.species.items():
                occ_f = float(occ)
                if occ_f <= 0.0:
                    continue
                sym = getattr(sp, "symbol", None)
                if sym not in sym_map:
                    el = getattr(sp, "element", None)
                    sym = getattr(el, "symbol", "H") if el is not None else "H"
                z_idx = sym_map.get(sym, 0)
                coords_list.append(fc)
                z_list.append(z_idx)
                occ_list.append(occ_f)

        if not coords_list:
            return {"status": "error", "id": cod_id, "reason": "No valid atomic sites"}

        formula, cif_name, sg_symbol, cell = _extract_struct_meta(struct, content)
        return {
            "status": "parsed",
            "id": cod_id,
            "formula": formula,
            "name": cif_name,
            "space_group": sg_symbol,
            "cell": cell,
            "frac_coords": np.asarray(coords_list, dtype=np.float32),
            "z_indices": np.asarray(z_list, dtype=np.int64),
            "occupancies": np.asarray(occ_list, dtype=np.float32),
            "lattice_matrix": np.asarray(struct.lattice.matrix, dtype=np.float32),
            "abc": np.asarray(struct.lattice.abc, dtype=np.float32),
        }
    except Exception as exc:
        return {"status": "error", "id": cod_id, "reason": f"Parse Error: {str(exc)[:100]}"}


def _build_scattering_tables(torch, device):
    elems = list(ATOMIC_SCATTERING_PARAMS.keys())
    a_list, b_list, z_list = [], [], []
    sym_to_idx: dict[str, int] = {}

    for i, sym in enumerate(elems):
        p = ATOMIC_SCATTERING_PARAMS[sym]
        a_vals = [0.0] * 4
        b_vals = [0.0] * 4
        for j in range(min(4, len(p))):
            a_vals[j] = float(p[j][0])
            b_vals[j] = float(p[j][1])
        try:
            z_val = float(Element(sym).Z)
        except Exception:
            z_val = 1.0
        a_list.append(a_vals)
        b_list.append(b_vals)
        z_list.append(z_val)
        sym_to_idx[sym] = i

    return (
        torch.tensor(a_list, device=device, dtype=torch.float32),
        torch.tensor(b_list, device=device, dtype=torch.float32),
        torch.tensor(z_list, device=device, dtype=torch.float32),
        sym_to_idx,
    )


def _gpu_compute_xrd(parsed: dict, max_peaks: int, tth_max: float, torch, device, a_tab, b_tab, z_tab) -> dict:
    try:
        with torch.no_grad():
            frac_coords = torch.from_numpy(parsed["frac_coords"]).to(device)
            z_indices = torch.from_numpy(parsed["z_indices"]).to(device)
            occ = torch.from_numpy(parsed["occupancies"]).to(device)
            lat_mat = torch.from_numpy(parsed["lattice_matrix"]).to(device)
            rec_mat = torch.linalg.inv(lat_mat).t()

            d_min = WAVELENGTH_CU_KA1 / (2.0 * np.sin(np.radians(min(tth_max, 178.0) / 2.0)))
            abc = parsed["abc"]
            mh = min(int(np.ceil(float(abc[0]) / d_min)) + 1, 26)
            mk = min(int(np.ceil(float(abc[1]) / d_min)) + 1, 26)
            ml = min(int(np.ceil(float(abc[2]) / d_min)) + 1, 26)

            rh = torch.arange(-mh, mh + 1, device=device)
            rk = torch.arange(-mk, mk + 1, device=device)
            rl = torch.arange(-ml, ml + 1, device=device)
            hkl = torch.cartesian_prod(rh, rk, rl).float()
            hkl = hkl[(hkl != 0).any(dim=1)]

            ghkl = hkl @ rec_mat
            d_inv = torch.norm(ghkl, dim=1)
            max_d_inv = 1.0 / d_min
            mask = (d_inv > 1e-4) & (d_inv <= max_d_inv)
            if not mask.any():
                return {"status": "error", "id": parsed["id"], "reason": "No reflections in range"}

            hkl = hkl[mask]
            d_inv = d_inv[mask]

            s2 = (0.5 * d_inv) ** 2
            a = a_tab[z_indices]
            b = b_tab[z_indices]
            z = z_tab[z_indices]

            n_hkl = len(hkl)
            n_atoms = len(z_indices)
            intensities = torch.zeros(n_hkl, device=device, dtype=torch.float32)
            chunk = max(64, min(4096, 200000 // max(n_atoms, 1)))
            two_pi = 2.0 * float(np.pi)

            for i in range(0, n_hkl, chunk):
                end = i + chunk
                h_c = hkl[i:end]
                s2_c = s2[i:end]
                gauss_sum = (a.unsqueeze(0) * torch.exp(-b.unsqueeze(0) * s2_c.unsqueeze(1).unsqueeze(2))).sum(dim=2)
                f_ij = (z.unsqueeze(0) - 41.78214 * s2_c.unsqueeze(1) * gauss_sum) * occ.unsqueeze(0)
                phases = two_pi * (h_c @ frac_coords.t())
                real = (f_ij * torch.cos(phases)).sum(dim=1)
                imag = (f_ij * torch.sin(phases)).sum(dim=1)
                intensities[i:end] = real * real + imag * imag

            sin_th = (0.5 * WAVELENGTH_CU_KA1 * d_inv).clamp(1e-6, 1.0)
            theta = torch.asin(sin_th)
            tth = torch.rad2deg(theta) * 2.0
            lp = (1.0 + torch.cos(2.0 * theta) ** 2) / (torch.sin(theta) ** 2 * torch.cos(theta)).clamp(min=1e-8)
            intensities = intensities * lp

            tth_bin = (tth * 100.0).round()
            uniq_bins, inv_idx = torch.unique(tth_bin, return_inverse=True)
            summed_i = torch.zeros_like(uniq_bins).scatter_add_(0, inv_idx, intensities)

            max_i = float(summed_i.max().item())
            if max_i <= 0.0:
                return {"status": "error", "id": parsed["id"], "reason": "Zero max intensity"}

            rel_i = (summed_i / max_i) * 100.0
            uniq_tth = uniq_bins / 100.0
            valid = rel_i > 1.0
            if not valid.any():
                return {"status": "error", "id": parsed["id"], "reason": "No peaks > 1%"}

            n_peaks_90 = int(((rel_i > 2.0) & (uniq_tth <= 90.0)).sum().item())
            v_tth = uniq_tth[valid]
            v_rel = rel_i[valid]
            k = min(max_peaks, len(v_rel))
            top_v, top_idx = torch.topk(v_rel, k=k)
            top_tth = v_tth[top_idx].cpu().numpy()
            top_v_np = top_v.cpu().numpy()

            peaks = []
            for rank_i, (tth_val, int_val) in enumerate(zip(top_tth, top_v_np), start=1):
                d_val = WAVELENGTH_CU_KA1 / (2.0 * np.sin(np.radians(float(tth_val) / 2.0)))
                peaks.append((round(float(d_val), 4), round(float(int_val), 1), rank_i))

            return {
                "status": "success",
                "id": parsed["id"],
                "formula": parsed["formula"],
                "name": parsed["name"],
                "space_group": parsed["space_group"],
                "cell": parsed["cell"],
                "n_peaks_90": n_peaks_90,
                "peaks": peaks,
            }
    except Exception as exc:
        return {"status": "error", "id": parsed["id"], "reason": f"GPU Error: {str(exc)[:100]}"}


def _write_result(cursor: sqlite3.Cursor, msg: dict, cod_names: dict[int, str]) -> None:
    cid = msg["id"]
    a, b, c, alpha, beta, gamma = msg["cell"]
    name = cod_names.get(cid) or msg.get("name") or ""
    cursor.execute(
        "INSERT OR REPLACE INTO materials "
        "(cod_id, formula, name, space_group, a, b, c, alpha, beta, gamma, n_peaks_90) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (cid, msg["formula"], name, msg["space_group"], a, b, c, alpha, beta, gamma, msg["n_peaks_90"]),
    )
    cursor.execute("DELETE FROM hanawalt_peaks WHERE cod_id = ?", (cid,))
    cursor.executemany(
        "INSERT INTO hanawalt_peaks (cod_id, d_spacing, intensity, rank) VALUES (?, ?, ?, ?)",
        [(cid, p[0], p[1], p[2]) for p in msg["peaks"]],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BraggSpect COD SQLite Indexer")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu", action="store_true")
    mode.add_argument("--gpu", action="store_true")
    mode.add_argument("--cuda", action="store_true")
    mode.add_argument("--rocm", action="store_true")
    parser.add_argument("--peaks", type=int, default=15)
    parser.add_argument("--tth-max", type=float, default=90.0)
    parser.add_argument("--workers", type=int, default=max(1, min((os.cpu_count() or 4) - 2, 22)))
    parser.add_argument("--cif-root", type=str, default=DEFAULT_CIF_ROOT)
    parser.add_argument("--db", type=str, default=DEFAULT_DB_PATH)
    parser.add_argument("--failed-log", type=str, default=FAILED_LOG_PATH)
    parser.add_argument("--reindex", action="store_true")
    parser.add_argument("--skip-mysql-names", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.rocm:
        pref = "rocm"
    elif args.cuda:
        pref = "cuda"
    elif args.gpu:
        pref = "gpu"
    else:
        pref = "cpu"

    torch_mod = None
    device = None
    backend_tag = "cpu"
    device_label = ""
    a_tab = b_tab = z_tab = None
    sym_map: dict[str, int] = {}

    if pref != "cpu":
        torch_mod, device, backend_tag, device_label = resolve_torch_device(pref)
        if backend_tag == "cpu":
            if pref == "rocm":
                print(f"AMD ROCm no disponible en PyTorch; instala con: {ROCM_INSTALL_HINT}")
            else:
                print(f"GPU ({pref.upper()}) no disponible; cambiando a modo --cpu")
        else:
            a_tab, b_tab, z_tab, sym_map = _build_scattering_tables(torch_mod, device)
            print(f"Modo {backend_tag.upper()} activo: {device_label} | workers CPU parseo: {args.workers}")

    use_gpu = backend_tag != "cpu"

    if not use_gpu:
        print(f"Modo CPU activo | workers: {args.workers} | peaks: {args.peaks} | tth_max: {args.tth_max}")

    local_cifs = discover_local_cifs(args.cif_root)
    if not local_cifs:
        print(f"No se encontraron archivos .cif en {args.cif_root}")
        sys.exit(1)

    cod_names = {} if args.skip_mysql_names else fetch_cod_names()

    conn = sqlite3.connect(args.db)
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute("PRAGMA cache_size = -200000")
    ensure_schema(conn)

    if args.reindex:
        already_indexed: set[int] = set()
    else:
        already_indexed = {
            row[0]
            for row in conn.execute(
                "SELECT cod_id FROM hanawalt_peaks GROUP BY cod_id HAVING COUNT(*) >= ?",
                (args.peaks,),
            )
        }

    pending = [(cid, p) for cid, p in local_cifs if cid not in already_indexed]
    if args.limit > 0:
        pending = pending[: args.limit]

    total = len(pending)
    if total == 0:
        create_indexes(conn)
        conn.close()
        print("Base de datos ya actualizada.")
        return

    cursor = conn.cursor()
    failed_records: list[dict] = []
    processed = 0
    errors = 0

    pbar = tqdm(total=total, desc=backend_tag.upper() if use_gpu else "CPU", unit="mat", mininterval=5.0)

    if use_gpu:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.workers, initializer=_init_gpu_parser, initargs=(sym_map,)) as pool:
            for parsed in pool.imap_unordered(_parse_for_gpu, pending, chunksize=32):
                if parsed["status"] != "parsed":
                    failed_records.append({"id": parsed["id"], "reason": parsed["reason"]})
                    errors += 1
                    pbar.set_postfix({"ok": processed, "err": errors})
                    pbar.update(1)
                    continue
                msg = _gpu_compute_xrd(parsed, args.peaks, args.tth_max, torch_mod, device, a_tab, b_tab, z_tab)
                if msg["status"] == "success":
                    _write_result(cursor, msg, cod_names)
                    processed += 1
                    if processed % 5000 == 0:
                        conn.commit()
                else:
                    failed_records.append({"id": msg["id"], "reason": msg["reason"]})
                    errors += 1
                pbar.set_postfix({"ok": processed, "err": errors})
                pbar.update(1)
    else:
        tasks = [(cid, path, args.peaks, args.tth_max) for cid, path in pending]
        with mp.Pool(processes=args.workers, initializer=_init_cpu_worker) as pool:
            for msg in pool.imap_unordered(_cpu_worker, tasks, chunksize=32):
                if msg["status"] == "success":
                    _write_result(cursor, msg, cod_names)
                    processed += 1
                    if processed % 5000 == 0:
                        conn.commit()
                else:
                    failed_records.append({"id": msg["id"], "reason": msg["reason"]})
                    errors += 1
                pbar.set_postfix({"ok": processed, "err": errors})
                pbar.update(1)

    pbar.close()
    conn.commit()
    create_indexes(conn)
    conn.close()

    with open(args.failed_log, "w", encoding="utf-8") as f:
        json.dump(failed_records, f, indent=2)

    print(f"Finalizado: {processed} indexados, {errors} errores.")


if __name__ == "__main__":
    main()
