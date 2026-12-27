import io
import json
import logging
import multiprocessing as mp
import os
import sqlite3
import sys
import warnings

import mysql.connector
import numpy as np
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.io.cif import CifParser
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from tqdm import tqdm

warnings.filterwarnings("ignore")
logging.getLogger("pymatgen").setLevel(logging.CRITICAL)

CIF_ROOT = os.environ.get("CIF_ROOT", os.path.join(os.path.dirname(__file__), "..", "SVN", "cod_cifs"))
DB_PATH = os.environ.get("HANAWALT_DB_PATH", os.path.join(os.path.dirname(__file__), "..", "HanawaltIndex.db"))
FAILED_LOG_PATH = os.path.join(os.path.dirname(__file__), "failed_cifs.json")
NUM_WORKERS = max(1, min(os.cpu_count() or 4, 15))
MAX_PEAKS = 15


def get_path_for_id(cod_id: int) -> str:
    s = str(cod_id).zfill(7)
    return os.path.join(CIF_ROOT, s[0], s[1:3], s[3:5], f"{cod_id}.cif")


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS materials ("
        "cod_id INTEGER PRIMARY KEY, formula TEXT, name TEXT, space_group TEXT, "
        "a REAL, b REAL, c REAL, alpha REAL, beta REAL, gamma REAL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS hanawalt_peaks ("
        "cod_id INTEGER, d_spacing REAL, intensity REAL, rank INTEGER)"
    )
    existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(materials)").fetchall()}
    extra_cols = [
        ("space_group", "TEXT"),
        ("a", "REAL"),
        ("b", "REAL"),
        ("c", "REAL"),
        ("alpha", "REAL"),
        ("beta", "REAL"),
        ("gamma", "REAL"),
    ]
    for col_name, col_type in extra_cols:
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE materials ADD COLUMN {col_name} {col_type}")
    conn.commit()


def process_single_cif(cod_id: int) -> dict:
    warnings.filterwarnings("ignore")
    logging.getLogger("pymatgen").setLevel(logging.CRITICAL)

    path = get_path_for_id(cod_id)
    if not os.path.exists(path):
        return {"status": "error", "id": cod_id, "reason": "File not found on disk"}

    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        parser = CifParser(io.StringIO(content))
        struct = parser.parse_structures(primitive=False)[0]

        xrd_calc = XRDCalculator(wavelength="CuKa1")
        pattern = xrd_calc.get_pattern(struct, two_theta_range=(0, 150))

        valid_indices = np.where(pattern.y > 1.0)[0]
        if len(valid_indices) == 0:
            return {"status": "error", "id": cod_id, "reason": "No diffraction peaks found (I > 1%)"}

        idx = np.argsort(pattern.y[valid_indices])[::-1]
        top_peaks = []
        for rank_i in range(min(MAX_PEAKS, len(idx))):
            sel = valid_indices[idx[rank_i]]
            d_val = float(pattern.d_hkls[sel])
            inty = float(pattern.y[sel])
            top_peaks.append((round(d_val, 4), round(inty, 1), rank_i + 1))

        try:
            sg_symbol = SpacegroupAnalyzer(struct, symprec=0.1).get_space_group_symbol()
        except Exception:
            sg_symbol = ""

        lat = struct.lattice
        return {
            "status": "success",
            "id": cod_id,
            "formula": struct.composition.reduced_formula,
            "space_group": sg_symbol,
            "cell": (
                round(float(lat.a), 5),
                round(float(lat.b), 5),
                round(float(lat.c), 5),
                round(float(lat.alpha), 3),
                round(float(lat.beta), 3),
                round(float(lat.gamma), 3),
            ),
            "peaks": top_peaks,
        }
    except Exception as e:
        return {"status": "error", "id": cod_id, "reason": f"Pymatgen Parse Error: {str(e)[:100]}"}


def writer_task(queue, total_to_process: int) -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA cache_size = -100000")
    ensure_schema(conn)
    cursor = conn.cursor()

    failed_records = []
    if os.path.exists(FAILED_LOG_PATH):
        try:
            with open(FAILED_LOG_PATH, "r", encoding="utf-8") as f:
                failed_records = json.load(f)
        except Exception:
            pass

    pbar = tqdm(total=total_to_process, desc="Indexando", unit="mat")
    count = 0
    errors_count = 0

    while True:
        msg = queue.get()
        if msg == "DONE":
            break

        if msg["status"] == "error":
            failed_records.append({"id": msg["id"], "reason": msg["reason"]})
            errors_count += 1
            count += 1
            pbar.set_postfix({"Errores": errors_count})
            pbar.update(1)
            if errors_count % 500 == 0:
                with open(FAILED_LOG_PATH, "w", encoding="utf-8") as f:
                    json.dump(failed_records, f, indent=4)
            continue

        cid = msg["id"]
        a, b, c, alpha, beta, gamma = msg["cell"]
        try:
            cursor.execute(
                "INSERT OR REPLACE INTO materials "
                "(cod_id, formula, name, space_group, a, b, c, alpha, beta, gamma) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (cid, msg["formula"], "", msg["space_group"], a, b, c, alpha, beta, gamma),
            )
            cursor.execute("DELETE FROM hanawalt_peaks WHERE cod_id = ?", (cid,))
            cursor.executemany(
                "INSERT INTO hanawalt_peaks (cod_id, d_spacing, intensity, rank) VALUES (?, ?, ?, ?)",
                [(cid, p[0], p[1], p[2]) for p in msg["peaks"]],
            )
            count += 1
            pbar.update(1)
            if count % 2000 == 0:
                conn.commit()
        except Exception:
            continue

    conn.commit()
    with open(FAILED_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(failed_records, f, indent=4)

    pbar.close()
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_d ON hanawalt_peaks(d_spacing)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_cod_id ON hanawalt_peaks(cod_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_formula ON materials(formula)")
    cursor.execute("ANALYZE")
    conn.commit()
    conn.close()


if __name__ == "__main__":
    reindex_all = "--reindex" in sys.argv

    db = mysql.connector.connect(host="sql.crystallography.net", user="cod_reader", password="", database="cod")
    cursor = db.cursor()
    cursor.execute("SELECT file FROM data WHERE a IS NOT NULL AND a > 0")
    all_ids = [r[0] for r in cursor.fetchall()]
    db.close()

    conn = sqlite3.connect(DB_PATH)
    ensure_schema(conn)
    if reindex_all:
        already_indexed = set()
    else:
        already_indexed = {
            r[0]
            for r in conn.execute(
                "SELECT cod_id FROM hanawalt_peaks GROUP BY cod_id HAVING COUNT(*) >= ?",
                (MAX_PEAKS,),
            )
        }
    conn.close()

    already_failed = set()
    if not reindex_all and os.path.exists(FAILED_LOG_PATH):
        try:
            with open(FAILED_LOG_PATH, "r", encoding="utf-8") as f:
                already_failed = {item["id"] for item in json.load(f)}
        except Exception:
            pass

    pending_ids = [cid for cid in all_ids if cid not in already_indexed and cid not in already_failed]
    total = len(pending_ids)
    if total == 0:
        sys.exit(0)

    manager = mp.Manager()
    queue = manager.Queue(maxsize=10000)
    writer = mp.Process(target=writer_task, args=(queue, total))
    writer.start()

    with mp.Pool(processes=NUM_WORKERS) as pool:
        for result in pool.imap_unordered(process_single_cif, pending_ids, chunksize=20):
            if result is not None:
                queue.put(result)

    queue.put("DONE")
    writer.join()
