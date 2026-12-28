import io
import multiprocessing as mp
import os
from queue import Empty
import sqlite3
import sys
import time
import warnings

import mysql.connector
import numpy as np
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.io.cif import CifParser
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
import requests

warnings.filterwarnings("ignore")

DB_PATH = os.environ.get("HANAWALT_DB_PATH", os.path.join(os.path.dirname(__file__), "..", "..", "bd", "HanawaltIndex.db"))
COD_BASE_URL = "https://www.crystallography.net/cod/"
MAX_PEAKS = 15
COMMIT_INTERVAL = 5000
NUM_WORKERS = max(1, min(os.cpu_count() or 4, 8))


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS materials ("
        "cod_id INTEGER PRIMARY KEY, formula TEXT, name TEXT, space_group TEXT, "
        "a REAL, b REAL, c REAL, alpha REAL, beta REAL, gamma REAL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS hanawalt_peaks ("
        "cod_id INTEGER, d_spacing REAL, intensity REAL, rank INTEGER, "
        "FOREIGN KEY(cod_id) REFERENCES materials(cod_id))"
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
    ]:
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE materials ADD COLUMN {col_name} {col_type}")
    conn.commit()


def get_all_valid_cod_ids() -> list[int]:
    db = mysql.connector.connect(
        host="sql.crystallography.net",
        user="cod_reader",
        password="",
        database="cod",
        port=3306,
    )
    cursor = db.cursor()
    cursor.execute("SELECT file FROM data WHERE a IS NOT NULL AND a > 0 ORDER BY file ASC")
    ids = [row[0] for row in cursor.fetchall()]
    db.close()
    return ids


def sqlite_writer(queue: mp.Queue, total_expected: int) -> None:
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    ensure_schema(conn)
    cursor = conn.cursor()

    processed = 0
    start_time = time.time()

    while True:
        try:
            msg = queue.get(timeout=10)
            if msg == "DONE":
                break

            cod_id, formula, sg_symbol, cell, peaks = msg
            a, b, c, alpha, beta, gamma = cell

            cursor.execute(
                "INSERT OR REPLACE INTO materials "
                "(cod_id, formula, name, space_group, a, b, c, alpha, beta, gamma) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (cod_id, formula, "COD Auto", sg_symbol, a, b, c, alpha, beta, gamma),
            )
            cursor.execute("DELETE FROM hanawalt_peaks WHERE cod_id = ?", (cod_id,))
            cursor.executemany(
                "INSERT INTO hanawalt_peaks (cod_id, d_spacing, intensity, rank) VALUES (?, ?, ?, ?)",
                [(cod_id, p["d_spacing"], p["intensity"], p["rank"]) for p in peaks],
            )

            processed += 1
            if processed % 100 == 0:
                elapsed = max(time.time() - start_time, 1e-6)
                speed = processed / elapsed
                sys.stdout.write(f"\rGuardados: {processed}/{total_expected} | {speed:.1f} mats/seg")
                sys.stdout.flush()
            if processed % COMMIT_INTERVAL == 0:
                conn.commit()
        except Empty:
            continue
        except Exception as e:
            print(f"\nError en Writer SQLite: {e}")

    conn.commit()
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_d ON hanawalt_peaks(d_spacing)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_cod_id ON hanawalt_peaks(cod_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_formula ON materials(formula)")
    cursor.execute("ANALYZE")
    conn.commit()
    conn.close()


def cif_worker(worker_id: int, tasks_chunk: list[int], queue: mp.Queue) -> None:
    session = requests.Session()
    xrd_calc = XRDCalculator(wavelength="CuKa1")

    for cod_id in tasks_chunk:
        try:
            response = session.get(f"{COD_BASE_URL}{cod_id}.cif", timeout=6)
            if response.status_code != 200:
                continue

            parser = CifParser(io.StringIO(response.text))
            structure = parser.parse_structures(primitive=False)[0]
            pattern = xrd_calc.get_pattern(structure, two_theta_range=(0, 150))

            valid_indices = np.where(pattern.y > 1.0)[0]
            if len(valid_indices) == 0:
                continue

            sort_idx = np.argsort(pattern.y[valid_indices])[::-1]
            top_peaks = []
            for rank_i in range(min(MAX_PEAKS, len(sort_idx))):
                sel = valid_indices[sort_idx[rank_i]]
                top_peaks.append({
                    "d_spacing": round(float(pattern.d_hkls[sel]), 4),
                    "intensity": round(float(pattern.y[sel]), 1),
                    "rank": rank_i + 1,
                })

            try:
                sg_symbol = SpacegroupAnalyzer(structure, symprec=0.1).get_space_group_symbol()
            except Exception:
                sg_symbol = ""

            lat = structure.lattice
            cell = (
                round(float(lat.a), 5),
                round(float(lat.b), 5),
                round(float(lat.c), 5),
                round(float(lat.alpha), 3),
                round(float(lat.beta), 3),
                round(float(lat.gamma), 3),
            )
            queue.put((cod_id, structure.composition.reduced_formula, sg_symbol, cell, top_peaks))
        except Exception:
            continue


def start_engine() -> None:
    reindex_all = "--reindex" in sys.argv
    all_ids = get_all_valid_cod_ids()

    conn = sqlite3.connect(DB_PATH)
    ensure_schema(conn)
    if reindex_all:
        already_indexed = set()
    else:
        already_indexed = {
            row[0]
            for row in conn.execute(
                "SELECT cod_id FROM hanawalt_peaks GROUP BY cod_id HAVING COUNT(*) >= ?",
                (MAX_PEAKS,),
            )
        }
    conn.close()

    pending_ids = [cid for cid in all_ids if cid not in already_indexed]
    total_pending = len(pending_ids)
    if total_pending == 0:
        return

    chunk_size = (total_pending // NUM_WORKERS) + 1
    chunks = [pending_ids[i:i + chunk_size] for i in range(0, total_pending, chunk_size)]

    manager = mp.Manager()
    queue = manager.Queue()
    writer_process = mp.Process(target=sqlite_writer, args=(queue, total_pending))
    writer_process.start()

    workers = []
    for i, chunk in enumerate(chunks):
        p = mp.Process(target=cif_worker, args=(i, chunk, queue))
        p.start()
        workers.append(p)

    for p in workers:
        p.join()

    queue.put("DONE")
    writer_process.join()


if __name__ == "__main__":
    start_engine()
