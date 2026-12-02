"""Exécute les 6 notebooks dans l'ordre (vérification de bout en bout).

Usage ::

    AIS_FORCE_FALLBACK=1 python scripts/run_notebooks.py     # hors ligne, échantillon
    python scripts/run_notebooks.py                          # sources réelles / BigQuery

Les notebooks exécutés (avec leurs sorties) remplacent ceux de ``notebooks/``.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["00_setup_connectivite", "01a_extraction_batch", "01b_extraction_speed",
         "02_traitement_bigquery", "03_visualisation", "04_machine_learning"]


def main() -> int:
    start = sys.argv[1] if len(sys.argv) > 1 else ORDER[0]   # reprise : run_notebooks.py 03_visualisation
    for name in ORDER[ORDER.index(start):]:
        path = ROOT / "notebooks" / f"{name}.ipynb"
        nb = nbformat.read(path, as_version=4)
        t0 = time.perf_counter()
        NotebookClient(nb, timeout=3600, kernel_name="python3",
                       resources={"metadata": {"path": str(path.parent)}}).execute()
        nbformat.write(nb, path)
        print(f"OK  {name}  ({time.perf_counter() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
