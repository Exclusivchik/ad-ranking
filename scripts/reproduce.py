"""Reproduce the ranking notebooks and save executed copies under .runs/."""

import argparse
import gzip
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
RUNS = ROOT / ".runs"
MAIN = (
    "00_eda", "01_baselines", "02_tabular_models", "03_catboost_ranker",
    "04_xgboost_ranker", "05_ranker_blend", "06_text_ranker",
)
FOLLOW_UP = (
    "08_test_patterns", "09_idf_ranker", "11_ranker_ensemble", "12_structure_ensemble",
)
TRACKS = {
    "main": (*MAIN, *FOLLOW_UP),
    "all": (*MAIN, "07_weighted_actions", *FOLLOW_UP),
    "ensemble": ("11_ranker_ensemble",),
    "structure": ("12_structure_ensemble",),
}


def prepare_data(directory):
    for split in ("train", "test"):
        destination = directory / f"{split}.csv"
        if destination.is_file():
            continue
        archive = destination.with_suffix(".csv.gz")
        if not archive.is_file():
            raise FileNotFoundError(f"Place {archive} or {destination} in the data directory.")
        print(f"Extracting {archive.name}", flush=True)
        with TemporaryDirectory(dir=directory) as directory_name:
            temporary = Path(directory_name) / destination.name
            with gzip.open(archive, "rb") as source, temporary.open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            temporary.replace(destination)


def run_notebook(name):
    path = NOTEBOOKS / f"{name}.ipynb"
    notebook = nbformat.read(path, as_version=4)
    # Use the ipykernel installed alongside the interpreter running this script.
    manager = KernelManager(
        kernel_name="python3",
        kernel_spec_manager=KernelSpecManager(kernel_dirs=[]),
    )
    env = {**os.environ, "IPYTHONDIR": str(RUNS / ".ipython")}
    print(f"Running {path.name}", flush=True)
    total = sum(cell.cell_type == "code" for cell in notebook.cells)

    completed = 0

    def report_progress(cell, cell_index, execute_reply):
        nonlocal completed
        completed += 1
        print(f"  Code cell {completed}/{total}", flush=True)

    client = NotebookClient(notebook, km=manager, timeout=1800, on_cell_executed=report_progress)
    client.execute(cwd=str(NOTEBOOKS), env=env, cleanup_kc=True)
    destination = RUNS / path.name
    nbformat.write(notebook, destination)
    print(f"  Saved {destination.relative_to(ROOT)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=("best", *TRACKS), default="best")
    parser.add_argument("--prepare-only", action="store_true", help="Extract the input CSVs and exit.")
    args = parser.parse_args()

    try:
        prepare_data(ROOT / "data" / "raw")
    except (OSError, EOFError) as error:
        parser.exit(1, f"{error}\n")
    if args.prepare_only:
        return

    if args.track == "best":
        subprocess.run([sys.executable, "-m", "scripts.final_ranker"], cwd=ROOT, check=True)
        return

    RUNS.mkdir(exist_ok=True)
    for name in TRACKS[args.track]:
        run_notebook(name)


if __name__ == "__main__":
    main()
