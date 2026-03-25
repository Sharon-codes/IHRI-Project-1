# -*- coding: utf-8 -*-
"""
00_validate_data.py — OP Deep Structure: Phase 1 Data Validation
=================================================================
Scans the MIMIC-IV-Demo data directory recursively, validates required
files are present, prints column info/null counts/samples, and saves a
full validation report to output/reports/data_validation_report.txt.

Can be run standalone. Does NOT require any prior script to have run.
"""

import os
import sys
from pathlib import Path
from io import StringIO

import pandas as pd

# ─── Project-root-relative paths ────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "mimic-iv-demo"

# Actual data location — update this if the dataset moves
# The validator searches recursively, so subdirectories (hosp/, icu/) are handled automatically
ACTUAL_DATA_DIR = Path(r"C:\Users\Samsunh\Desktop\Amity University\IHRI\Project 1\mimic-iv-clinical-database-demo-2.2")
REPORTS_DIR = PROJECT_ROOT / "output" / "reports"

# Required files (base name only -- we search recursively)
# NOTE: This MIMIC-IV version uses 'caregiver.csv' (no 's')
REQUIRED_FILES = [
    "caregiver.csv",      # MIMIC-IV-Demo uses this name (no 's')
    "prescriptions.csv",
    "inputevents.csv",
    "icustays.csv",
    "patients.csv",
]


def find_csv_files(root: Path) -> dict[str, Path]:
    """Recursively find every CSV in root. Returns {filename: full_path}."""
    file_map: dict[str, Path] = {}
    # Also search the actual data location if the default data/mimic-iv-demo is empty
    search_roots = [root]
    actual = Path(r"C:\Users\Samsunh\Desktop\Amity University\IHRI\Project 1\mimic-iv-clinical-database-demo-2.2")
    if actual.exists() and actual != root:
        search_roots.append(actual)
    for search_root in search_roots:
        for p in search_root.rglob("*.csv"):
            file_map[p.name] = p
    return file_map


def validate_file(name: str, path: Path, buf: StringIO) -> None:
    """Print and capture detailed validation info for a single CSV."""
    _p = _b = lambda msg: (print(msg), buf.write(msg + "\n"))

    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as exc:
        msg = f"  [WARN] Could not parse {name}: {exc}"
        print(msg); buf.write(msg + "\n")
        return

    size_kb = path.stat().st_size / 1024
    sep = "-" * 60
    lines = [
        sep,
        f"FILE: {name}",
        f"  Full path   : {path}",
        f"  Size        : {size_kb:.1f} KB",
        f"  Rows        : {len(df):,}",
        f"  Columns ({len(df.columns)}): {list(df.columns)}",
    ]
    for ln in lines:
        print(ln); buf.write(ln + "\n")

    # Null counts
    null_counts = df.isnull().sum()
    null_line = f"  Null counts :\n{null_counts.to_string()}"
    print(null_line); buf.write(null_line + "\n")

    # Data types
    dtype_line = f"  Data types  :\n{df.dtypes.to_string()}"
    print(dtype_line); buf.write(dtype_line + "\n")

    # Sample rows
    sample = df.head(3).to_string()
    sample_line = f"  Sample (3 rows):\n{sample}"
    print(sample_line); buf.write(sample_line + "\n")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_buf = StringIO()

    header = (
        "=" * 70 + "\n"
        "OP Deep Structure -- Data Validation Report\n"
        f"Data directory : {DATA_DIR}\n"
        + "=" * 70
    )
    print(header); report_buf.write(header + "\n\n")

    if not DATA_DIR.exists():
        msg = (
            f"[ERR] DATA DIRECTORY NOT FOUND: {DATA_DIR}\n"
            "   Create it and place all MIMIC-IV-Demo CSV files inside."
        )
        print(msg); report_buf.write(msg + "\n")
        _save_report(report_buf)
        sys.exit(1)

    # ── Discover all CSVs ────────────────────────────────────────────────────
    file_map = find_csv_files(DATA_DIR)
    disc_hdr = f"\n[FILES] Discovered in {DATA_DIR} ({len(file_map)} CSVs total):\n"
    print(disc_hdr); report_buf.write(disc_hdr)
    for fname, fpath in sorted(file_map.items()):
        size_kb = fpath.stat().st_size / 1024
        line = f"  {fname:<40} {size_kb:>10.1f} KB   ->  {fpath}"
        print(line); report_buf.write(line + "\n")

    # ── Check required files ─────────────────────────────────────────────────
    missing_files: list[str] = []
    req_hdr = "\n\n[CHECK] Required File Check:\n"
    print(req_hdr); report_buf.write(req_hdr)

    for req in REQUIRED_FILES:
        if req in file_map:
            status = f"  [OK]  FOUND   : {req}  ->  {file_map[req]}"
        else:
            status = f"  [!!] MISSING : {req}"
            missing_files.append(req)
        print(status); report_buf.write(status + "\n")

    if missing_files:
        warn = (
            f"\n[WARN] {len(missing_files)} required file(s) missing.\n"
            "   Dependent pipeline steps will be skipped gracefully.\n"
            f"   Missing: {missing_files}"
        )
        print(warn); report_buf.write(warn + "\n")

    # ── Detailed validation for each required file that exists ───────────────
    detail_hdr = "\n\n[DETAIL] Validation of Present Required Files:\n"
    print(detail_hdr); report_buf.write(detail_hdr)

    present = [r for r in REQUIRED_FILES if r in file_map]
    for req in present:
        validate_file(req, file_map[req], report_buf)

    # ── All other CSVs — quick summary ───────────────────────────────────────
    other_hdr = "\n\n[SUMMARY] All Other CSVs Found:\n"
    print(other_hdr); report_buf.write(other_hdr)
    for fname in sorted(file_map):
        if fname not in REQUIRED_FILES:
            try:
                df = pd.read_csv(file_map[fname], nrows=0)
                line = f"  {fname:<40}  columns={list(df.columns)}"
            except Exception as exc:
                line = f"  {fname:<40}  [ERR] parse error: {exc}"
            print(line); report_buf.write(line + "\n")

    _save_report(report_buf)

    final = (
        "\n[DONE] Validation complete.\n"
        f"   Report saved to: {REPORTS_DIR / 'data_validation_report.txt'}"
    )
    print(final)


def _save_report(buf: StringIO) -> None:
    report_path = REPORTS_DIR / "data_validation_report.txt"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(buf.getvalue())


if __name__ == "__main__":
    main()
