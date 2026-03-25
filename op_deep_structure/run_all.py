"""
run_all.py — OP Deep Structure: Master Pipeline Runner
=======================================================
Runs all eight pipeline scripts in sequence. Each phase is executed in
an isolated subprocess so failures do not crash the full pipeline.

Usage:
    python run_all.py

Toggle between demo and full MIMIC-IV dataset with USE_FULL_DATASET below.
"""

import subprocess
import sys
import time
from pathlib import Path

# ─── Pipeline configuration ──────────────────────────────────────────────────
# Set to True when the full MIMIC-IV dataset is available
USE_FULL_DATASET = False
DATA_DIR = Path("./data/mimic-iv-full/") if USE_FULL_DATASET else Path("./data/mimic-iv-demo/")

PROJECT_ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR  = PROJECT_ROOT / "scripts"

# Inject DATA_DIR into child process environment so scripts can read it
import os
os.environ["OP_DATA_DIR"] = str(DATA_DIR.resolve())

# ─── Phase definitions ────────────────────────────────────────────────────────
PHASES = [
    {
        "id":     "0",
        "label":  "Phase 0: Environment validated",
        "script": SCRIPTS_DIR / "00_validate_data.py",
        "neo4j":  False,
        "extract_info": None,
    },
    {
        "id":     "1",
        "label":  "Phase 1: Data validated",
        "script": SCRIPTS_DIR / "00_validate_data.py",  # validate is Phase 1
        "neo4j":  False,
        "extract_info": None,
    },
    {
        "id":     "2",
        "label":  "Phase 2: Preprocessing complete",
        "script": SCRIPTS_DIR / "01_preprocess.py",
        "neo4j":  False,
        "extract_info": "nodes/edges",
    },
    {
        "id":     "3",
        "label":  "Phase 3: Graph validated via NetworkX",
        "script": SCRIPTS_DIR / "02_validate_graph.py",
        "neo4j":  False,
        "extract_info": None,
    },
    {
        "id":     "4",
        "label":  "Phase 4: Statistical analysis complete — report saved",
        "script": SCRIPTS_DIR / "03_analysis_pandas.py",
        "neo4j":  False,
        "extract_info": None,
    },
    {
        "id":     "5",
        "label":  "Phase 5: Neo4j import complete",
        "script": SCRIPTS_DIR / "04_neo4j_import.py",
        "neo4j":  True,   # Will be skipped gracefully if Neo4j is down
        "extract_info": None,
    },
    {
        "id":     "6",
        "label":  "Phase 6: Cypher queries complete — 3 CSV reports saved",
        "script": SCRIPTS_DIR / "05_cypher_queries.py",
        "neo4j":  True,
        "extract_info": None,
    },
    {
        "id":     "7",
        "label":  "Phase 7: Predictive model trained",
        "script": SCRIPTS_DIR / "06_predictive_model.py",
        "neo4j":  False,
        "extract_info": None,
    },
    {
        "id":     "8",
        "label":  "Phase 8: R₀ propagation complete",
        "script": SCRIPTS_DIR / "07_network_propagation.py",
        "neo4j":  False,
        "extract_info": None,
    },
]

# Remove duplicated Phase 0/1 (00_validate_data runs once)
# Keep only unique scripts in order
seen: set = set()
UNIQUE_PHASES = []
for p in PHASES:
    key = str(p["script"])
    if key not in seen:
        seen.add(key)
        UNIQUE_PHASES.append(p)


def run_script(script_path: Path) -> tuple[bool, str]:
    """Run a Python script as a subprocess. Returns (success, output)."""
    result = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
    )
    combined = result.stdout + result.stderr
    return result.returncode == 0, combined


def check_neo4j_available() -> bool:
    """Quick check if Neo4j is reachable."""
    try:
        from dotenv import load_dotenv
        load_dotenv(PROJECT_ROOT / ".env")
        uri  = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
        user = os.getenv("NEO4J_USER",     "neo4j")
        pwd  = os.getenv("NEO4J_PASSWORD", "")
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(uri, auth=(user, pwd))
        with driver.session() as s:
            s.run("RETURN 1")
        driver.close()
        return True
    except Exception:
        return False


def main() -> None:
    print("\n" + "=" * 50)
    print("  OP DEEP STRUCTURE -- FULL PIPELINE RUN")
    print(f"  Dataset: {'FULL MIMIC-IV' if USE_FULL_DATASET else 'MIMIC-IV Demo'}")
    print(f"  Data dir: {DATA_DIR.resolve()}")
    print("=" * 50 + "\n")

    # Check Neo4j availability once upfront
    print("[NEO4J] Checking Neo4j availability ...", end=" ", flush=True)
    neo4j_ok = check_neo4j_available()
    print("[OK] Connected" if neo4j_ok else "[SKIP] Not available (Neo4j phases will be skipped)")
    print()

    results: dict[str, tuple[bool, str]] = {}
    total_start = time.time()

    for phase in UNIQUE_PHASES:
        script = Path(phase["script"])
        is_neo4j = phase.get("neo4j", False)
        phase_id = phase["id"]

        if is_neo4j and not neo4j_ok:
            print(f"[SKIP] Skipping (Neo4j unavailable): {phase['label']}")
            results[phase_id] = ("skipped", "Neo4j not available")
            continue

        print(f"[RUN]  Running: {script.name} ...")
        t0 = time.time()
        success, output = run_script(script)
        elapsed = time.time() - t0

        if success:
            print(f"   [OK]  Done ({elapsed:.1f}s)")
        else:
            print(f"   [FAIL] FAILED ({elapsed:.1f}s)")
            # Print last 20 lines of output on failure
            last_lines = output.strip().splitlines()[-20:]
            print("   Last output lines:")
            for ln in last_lines:
                print(f"     {ln}")

        results[phase_id] = (success, output)
        print()

    # ─── Final summary ────────────────────────────────────────────────────────
    total_elapsed = time.time() - total_start

    print("\n" + "=" * 50)
    print("  OP DEEP STRUCTURE — PoC RUN COMPLETE")
    print(f"  Total time: {total_elapsed:.1f}s")
    print("=" * 50)

    for phase in UNIQUE_PHASES:
        pid = phase["id"]
        label = phase["label"]
        status, _ = results.get(pid, (False, ""))
        if status == "skipped":
            icon = "[SKIP]"
        elif status:
            icon = "[OK] "
        else:
            icon = "[ERR]"
        print(f"  {icon} {label}")

    if not neo4j_ok:
        print("\n  [WARN] Neo4j phases 5 & 6 were skipped (Neo4j not running).")
        print("     The statistical proof in Phase 4 is complete independently.")

    print(f"\n  [OUT] All outputs saved to: {PROJECT_ROOT / 'output'}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
