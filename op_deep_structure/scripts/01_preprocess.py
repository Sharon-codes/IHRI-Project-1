"""
01_preprocess.py — OP Deep Structure: Phase 2 Data Preprocessing
=================================================================
Transforms raw MIMIC-IV-Demo relational CSVs into graph-ready node and
edge CSV files ready for NetworkX validation and Neo4j import.

Independently runnable from project root. Reads from ./data/mimic-iv-demo/
and writes to ./output/nodes/ and ./output/edges/.

Key design decisions:
- All datetime columns: parsed with errors='coerce', tz stripped to naive
- All joins: row counts printed before and after
- COLUMN_MAP: edit this dict if your MIMIC version uses different column names
- Chunked reading placeholders marked for full-dataset upgrade
"""

import sys
import logging
from pathlib import Path
from uuid import uuid4

import pandas as pd
import numpy as np

# ─── Configure logging ────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─── Project paths ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Toggle data source in run_all.py; individual scripts read from env/config
# Default: demo dataset
USE_FULL_DATASET = False

# ── ACTUAL DATA PATH (update if dataset moves) ──────────────────────────────
# The Kaggle dataset is at this location; scripts search it recursively.
ACTUAL_DATA_DIR = Path(
    r"C:\Users\Samsunh\Desktop\Amity University\IHRI\Project 1"
    r"\mimic-iv-clinical-database-demo-2.2"
)

DATA_DIR = (
    PROJECT_ROOT / "data" / "mimic-iv-full"
    if USE_FULL_DATASET
    else ACTUAL_DATA_DIR   # Use the real location directly
)
NODES_DIR = PROJECT_ROOT / "output" / "nodes"
EDGES_DIR = PROJECT_ROOT / "output" / "edges"

# ─── COLUMN_MAP — edit here if your MIMIC dataset uses different column names ─
# Format: { "expected_name": "actual_name_in_your_csv" }
# Leave value == key if the column name is standard.
# This is calibrated to MIMIC-IV Clinical Database Demo v2.2 (Kaggle)
COLUMN_MAP: dict[str, str] = {
    # caregiver.csv (icu/) — NOTE: no 'label' column in demo; role will be set to 'Caregiver'
    "caregiver_id": "caregiver_id",
    "label": "label",          # May not exist in demo; handled gracefully below
    # prescriptions.csv (hosp/) — uses starttime
    "drug": "drug",
    "starttime": "starttime",
    "subject_id": "subject_id",
    "hadm_id": "hadm_id",
    # inputevents.csv (icu/) — uses stay_id not icustay_id
    "itemid": "itemid",
    "amount": "amount",
    # icustays.csv (icu/) — uses stay_id
    "icustay_id": "stay_id",   # MIMIC-IV uses stay_id; will be renamed to icustay_id
    "intime": "intime",
    "outtime": "outtime",
    "los": "los",
    # patients.csv
    "gender": "gender",
    "anchor_age": "anchor_age",
}


# ─── Helpers ─────────────────────────────────────────────────────────────────

def find_file(name: str) -> Path | None:
    """Recursively find a CSV file by name under DATA_DIR."""
    for p in DATA_DIR.rglob("*.csv"):
        if p.name == name:
            return p
    # Also try singular/plural variants common in MIMIC-IV
    alt = {"caregivers.csv": "caregiver.csv", "caregiver.csv": "caregivers.csv"}
    if name in alt:
        for p in DATA_DIR.rglob("*.csv"):
            if p.name == alt[name]:
                return p
    return None


def load_csv(name: str, required: bool = True) -> pd.DataFrame | None:
    """Load a CSV by filename, searching recursively inside DATA_DIR."""
    # Try exact name, then singular/plural variant
    path = find_file(name)
    if path is None:
        msg = f"File not found: {name} (searched under {DATA_DIR})"
        if required:
            log.error(msg)
            raise FileNotFoundError(msg)
        log.warning(msg + " -- skipping.")
        return None
    log.info(f"Loading {name} from {path}")
    df = pd.read_csv(path, low_memory=False)
    log.info(f"  -> {len(df):,} rows, {len(df.columns)} columns")
    return df


def remap(df: pd.DataFrame, *cols: str) -> pd.DataFrame:
    """Rename columns using COLUMN_MAP if an actual name differs."""
    rename_dict = {COLUMN_MAP[c]: c for c in cols if c in COLUMN_MAP and COLUMN_MAP[c] != c}
    return df.rename(columns=rename_dict)


def parse_dt(df: pd.DataFrame, *cols: str) -> pd.DataFrame:
    """Parse datetime columns; strip timezone to keep all comparisons naive."""
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
            if hasattr(df[col].dt, "tz") and df[col].dt.tz is not None:
                df[col] = df[col].dt.tz_localize(None)
    return df


def drop_null_dt(df: pd.DataFrame, col: str) -> pd.DataFrame:
    before = len(df)
    df = df.dropna(subset=[col])
    dropped = before - len(df)
    if dropped:
        log.info(f"  Dropped {dropped:,} rows where {col} is NaT")
    return df


def check_join(before: int, after: int, description: str) -> None:
    log.info(f"  Join: {description}")
    log.info(f"    Before merge: {before:,}  →  After merge: {after:,}")
    if after == 0:
        raise ValueError(
            f"JOIN FAILED (0 rows after merge): {description}\n"
            "  Check that subject_id exists in both tables and column names match.\n"
            "  Adjust COLUMN_MAP at the top of 01_preprocess.py if needed."
        )


def gen_ids(n: int, prefix: str) -> list[str]:
    return [f"{prefix}_{uuid4().hex[:8]}" for _ in range(n)]


# ─── Node generators ──────────────────────────────────────────────────────────

def build_actors(df_cg: pd.DataFrame) -> pd.DataFrame:
    log.info("Building Actor nodes ...")
    df = remap(df_cg, "caregiver_id", "label")
    # The MIMIC-IV demo 'caregiver.csv' has only caregiver_id with no role label.
    # We add a default role so the node schema is consistent.
    if "caregiver_id" in df.columns:
        df = df[["caregiver_id"]].drop_duplicates()
    if "label" not in df.columns:
        df["label"] = "Caregiver"    # default role for unlabelled caregivers
    df = df.rename(columns={"caregiver_id": "actor_id", "label": "role"})
    df["node_type"] = "Actor"
    out = NODES_DIR / "nodes_actors.csv"
    df.to_csv(out, index=False)
    log.info(f"  [OK] Actors: {len(df):,} rows -> {out}")
    return df


def build_intents(df_rx: pd.DataFrame) -> pd.DataFrame:
    log.info("Building Intent nodes from prescriptions …")
    df = remap(df_rx, "drug", "starttime", "subject_id", "hadm_id")
    df = parse_dt(df, "starttime")

    # Rename to canonical fields
    df = df.rename(columns={
        "drug": "protocol_name",
        "starttime": "order_time",
        "subject_id": "patient_context",
    })

    df = drop_null_dt(df, "order_time")
    df.insert(0, "intent_id", gen_ids(len(df), "INTENT"))
    keep = ["intent_id", "protocol_name", "order_time", "patient_context"]
    if "hadm_id" in df.columns:
        keep.append("hadm_id")
    df = df[[c for c in keep if c in df.columns]]
    df["node_type"] = "Intent"

    out = NODES_DIR / "nodes_intents.csv"
    df.to_csv(out, index=False)
    log.info(f"  ✅ Intents: {len(df):,} rows → {out}")
    return df


def build_actions(df_ie: pd.DataFrame) -> pd.DataFrame:
    log.info("Building Action nodes from inputevents …")
    df = remap(df_ie, "itemid", "starttime", "amount", "caregiver_id",
               "subject_id", "hadm_id")
    df = parse_dt(df, "starttime")
    df = df.rename(columns={"starttime": "execution_time",
                             "subject_id": "patient_context"})

    before = len(df)
    df = df.dropna(subset=["execution_time", "caregiver_id"])
    log.info(f"  Dropped {before - len(df):,} rows with null execution_time or caregiver_id")

    df.insert(0, "action_id", gen_ids(len(df), "ACTION"))
    keep = ["action_id", "itemid", "execution_time", "amount",
            "caregiver_id", "patient_context"]
    if "hadm_id" in df.columns:
        keep.append("hadm_id")
    df = df[[c for c in keep if c in df.columns]]
    df["node_type"] = "Action"

    out = NODES_DIR / "nodes_actions.csv"
    df.to_csv(out, index=False)
    log.info(f"  ✅ Actions: {len(df):,} rows → {out}")
    return df


def build_patient_contexts(df_icu: pd.DataFrame) -> pd.DataFrame:
    log.info("Building PatientContext nodes from icustays …")
    df = remap(df_icu, "icustay_id", "subject_id", "hadm_id",
               "intime", "outtime", "los")
    df = parse_dt(df, "intime", "outtime")
    df = df.rename(columns={"subject_id": "patient_context"})

    # MIMIC-IV uses stay_id; handle both names
    for cand in ["stay_id", "icustay_id"]:
        if cand in df.columns:
            df = df.rename(columns={cand: "icustay_id"})
            break

    keep = ["patient_context", "hadm_id", "icustay_id", "intime", "outtime", "los"]
    df = df[[c for c in keep if c in df.columns]]
    df = df.drop_duplicates(subset=["icustay_id"]) if "icustay_id" in df.columns else df
    df["node_type"] = "PatientContext"

    out = NODES_DIR / "nodes_patient_contexts.csv"
    df.to_csv(out, index=False)
    log.info(f"  ✅ PatientContexts: {len(df):,} rows → {out}")
    return df


# ─── Edge generators ─────────────────────────────────────────────────────────

def build_edge_executed(df_act: pd.DataFrame) -> pd.DataFrame:
    log.info("Building EXECUTED edges (Actor → Action) …")
    df = df_act[["caregiver_id", "action_id"]].dropna()
    df = df.rename(columns={"caregiver_id": "source_actor_id",
                             "action_id": "target_action_id"})
    df["edge_type"] = "EXECUTED"

    out = EDGES_DIR / "edges_executed.csv"
    df.to_csv(out, index=False)
    log.info(f"  ✅ EXECUTED edges: {len(df):,} rows → {out}")
    return df


def build_edge_responds_to(df_act: pd.DataFrame,
                            df_int: pd.DataFrame) -> pd.DataFrame:
    log.info("Building RESPONDS_TO edges (Action → Intent) …")

    # Ensure datetimes are parsed (they might be strings if re-loaded)
    df_act = parse_dt(df_act.copy(), "execution_time")
    df_int = parse_dt(df_int.copy(), "order_time")

    before_act = len(df_act)
    before_int = len(df_int)

    merged = pd.merge(
        df_act[["action_id", "patient_context", "execution_time"]],
        df_int[["intent_id", "patient_context", "order_time"]],
        on="patient_context",
        how="inner",
    )
    check_join(before_act, len(merged), "actions ⟷ intents on patient_context")

    # Filter: action AFTER order, within 24 h
    merged = merged[merged["execution_time"] >= merged["order_time"]]
    merged = merged[
        merged["execution_time"] <= merged["order_time"] + pd.Timedelta(hours=24)
    ]
    log.info(f"  After temporal filter (0–24h window): {len(merged):,} rows")

    if len(merged) == 0:
        log.warning(
            "RESPONDS_TO: 0 rows after temporal filter. "
            "Check that timestamps in prescriptions and inputevents overlap."
        )

    merged["delay_minutes"] = (
        (merged["execution_time"] - merged["order_time"])
        .dt.total_seconds() / 60.0
    )

    # Validation
    if len(merged) > 0:
        stats = merged["delay_minutes"].describe(
            percentiles=[0.5, 0.9]
        )
        log.info(
            f"  delay_minutes stats → min={stats['min']:.1f}  "
            f"mean={stats['mean']:.1f}  median={stats['50%']:.1f}  "
            f"max={stats['max']:.1f}"
        )
        if stats["mean"] <= 0:
            log.warning(
                "⚠️  Mean delay is 0 or negative — possible timestamp issue. "
                "Verify that order times and execution times are in the same "
                "timezone / epoch."
            )

    merged = merged.rename(columns={
        "action_id": "source_action_id",
        "intent_id": "target_intent_id",
    })

    df_out = merged[["source_action_id", "target_intent_id", "delay_minutes"]]
    df_out = df_out.copy()
    df_out["edge_type"] = "RESPONDS_TO"

    out = EDGES_DIR / "edges_responds_to.csv"
    df_out.to_csv(out, index=False)
    log.info(f"  ✅ RESPONDS_TO edges: {len(df_out):,} rows → {out}")
    return df_out


def build_edge_hands_off_to(df_act: pd.DataFrame) -> pd.DataFrame:
    log.info("Building HANDS_OFF_TO edges (handoff detection) …")
    df_act = parse_dt(df_act.copy(), "execution_time")

    df = (
        df_act[["action_id", "caregiver_id", "patient_context", "execution_time"]]
        .dropna(subset=["caregiver_id", "execution_time"])
        .sort_values(["patient_context", "execution_time"])
        .copy()
    )

    df["next_caregiver"] = df.groupby("patient_context")["caregiver_id"].shift(-1)
    df["next_time"] = df.groupby("patient_context")["execution_time"].shift(-1)

    handoffs = df[
        (df["caregiver_id"] != df["next_caregiver"]) & df["next_caregiver"].notna()
    ].copy()

    handoffs = handoffs.rename(columns={
        "caregiver_id": "source_actor_id",
        "next_caregiver": "target_actor_id",
        "next_time": "handoff_time",
    })

    handoffs = handoffs.drop_duplicates(
        subset=["source_actor_id", "target_actor_id", "patient_context"]
    )

    df_out = handoffs[
        ["source_actor_id", "target_actor_id", "handoff_time", "patient_context"]
    ].copy()
    df_out["edge_type"] = "HANDS_OFF_TO"

    out = EDGES_DIR / "edges_hands_off_to.csv"
    df_out.to_csv(out, index=False)
    log.info(f"  ✅ HANDS_OFF_TO edges: {len(df_out):,} rows → {out}")
    return df_out


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    NODES_DIR.mkdir(parents=True, exist_ok=True)
    EDGES_DIR.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("OP Deep Structure -- Phase 2: Data Preprocessing")
    log.info(f"Data directory : {DATA_DIR}")
    log.info("=" * 60)

    # ── Load raw tables ──────────────────────────────────────────────────────
    # Try both 'caregiver.csv' (MIMIC-IV v2.2) and 'caregivers.csv' (older versions)
    df_cg = load_csv("caregiver.csv", required=False)
    if df_cg is None:
        df_cg = load_csv("caregivers.csv", required=True)
    df_rx  = load_csv("prescriptions.csv", required=True)
    df_ie  = load_csv("inputevents.csv",   required=True)
    df_icu = load_csv("icustays.csv",      required=False)
    df_pat = load_csv("patients.csv",      required=False)

    # ── Build nodes ──────────────────────────────────────────────────────────
    df_actors  = build_actors(df_cg)
    df_intents = build_intents(df_rx)
    df_actions = build_actions(df_ie)
    df_pctx    = build_patient_contexts(df_icu) if df_icu is not None else pd.DataFrame()

    # ── Build edges ──────────────────────────────────────────────────────────
    df_exec     = build_edge_executed(df_actions)
    df_resp     = build_edge_responds_to(df_actions, df_intents)
    df_handoff  = build_edge_hands_off_to(df_actions)

    # ── Summary ──────────────────────────────────────────────────────────────
    avg_delay = df_resp["delay_minutes"].mean() if len(df_resp) > 0 else float("nan")

    print("\n" + "=" * 60)
    print("NODE SUMMARY:")
    print(f"  Actors:           {len(df_actors):>6,} rows")
    print(f"  Intents:          {len(df_intents):>6,} rows")
    print(f"  Actions:          {len(df_actions):>6,} rows")
    print(f"  Patient Contexts: {len(df_pctx):>6,} rows")
    print("\nEDGE SUMMARY:")
    print(f"  EXECUTED:         {len(df_exec):>6,} rows")
    print(f"  RESPONDS_TO:      {len(df_resp):>6,} rows  (avg delay: {avg_delay:.1f} mins)")
    print(f"  HANDS_OFF_TO:     {len(df_handoff):>6,} rows")
    print("=" * 60)
    print("✅ Preprocessing complete. All CSVs saved.\n")


if __name__ == "__main__":
    main()
