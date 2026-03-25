"""
06_predictive_model.py — OP Deep Structure: Phase 7 Predictive Modelling
=========================================================================
Trains a Random Forest classifier to predict SOP failure probability
as a function of system load, time features, handoff status, and
caregiver role. Produces a probability curve chart.

Independently runnable. Requires Phase 2 and Phase 4 outputs.
"""

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EDGES_DIR    = PROJECT_ROOT / "output" / "edges"
NODES_DIR    = PROJECT_ROOT / "output" / "nodes"
CHARTS_DIR   = PROJECT_ROOT / "output" / "charts"
DATA_DIR     = Path(
    r"C:\Users\Samsunh\Desktop\Amity University\IHRI\Project 1"
    r"\mimic-iv-clinical-database-demo-2.2"
)

ICU_CAPACITY: int = 10
SOP_THRESHOLD_MIN: float = 60.0


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing: {path}. Run 01_preprocess.py first.")
    df = pd.read_csv(path, low_memory=False)
    log.info(f"Loaded {path.name}: {len(df):,} rows")
    return df


def parse_dt(df: pd.DataFrame, *cols: str) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
            try:
                if df[col].dt.tz is not None:
                    df[col] = df[col].dt.tz_localize(None)
            except Exception:
                pass
    return df


def find_icu_file() -> Path | None:
    for p in DATA_DIR.rglob("icustays.csv"):
        return p
    return None


def compute_system_load(df_resp: pd.DataFrame) -> pd.DataFrame:
    """Vectorised: join each order_time against ICU stay windows."""
    icu_path = find_icu_file()
    if icu_path is None:
        log.warning("icustays.csv not found -- system_load_pct defaulting to 0.")
        df_resp["system_load_pct"] = 0.0
        return df_resp

    df_icu = pd.read_csv(icu_path, low_memory=False)
    df_icu = parse_dt(df_icu, "intime", "outtime")

    # Resolve time column
    if "order_time" in df_resp.columns:
        time_col = "order_time"
    elif "execution_time" in df_resp.columns:
        time_col = "execution_time"
    else:
        df_resp["system_load_pct"] = 0.0
        return df_resp

    t_series = pd.to_datetime(df_resp[time_col], errors="coerce")

    # Build unique timestamps to avoid redundant work
    unique_times = t_series.dropna().unique()
    load_map: dict = {}
    for t in unique_times:
        active = ((df_icu["intime"] <= t) & (df_icu["outtime"] >= t)).sum()
        load_map[t] = active / ICU_CAPACITY

    df_resp["system_load_pct"] = t_series.map(load_map).fillna(0.0)
    log.info(
        f"  system_load_pct -- mean={df_resp['system_load_pct'].mean():.2f}  "
        f"max={df_resp['system_load_pct'].max():.2f}"
    )
    return df_resp


def build_feature_matrix(
    df_resp:    pd.DataFrame,
    df_handoff: pd.DataFrame,
    df_actions: pd.DataFrame,
    df_actors:  pd.DataFrame,
) -> pd.DataFrame:
    log.info("Building feature matrix …")

    df_resp    = parse_dt(df_resp,    "order_time", "execution_time")
    df_handoff = parse_dt(df_handoff, "handoff_time")
    df_actions = parse_dt(df_actions, "execution_time")

    # Merge patient_context + execution_time into responses
    act_cols = ["action_id", "patient_context", "execution_time", "caregiver_id"]
    act_lookup = df_actions[[c for c in act_cols if c in df_actions.columns]]
    df = pd.merge(
        df_resp,
        act_lookup,
        left_on="source_action_id", right_on="action_id",
        how="left",
    )
    log.info(f"  After action merge: {len(df):,} rows")

    # Merge actor role
    if "actor_id" in df_actors.columns:
        role_lookup = df_actors[["actor_id", "role"]].copy()
        role_lookup["actor_id"] = role_lookup["actor_id"].astype(str)
        df["caregiver_id"] = df["caregiver_id"].astype(str)
        df = pd.merge(df, role_lookup,
                      left_on="caregiver_id", right_on="actor_id",
                      how="left")

    # System load
    # Use order_time if exists, else execution_time
    if "order_time" not in df.columns and "execution_time_x" in df.columns:
        df["order_time"] = df["execution_time_x"]
    df = compute_system_load(df)

    # Time features — resolve correct column name after merge suffixes
    # After merging responses (which have order_time) with actions (execution_time),
    # pandas may rename to execution_time_x or execution_time_y
    for cand in ["order_time", "execution_time", "execution_time_x", "execution_time_y"]:
        if cand in df.columns:
            time_col = cand
            break
    else:
        time_col = None

    if time_col:
        df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
        df["hour_of_day"] = df[time_col].dt.hour.fillna(0).astype(int)
        df["day_of_week"] = df[time_col].dt.dayofweek.fillna(0).astype(int)
    else:
        df["hour_of_day"] = 0
        df["day_of_week"] = 0


    # Handoff flag -- vectorised via sort + merge_asof
    # For each action's execution_time, check if a handoff occurred within 1h before
    df["_exec_t"] = pd.to_datetime(
        df.get("execution_time_y", df.get("execution_time")), errors="coerce"
    )
    handoff_set = df_handoff[["patient_context", "handoff_time"]].dropna().copy()
    handoff_set = handoff_set.sort_values("handoff_time")
    df_sorted   = df[["patient_context", "_exec_t"]].copy().sort_values("_exec_t")

    # merge_asof: for each action time, find the most recent handoff before it
    merged_hf = pd.merge_asof(
        df_sorted.reset_index(),
        handoff_set.rename(columns={"handoff_time": "_hf_time"}),
        left_on="_exec_t",
        right_on="_hf_time",
        by="patient_context",
        direction="backward",
        tolerance=pd.Timedelta(hours=1),
    )
    # If _hf_time is not NaT, a handoff occurred within the window
    crossed_vec = merged_hf.set_index("index")["_hf_time"].notna().astype(int)
    df["crossed_handoff"] = crossed_vec.reindex(df.index).fillna(0).astype(int)
    df = df.drop(columns=["_exec_t"])

    # Encode role
    le = LabelEncoder()
    df["role_filled"] = df.get("role", pd.Series(["unknown"] * len(df))).fillna("unknown")
    df["caregiver_role_encoded"] = le.fit_transform(df["role_filled"])

    # Target
    df["sop_failure"] = (df["delay_minutes"] > SOP_THRESHOLD_MIN).astype(int)

    feature_cols = [
        "system_load_pct", "hour_of_day", "day_of_week",
        "crossed_handoff", "caregiver_role_encoded",
    ]
    df_feat = df[feature_cols + ["sop_failure", "delay_minutes"]].dropna()
    log.info(f"  Feature matrix: {len(df_feat):,} rows, {len(feature_cols)} features")
    log.info(f"  SOP failure rate: {df_feat['sop_failure'].mean():.2%}")
    return df_feat


def train_model(df_feat: pd.DataFrame) -> tuple:
    log.info("Training Random Forest classifier …")
    feature_cols = [
        "system_load_pct", "hour_of_day", "day_of_week",
        "crossed_handoff", "caregiver_role_encoded",
    ]
    X = df_feat[feature_cols]
    y = df_feat["sop_failure"]

    if len(df_feat) < 10:
        log.warning("Very small dataset — model results should be treated as illustrative only.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if y.nunique() > 1 else None
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("\n📊 Feature Importances (ranked):")
    importances = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    for feat, imp in importances.items():
        print(f"  {feat:<30}: {imp:.4f}")

    return clf, feature_cols, df_feat[feature_cols].median()


def probability_curve(clf, feature_cols: list, medians: pd.Series) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    log.info("Generating probability curve …")

    load_range = np.arange(0.0, 1.01, 0.05)
    probs_no_handoff  = []
    probs_with_handoff = []

    for load in load_range:
        row_base   = medians.copy()
        row_base["system_load_pct"] = load
        row_base["crossed_handoff"] = 0
        row_hndoff = row_base.copy()
        row_hndoff["crossed_handoff"] = 1

        X_base   = pd.DataFrame([row_base],   columns=feature_cols)
        X_hndoff = pd.DataFrame([row_hndoff], columns=feature_cols)

        p_base   = clf.predict_proba(X_base)[0][1]
        p_hndoff = clf.predict_proba(X_hndoff)[0][1]
        probs_no_handoff.append(p_base)
        probs_with_handoff.append(p_hndoff)

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(load_range * 100, probs_no_handoff,
            label="No Handoff", color="#43a047", linewidth=2.5)
    ax.plot(load_range * 100, probs_with_handoff,
            label="During Handoff", color="#e53935", linewidth=2.5, linestyle="--")
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1.2, label="50% threshold")
    ax.fill_between(load_range * 100, probs_with_handoff, alpha=0.12, color="#e53935")

    ax.set_xlabel("ICU System Load (%)", fontsize=13)
    ax.set_ylabel("Predicted SOP Failure Probability", fontsize=13)
    ax.set_title("Predicted SOP Failure Probability vs. ICU System Load",
                 fontsize=15, fontweight="bold")
    ax.legend(fontsize=12)
    ax.set_ylim(0, 1)
    ax.set_xlim(0, 100)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))

    out = CHARTS_DIR / "predictive_failure_curve.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    log.info(f"  Chart saved: {out}")

    # Key finding
    tp_base = next((l * 100 for l, p in zip(load_range, probs_no_handoff) if p >= 0.5), None)
    tp_hndoff = next((l * 100 for l, p in zip(load_range, probs_with_handoff) if p >= 0.5), None)

    print("\n────────────────────────────────────────────────────────")
    print("KEY FINDING:")
    if tp_base is not None:
        print(f"  SOP failure probability exceeds 50% when ICU system load reaches {tp_base:.0f}%")
    else:
        print("  SOP failure probability does not reach 50% within 0-100% load range (base scenario)")
    if tp_hndoff is not None:
        print(f"  When a handoff is ALSO occurring, this threshold is reached at {tp_hndoff:.0f}% load")
    else:
        print("  Handoff scenario does not reach 50% threshold either (small dataset effect)")
    print("────────────────────────────────────────────────────────\n")


def main() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    log.info("=" * 60)
    log.info("OP Deep Structure — Phase 7: Predictive Modelling")
    log.info("=" * 60)

    df_resp    = load_csv(EDGES_DIR / "edges_responds_to.csv")
    df_handoff = load_csv(EDGES_DIR / "edges_hands_off_to.csv")
    df_actions = load_csv(NODES_DIR / "nodes_actions.csv")
    df_actors  = load_csv(NODES_DIR / "nodes_actors.csv")

    df_feat = build_feature_matrix(df_resp, df_handoff, df_actions, df_actors)
    clf, feature_cols, medians = train_model(df_feat)
    probability_curve(clf, feature_cols, medians)

    print("✅ Phase 7 complete. Predictive model trained and curve saved.\n")


if __name__ == "__main__":
    main()
