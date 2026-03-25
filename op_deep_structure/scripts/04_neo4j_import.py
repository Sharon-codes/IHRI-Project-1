"""
04_neo4j_import.py — OP Deep Structure: Phase 5 Neo4j Import
=============================================================
Loads all processed node and edge CSVs into a running Neo4j instance
using batched UNWIND Cypher statements for performance.

Independently runnable. Requires Phase 2 (01_preprocess.py) outputs.
Loads Neo4j credentials from .env in the project root.
"""

import logging
import math
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
import os

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─── Paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
NODES_DIR    = PROJECT_ROOT / "output" / "nodes"
EDGES_DIR    = PROJECT_ROOT / "output" / "edges"

BATCH_SIZE = 500


def load_env() -> tuple[str, str, str]:
    """Load Neo4j credentials from .env file."""
    env_path = PROJECT_ROOT / ".env"
    load_dotenv(env_path)
    uri  = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER",     "neo4j")
    pwd  = os.getenv("NEO4J_PASSWORD", "")
    return uri, user, pwd


def get_driver(uri: str, user: str, pwd: str):
    """Connect to Neo4j and return a driver instance."""
    try:
        from neo4j import GraphDatabase
    except ImportError:
        raise ImportError("neo4j package not installed. Run: pip install neo4j")
    driver = GraphDatabase.driver(uri, auth=(user, pwd))
    # Verify connectivity
    with driver.session() as s:
        s.run("RETURN 1")
    log.info(f"✅ Connected to Neo4j at {uri}")
    return driver


def run_query(driver, query: str, params: dict | None = None) -> list:
    with driver.session() as s:
        result = s.run(query, params or {})
        return [record.data() for record in result]


def batch_import(driver, records: list[dict], cypher: str, label: str) -> int:
    """Import records in batches of BATCH_SIZE using UNWIND."""
    total = len(records)
    n_batches = math.ceil(total / BATCH_SIZE)
    imported = 0
    for i in range(n_batches):
        batch = records[i * BATCH_SIZE: (i + 1) * BATCH_SIZE]
        run_query(driver, cypher, {"batch": batch})
        imported += len(batch)
    log.info(f"  {label}: {imported:,} records imported in {n_batches} batch(es)")
    return imported


def df_to_records(df: pd.DataFrame) -> list[dict]:
    """Convert DataFrame to list of plain Python dicts (safe for Neo4j driver)."""
    return df.where(pd.notnull(df), None).to_dict(orient="records")


def setup_schema(driver) -> None:
    """Create constraints and indexes for fast import."""
    log.info("Setting up schema constraints and indexes …")
    statements = [
        "CREATE CONSTRAINT actor_id IF NOT EXISTS FOR (a:Actor) REQUIRE a.actor_id IS UNIQUE",
        "CREATE CONSTRAINT intent_id IF NOT EXISTS FOR (i:Intent) REQUIRE i.intent_id IS UNIQUE",
        "CREATE CONSTRAINT action_id IF NOT EXISTS FOR (ac:Action) REQUIRE ac.action_id IS UNIQUE",
        "CREATE INDEX actor_role IF NOT EXISTS FOR (a:Actor) ON (a.role)",
        "CREATE INDEX intent_order_time IF NOT EXISTS FOR (i:Intent) ON (i.order_time)",
        "CREATE INDEX action_exec_time IF NOT EXISTS FOR (ac:Action) ON (ac.execution_time)",
    ]
    for stmt in statements:
        try:
            run_query(driver, stmt)
        except Exception as e:
            log.warning(f"  Schema statement skipped (may already exist): {e}")
    log.info("  Schema setup complete.")


def import_actor_nodes(driver) -> int:
    path = NODES_DIR / "nodes_actors.csv"
    if not path.exists():
        log.warning(f"Missing {path.name} — skipping Actor import."); return 0
    df = pd.read_csv(path, low_memory=False)
    df["actor_id"] = df["actor_id"].astype(str)
    cypher = """
    UNWIND $batch AS row
    MERGE (a:Actor {actor_id: row.actor_id})
    SET a.role = row.role, a.node_type = 'Actor'
    """
    return batch_import(driver, df_to_records(df), cypher, "Actor nodes")


def import_intent_nodes(driver) -> int:
    path = NODES_DIR / "nodes_intents.csv"
    if not path.exists():
        log.warning(f"Missing {path.name} — skipping Intent import."); return 0
    df = pd.read_csv(path, low_memory=False)
    df["intent_id"] = df["intent_id"].astype(str)
    # Serialize datetimes to string (Neo4j driver handles ISO strings fine)
    if "order_time" in df.columns:
        df["order_time"] = df["order_time"].astype(str)
    cypher = """
    UNWIND $batch AS row
    MERGE (i:Intent {intent_id: row.intent_id})
    SET i.protocol_name   = row.protocol_name,
        i.order_time      = row.order_time,
        i.patient_context = toString(row.patient_context),
        i.node_type       = 'Intent'
    """
    return batch_import(driver, df_to_records(df), cypher, "Intent nodes")


def import_action_nodes(driver) -> int:
    path = NODES_DIR / "nodes_actions.csv"
    if not path.exists():
        log.warning(f"Missing {path.name} — skipping Action import."); return 0
    df = pd.read_csv(path, low_memory=False)
    df["action_id"] = df["action_id"].astype(str)
    if "execution_time" in df.columns:
        df["execution_time"] = df["execution_time"].astype(str)
    cypher = """
    UNWIND $batch AS row
    MERGE (ac:Action {action_id: row.action_id})
    SET ac.execution_time  = row.execution_time,
        ac.patient_context = toString(row.patient_context),
        ac.node_type       = 'Action'
    """
    return batch_import(driver, df_to_records(df), cypher, "Action nodes")


def import_executed_edges(driver) -> int:
    path = EDGES_DIR / "edges_executed.csv"
    if not path.exists():
        log.warning(f"Missing {path.name} — skipping EXECUTED edges."); return 0
    df = pd.read_csv(path, low_memory=False)
    df["source_actor_id"]  = df["source_actor_id"].astype(str)
    df["target_action_id"] = df["target_action_id"].astype(str)
    cypher = """
    UNWIND $batch AS row
    MATCH (a:Actor {actor_id: row.source_actor_id})
    MATCH (ac:Action {action_id: row.target_action_id})
    MERGE (a)-[:EXECUTED]->(ac)
    """
    return batch_import(driver, df_to_records(df), cypher, "EXECUTED edges")


def import_responds_to_edges(driver) -> int:
    path = EDGES_DIR / "edges_responds_to.csv"
    if not path.exists():
        log.warning(f"Missing {path.name} — skipping RESPONDS_TO edges."); return 0
    df = pd.read_csv(path, low_memory=False)
    df["source_action_id"] = df["source_action_id"].astype(str)
    df["target_intent_id"] = df["target_intent_id"].astype(str)
    cypher = """
    UNWIND $batch AS row
    MATCH (ac:Action {action_id: row.source_action_id})
    MATCH (i:Intent {intent_id: row.target_intent_id})
    MERGE (ac)-[r:RESPONDS_TO]->(i)
    SET r.delay_minutes = toFloat(row.delay_minutes)
    """
    return batch_import(driver, df_to_records(df), cypher, "RESPONDS_TO edges")


def import_hands_off_to_edges(driver) -> int:
    path = EDGES_DIR / "edges_hands_off_to.csv"
    if not path.exists():
        log.warning(f"Missing {path.name} — skipping HANDS_OFF_TO edges."); return 0
    df = pd.read_csv(path, low_memory=False)
    df["source_actor_id"] = df["source_actor_id"].astype(str)
    df["target_actor_id"] = df["target_actor_id"].astype(str)
    if "handoff_time" in df.columns:
        df["handoff_time"] = df["handoff_time"].astype(str)
    cypher = """
    UNWIND $batch AS row
    MATCH (a1:Actor {actor_id: row.source_actor_id})
    MATCH (a2:Actor {actor_id: row.target_actor_id})
    MERGE (a1)-[h:HANDS_OFF_TO {patient_context: toString(row.patient_context)}]->(a2)
    SET h.handoff_time = row.handoff_time
    """
    return batch_import(driver, df_to_records(df), cypher, "HANDS_OFF_TO edges")


def verify_import(driver) -> tuple[int, int]:
    log.info("\n🔍 Verifying import …")
    node_q = "MATCH (n) RETURN labels(n)[0] AS label, count(n) AS count ORDER BY count DESC"
    rel_q  = "MATCH ()-[r]->() RETURN type(r) AS rel_type, count(r) AS count ORDER BY count DESC"

    total_nodes = 0
    total_rels  = 0

    print("\n  Node counts:")
    for row in run_query(driver, node_q):
        print(f"    {row['label']:<15} : {row['count']:>8,}")
        total_nodes += row["count"]

    print("\n  Relationship counts:")
    for row in run_query(driver, rel_q):
        print(f"    {row['rel_type']:<18} : {row['count']:>8,}")
        total_rels += row["count"]

    return total_nodes, total_rels


def main() -> None:
    log.info("=" * 60)
    log.info("OP Deep Structure — Phase 5: Neo4j Import")
    log.info("=" * 60)

    uri, user, pwd = load_env()

    try:
        driver = get_driver(uri, user, pwd)
    except Exception as e:
        log.error(f"❌ Cannot connect to Neo4j: {e}")
        log.error("   Ensure Neo4j is running and .env credentials are correct.")
        raise SystemExit(1)

    setup_schema(driver)

    log.info("\nImporting nodes …")
    n_actors  = import_actor_nodes(driver)
    n_intents = import_intent_nodes(driver)
    n_actions = import_action_nodes(driver)

    log.info("\nImporting edges …")
    e_exec     = import_executed_edges(driver)
    e_resp     = import_responds_to_edges(driver)
    e_handoff  = import_hands_off_to_edges(driver)

    total_nodes, total_rels = verify_import(driver)

    print(
        f"\n✅ Neo4j import complete. "
        f"{total_nodes:,} nodes, {total_rels:,} relationships loaded."
    )
    driver.close()


if __name__ == "__main__":
    main()
