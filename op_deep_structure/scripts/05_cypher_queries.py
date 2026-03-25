"""
05_cypher_queries.py — OP Deep Structure: Phase 6 Cypher Analysis
==================================================================
Runs three analytical Cypher queries against Neo4j and saves results
as CSV reports. Requires Phase 5 (04_neo4j_import.py) to have been run.

Independently runnable. Loads credentials from .env.
"""

import logging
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR  = PROJECT_ROOT / "output" / "reports"


def load_env():
    load_dotenv(PROJECT_ROOT / ".env")
    return (
        os.getenv("NEO4J_URI",      "bolt://localhost:7687"),
        os.getenv("NEO4J_USER",     "neo4j"),
        os.getenv("NEO4J_PASSWORD", ""),
    )


def get_driver(uri: str, user: str, pwd: str):
    from neo4j import GraphDatabase
    driver = GraphDatabase.driver(uri, auth=(user, pwd))
    with driver.session() as s:
        s.run("RETURN 1")
    log.info(f"✅ Connected to Neo4j at {uri}")
    return driver


def run_query_to_df(driver, query: str, limit_print: int = 20) -> pd.DataFrame:
    with driver.session() as s:
        result = s.run(query)
        records = [r.data() for r in result]
    df = pd.DataFrame(records)
    log.info(f"  Query returned {len(df):,} rows")
    if len(df) > 0:
        print(df.head(limit_print).to_string(index=False))
    return df


# ─── Query 1: Semantic Drift Detection ───────────────────────────────────────

QUERY_DRIFT = """
MATCH (intent:Intent)
MATCH (intent)<-[response:RESPONDS_TO]-(action:Action)
MATCH (actor:Actor)-[:EXECUTED]->(action)
WITH actor, intent, action, response.delay_minutes AS drift_score
WHERE drift_score > 60
RETURN actor.role           AS Caregiver_Role,
       intent.protocol_name AS Protocol,
       drift_score,
       intent.order_time    AS Order_Time,
       action.execution_time AS Execution_Time
ORDER BY drift_score DESC
LIMIT 50
"""

# ─── Query 2: Handoff Friction Analysis ──────────────────────────────────────

QUERY_HANDOFF_FRICTION = """
MATCH (a1:Actor)-[h:HANDS_OFF_TO]->(a2:Actor)
MATCH (a2)-[:EXECUTED]->(action:Action)-[r:RESPONDS_TO]->(intent:Intent)
WHERE action.execution_time > h.handoff_time
WITH a1.role AS From_Role,
     a2.role AS To_Role,
     r.delay_minutes AS post_handoff_delay,
     h.patient_context AS context
WHERE post_handoff_delay > 30
RETURN From_Role, To_Role,
       count(*)              AS handoff_count,
       avg(post_handoff_delay)  AS avg_delay,
       max(post_handoff_delay)  AS max_delay
ORDER BY avg_delay DESC
"""

# ─── Query 3: Most Vulnerable Protocols ──────────────────────────────────────

QUERY_VULNERABLE = """
MATCH (intent:Intent)<-[r:RESPONDS_TO]-(:Action)
WHERE r.delay_minutes > 60
RETURN intent.protocol_name        AS Protocol,
       count(r)                    AS failure_count,
       avg(r.delay_minutes)        AS avg_delay_when_failed
ORDER BY failure_count DESC
LIMIT 20
"""


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    log.info("=" * 60)
    log.info("OP Deep Structure — Phase 6: Cypher Analytical Queries")
    log.info("=" * 60)

    uri, user, pwd = load_env()
    try:
        driver = get_driver(uri, user, pwd)
    except Exception as e:
        log.error(f"❌ Cannot connect to Neo4j: {e}")
        raise SystemExit(1)

    # ── Query 1 ────────────────────────────────────────────────────────────────
    log.info("\n📊 Query 1: Semantic Drift Detection (delay > 60 min) …")
    df1 = run_query_to_df(driver, QUERY_DRIFT)
    out1 = REPORTS_DIR / "semantic_drift_top50.csv"
    df1.to_csv(out1, index=False)
    log.info(f"  Saved: {out1}")

    # ── Query 2 ────────────────────────────────────────────────────────────────
    log.info("\n📊 Query 2: Handoff Friction by Role …")
    df2 = run_query_to_df(driver, QUERY_HANDOFF_FRICTION)
    out2 = REPORTS_DIR / "handoff_friction_by_role.csv"
    df2.to_csv(out2, index=False)
    log.info(f"  Saved: {out2}")

    # ── Query 3 ────────────────────────────────────────────────────────────────
    log.info("\n📊 Query 3: Most Vulnerable Protocols …")
    df3 = run_query_to_df(driver, QUERY_VULNERABLE)
    out3 = REPORTS_DIR / "vulnerable_protocols.csv"
    df3.to_csv(out3, index=False)
    log.info(f"  Saved: {out3}")

    driver.close()
    print("\n✅ Phase 6 complete. Three CSV reports saved to output/reports/")


if __name__ == "__main__":
    main()
