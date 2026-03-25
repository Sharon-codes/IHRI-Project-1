"""
_import_handoffs.py - One-shot: import HANDS_OFF_TO edges into Neo4j.
Run from the op_deep_structure directory.
"""
import math
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

uri  = os.getenv("NEO4J_URI")
user = os.getenv("NEO4J_USER")
pwd  = os.getenv("NEO4J_PASSWORD")

driver = GraphDatabase.driver(uri, auth=(user, pwd))
with driver.session() as s:
    s.run("RETURN 1")
print(f"Connected: {uri}")

BATCH_SIZE = 500
df = pd.read_csv(PROJECT_ROOT / "output/edges/edges_hands_off_to.csv", low_memory=False)
# Cast IDs to int then str to avoid '66056.0' float-string mismatch with Neo4j
df["source_actor_id"]  = pd.to_numeric(df["source_actor_id"], errors="coerce").dropna().astype(int).astype(str)
df["target_actor_id"]  = pd.to_numeric(df["target_actor_id"], errors="coerce").astype("Int64").astype(str).str.replace("<NA>", "")
df = df[df["target_actor_id"].str.strip() != ""]  # drop rows with missing target
df["handoff_time"]     = df["handoff_time"].astype(str)
df["patient_context"]  = df["patient_context"].astype(str)
records = df.where(pd.notnull(df), None).to_dict(orient="records")

cypher = """
UNWIND $batch AS row
MATCH (a1:Actor {actor_id: row.source_actor_id})
MATCH (a2:Actor {actor_id: row.target_actor_id})
MERGE (a1)-[h:HANDS_OFF_TO {patient_context: row.patient_context}]->(a2)
SET h.handoff_time = row.handoff_time
"""

total    = len(records)
n_batches = math.ceil(total / BATCH_SIZE)
imported = 0
for i in range(n_batches):
    batch = records[i * BATCH_SIZE : (i + 1) * BATCH_SIZE]
    with driver.session() as s:
        s.run(cypher, batch=batch)
    imported += len(batch)

print(f"Imported {imported:,} HANDS_OFF_TO edges in {n_batches} batches")

with driver.session() as s:
    cnt = s.run("MATCH ()-[r:HANDS_OFF_TO]->() RETURN count(r) AS cnt").single()["cnt"]
print(f"Confirmed in Neo4j: {cnt:,} HANDS_OFF_TO edges")

driver.close()
print("Done.")
