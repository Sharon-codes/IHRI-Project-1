from dotenv import load_dotenv
import os
from pathlib import Path
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
from neo4j import GraphDatabase

driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI"),
    auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD"))
)

with driver.session() as s:
    nodes = list(s.run("MATCH (n) RETURN labels(n)[0] AS label, count(n) AS cnt ORDER BY cnt DESC"))
    rels  = list(s.run("MATCH ()-[r]->() RETURN type(r) AS rel, count(r) AS cnt ORDER BY cnt DESC"))

print("=== FINAL NEO4J GRAPH SUMMARY ===")
print("NODE COUNTS:")
for row in nodes:
    print(f"  {row['label']:<12} : {row['cnt']:>10,}")
total_nodes = sum(r["cnt"] for r in nodes)
print(f"  {'TOTAL':<12} : {total_nodes:>10,}")

print("\nRELATIONSHIP COUNTS:")
for row in rels:
    print(f"  {row['rel']:<18} : {row['cnt']:>10,}")
total_rels = sum(r["cnt"] for r in rels)
print(f"  {'TOTAL':<18} : {total_rels:>10,}")

driver.close()
print("\nNeo4j graph is fully loaded and ready!")
