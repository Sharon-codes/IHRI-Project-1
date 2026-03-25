# -*- coding: utf-8 -*-
"""
02_validate_graph.py — OP Deep Structure: Phase 3 Graph Validation
==================================================================
Loads all processed node and edge CSVs and builds a directed NetworkX
graph as a lightweight in-memory validation step before Neo4j import.

Independently runnable. Requires Phase 2 (01_preprocess.py) outputs.
"""

import logging
from pathlib import Path

import networkx as nx
import pandas as pd

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─── Paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
NODES_DIR  = PROJECT_ROOT / "output" / "nodes"
EDGES_DIR  = PROJECT_ROOT / "output" / "edges"
REPORTS_DIR = PROJECT_ROOT / "output" / "reports"


def load_csv_safe(path: Path, name: str) -> pd.DataFrame | None:
    if not path.exists():
        log.warning(f"Missing: {path.name} -- skipping.")
        return None
    df = pd.read_csv(path, low_memory=False)
    log.info(f"Loaded {name}: {len(df):,} rows")
    return df


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_lines: list[str] = []

    def emit(msg: str) -> None:
        print(msg)
        report_lines.append(msg)

    emit("=" * 65)
    emit("OP Deep Structure -- Phase 3: Graph Validation (NetworkX)")
    emit("=" * 65)

    # ── Load nodes ────────────────────────────────────────────────────────────
    df_actors  = load_csv_safe(NODES_DIR / "nodes_actors.csv",           "Actors")
    df_intents = load_csv_safe(NODES_DIR / "nodes_intents.csv",          "Intents")
    df_actions = load_csv_safe(NODES_DIR / "nodes_actions.csv",          "Actions")

    # ── Load edges ────────────────────────────────────────────────────────────
    df_exec    = load_csv_safe(EDGES_DIR / "edges_executed.csv",         "EXECUTED")
    df_resp    = load_csv_safe(EDGES_DIR / "edges_responds_to.csv",      "RESPONDS_TO")
    df_handoff = load_csv_safe(EDGES_DIR / "edges_hands_off_to.csv",     "HANDS_OFF_TO")

    # ── Build directed graph ──────────────────────────────────────────────────
    G = nx.DiGraph()

    # Add actor nodes
    if df_actors is not None:
        for _, row in df_actors.iterrows():
            G.add_node(str(row["actor_id"]), node_type="Actor",
                       role=row.get("role", ""))

    # Add intent nodes
    if df_intents is not None:
        for _, row in df_intents.iterrows():
            G.add_node(str(row["intent_id"]), node_type="Intent",
                       protocol_name=row.get("protocol_name", ""))

    # Add action nodes
    if df_actions is not None:
        for _, row in df_actions.iterrows():
            G.add_node(str(row["action_id"]), node_type="Action")

    emit("\n[GRAPH] Graph Construction:")
    emit(f"  Nodes loaded: {G.number_of_nodes():,}")

    # Add EXECUTED edges
    if df_exec is not None:
        for _, row in df_exec.iterrows():
            G.add_edge(str(row["source_actor_id"]),
                       str(row["target_action_id"]),
                       edge_type="EXECUTED")

    # Add RESPONDS_TO edges
    if df_resp is not None:
        for _, row in df_resp.iterrows():
            G.add_edge(str(row["source_action_id"]),
                       str(row["target_intent_id"]),
                       edge_type="RESPONDS_TO",
                       delay_minutes=float(row.get("delay_minutes", 0)))

    # Add HANDS_OFF_TO edges
    if df_handoff is not None:
        for _, row in df_handoff.iterrows():
            G.add_edge(str(row["source_actor_id"]),
                       str(row["target_actor_id"]),
                       edge_type="HANDS_OFF_TO",
                       patient_context=str(row.get("patient_context", "")))

    emit(f"  Edges loaded: {G.number_of_edges():,}")

    # ── Graph statistics ──────────────────────────────────────────────────────
    emit("\n[STATS] Graph Statistics:")
    emit(f"  Total nodes          : {G.number_of_nodes():,}")
    emit(f"  Total edges          : {G.number_of_edges():,}")

    # Weakly connected components (directed graph)
    n_components = nx.number_weakly_connected_components(G)
    emit(f"  Weakly connected components: {n_components:,}")

    # ── Degree analysis ───────────────────────────────────────────────────────
    emit("\n[TOP10] Top 10 Actors by Out-Degree (most active caregivers):")
    actor_ids = set()
    if df_actors is not None:
        actor_ids = {str(r) for r in df_actors["actor_id"]}

    out_degrees = [(n, d) for n, d in G.out_degree() if n in actor_ids]
    top_actors = sorted(out_degrees, key=lambda x: x[1], reverse=True)[:10]
    for rank, (node, deg) in enumerate(top_actors, 1):
        role = G.nodes[node].get("role", "unknown")
        emit(f"  {rank:>2}. actor_id={node}  role={role}  out_degree={deg}")

    emit("\n[TOP10] Top 10 Intents by In-Degree (most-responded-to orders):")
    intent_ids = set()
    if df_intents is not None:
        intent_ids = {str(r) for r in df_intents["intent_id"]}

    in_degrees = [(n, d) for n, d in G.in_degree() if n in intent_ids]
    top_intents = sorted(in_degrees, key=lambda x: x[1], reverse=True)[:10]
    for rank, (node, deg) in enumerate(top_intents, 1):
        proto = G.nodes[node].get("protocol_name", "unknown")[:40]
        emit(f"  {rank:>2}. intent_id={node}  protocol={proto!r}  in_degree={deg}")

    # ── Orphaned nodes ────────────────────────────────────────────────────────
    orphans = [n for n in G.nodes() if G.degree(n) == 0]
    emit(f"\n[WARN] Orphaned nodes (zero edges): {len(orphans):,}")
    if orphans[:5]:
        emit(f"    Sample orphans: {orphans[:5]}")

    # ── Save report ───────────────────────────────────────────────────────────
    report_path = REPORTS_DIR / "graph_validation_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    emit(f"\n[DONE] Graph validation complete.")
    emit(f"   Report saved to: {report_path}")


if __name__ == "__main__":
    main()
