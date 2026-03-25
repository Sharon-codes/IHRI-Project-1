"""
07_network_propagation.py — OP Deep Structure: Phase 8 R₀ Analysis
====================================================================
Models how a primary SOP failure cascades through the patient-action
network, analogous to R₀ in epidemiology.

Independently runnable. Requires Phase 2 (01_preprocess.py) outputs.
"""

import logging
from pathlib import Path
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import seaborn as sns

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

PRIMARY_THRESHOLD   = 60.0   # minutes — seed node failure
SECONDARY_THRESHOLD = 30.0   # minutes — downstream failure
MAX_HOPS            = 3

sns.set_theme(style="darkgrid")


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


# ─── Step 8.1 — Build propagation graph ─────────────────────────────────────

def build_propagation_graph(
    df_resp:    pd.DataFrame,
    df_actions: pd.DataFrame,
) -> nx.DiGraph:
    """Build sequential action chain per patient context."""
    log.info("Building propagation graph …")

    df_actions = parse_dt(df_actions, "execution_time")

    # Build action-level delay lookup
    resp_delay = df_resp.set_index("source_action_id")["delay_minutes"].to_dict()

    G = nx.DiGraph()

    # Add all action nodes
    for _, row in df_actions.iterrows():
        aid = str(row["action_id"])
        delay = resp_delay.get(aid, 0.0)
        G.add_node(aid,
                   patient_context=str(row.get("patient_context", "")),
                   execution_time=row.get("execution_time"),
                   delay_minutes=float(delay) if pd.notna(delay) else 0.0)

    # Build sequential chains within each patient context
    df_sorted = df_actions.sort_values(["patient_context", "execution_time"])
    for ctx, group in df_sorted.groupby("patient_context"):
        aids = group["action_id"].astype(str).tolist()
        for i in range(len(aids) - 1):
            src = aids[i]
            tgt = aids[i + 1]
            tgt_delay = G.nodes[tgt].get("delay_minutes", 0.0)
            G.add_edge(src, tgt, weight=tgt_delay)

    log.info(f"  Propagation graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    return G


# ─── Step 8.2 — Identify seed nodes ─────────────────────────────────────────

def get_seed_nodes(G: nx.DiGraph) -> list[str]:
    seeds = [n for n, d in G.nodes(data=True)
             if d.get("delay_minutes", 0.0) > PRIMARY_THRESHOLD]
    log.info(f"  Seed nodes (delay > {PRIMARY_THRESHOLD} min): {len(seeds):,}")
    return seeds


# ─── Step 8.3 — BFS propagation ──────────────────────────────────────────────

def propagate(G: nx.DiGraph, seeds: list[str]) -> list[dict]:
    results = []
    for seed in seeds:
        visited   = {seed}
        queue     = deque([(seed, 0)])  # (node, hop_count)
        secondary = 0
        max_delay = 0.0

        while queue:
            node, hops = queue.popleft()
            if hops >= MAX_HOPS:
                continue
            for _, nbr in G.out_edges(node):
                if nbr in visited:
                    continue
                visited.add(nbr)
                nbr_delay = G.nodes[nbr].get("delay_minutes", 0.0)
                if nbr_delay > SECONDARY_THRESHOLD:
                    secondary += 1
                    max_delay = max(max_delay, nbr_delay)
                queue.append((nbr, hops + 1))

        results.append({
            "seed_action_id":         seed,
            "downstream_failure_count": secondary,
            "max_downstream_delay":    max_delay,
        })

    return results


# ─── Step 8.4 — R₀ equivalent ────────────────────────────────────────────────

def compute_r0(results: list[dict]) -> float:
    total_seeds = len(results)
    total_downstream = sum(r["downstream_failure_count"] for r in results)
    r0 = total_downstream / max(1, total_seeds)
    return r0


# ─── Step 8.5 — Chart ────────────────────────────────────────────────────────

def chart_r0_distribution(results: list[dict]) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    counts = [r["downstream_failure_count"] for r in results]

    fig, ax = plt.subplots(figsize=(10, 5))
    if counts:
        sns.histplot(counts, ax=ax, bins=max(1, min(20, len(set(counts)))),
                     color="#e53935", edgecolor="white", alpha=0.85)
    ax.set_xlabel("Downstream Secondary Failures per Seed Node", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title(
        f"R₀ Propagation Distribution (max {MAX_HOPS} hops from each primary failure)",
        fontsize=14, fontweight="bold"
    )

    out = CHARTS_DIR / "r0_propagation_distribution.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    log.info(f"  Chart saved: {out}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    log.info("=" * 60)
    log.info("OP Deep Structure — Phase 8: Network Propagation / R₀")
    log.info("=" * 60)

    df_resp    = load_csv(EDGES_DIR / "edges_responds_to.csv")
    df_actions = load_csv(NODES_DIR / "nodes_actions.csv")

    G     = build_propagation_graph(df_resp, df_actions)
    seeds = get_seed_nodes(G)

    if not seeds:
        log.warning(
            "No seed nodes found (no delays > 60 min in RESPONDS_TO). "
            "This is expected if the dataset is very small or all delays are short."
        )
        seeds = []
        results = []
        r0 = 0.0
    else:
        log.info("Running BFS propagation from seed nodes …")
        results = propagate(G, seeds)
        r0 = compute_r0(results)

    total_secondary = sum(r["downstream_failure_count"] for r in results)

    print("\n" + "═" * 55)
    print("NETWORK PROPAGATION RESULT:")
    print(f"  Total primary SOP failures (seed nodes): {len(seeds):,}")
    print(f"  Total secondary failures within {MAX_HOPS} hops:  {total_secondary:,}")
    print(f"  R₀ equivalent: {r0:.3f}")
    print(
        f"  Interpretation: Each critical SOP failure triggers an average of "
        f"{r0:.2f} downstream protocol deviations"
    )
    print("═" * 55 + "\n")

    chart_r0_distribution(results)
    print("✅ Phase 8 complete. R₀ analysis done.\n")


if __name__ == "__main__":
    main()
