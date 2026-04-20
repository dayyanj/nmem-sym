"""
Graph operations: node/edge upsert, threshold updates, stats.

Shared by extraction, clustering, and activation modules.
"""
import json
import logging

import asyncpg

log = logging.getLogger(__name__)


def normalize_label(label: str) -> str:
    """Normalize a node label for dedup."""
    return label.strip().lower()


async def upsert_node(
    pool: asyncpg.Pool,
    label: str,
    node_type: str,
    embedding: list[float],
    source_ltm_id: int,
    agent_id: str | None = None,
) -> int:
    """Insert or update a symbol node. Returns node ID."""
    norm = normalize_label(label)
    source_ref = {"tier": "ltm", "id": source_ltm_id}
    if agent_id:
        source_ref["agent"] = agent_id
    row = await pool.fetchrow(
        """
        INSERT INTO symbol_nodes (label, node_type, normalized_label, embedding, groundedness, source_ids)
        VALUES ($1, $2, $3, $4, 1, $5::jsonb)
        ON CONFLICT (normalized_label, node_type)
        DO UPDATE SET
            groundedness = symbol_nodes.groundedness + 1,
            source_ids = symbol_nodes.source_ids || $5::jsonb,
            updated_at = NOW()
        RETURNING id
        """,
        label,
        node_type,
        norm,
        json.dumps(embedding),
        json.dumps([source_ref]),
    )
    return row["id"]


async def upsert_edge(
    pool: asyncpg.Pool,
    source_id: int,
    target_id: int,
    edge_type: str,
    confidence: float,
    source_ltm_id: int,
    agent_id: str | None = None,
    metadata: dict | None = None,
) -> int:
    """Insert or update a symbol edge. Returns edge ID.

    When metadata is provided, it is merged into the edge's metadata JSONB
    column (existing keys preserved, new keys added). This is used by causal
    extraction to store conditions, mechanism, and causal_strength.
    """
    source_ref = {"tier": "ltm", "id": source_ltm_id}
    if agent_id:
        source_ref["agent"] = agent_id
    meta_json = json.dumps(metadata) if metadata else "{}"
    row = await pool.fetchrow(
        """
        INSERT INTO symbol_edges (source_id, target_id, edge_type, weight, confidence, groundedness, source_ids, metadata)
        VALUES ($1, $2, $3, $4, $5, 1, $6::jsonb, $7::jsonb)
        ON CONFLICT (source_id, target_id, edge_type)
        DO UPDATE SET
            weight = GREATEST(symbol_edges.weight, $4),
            confidence = GREATEST(symbol_edges.confidence, $5),
            groundedness = symbol_edges.groundedness + 1,
            source_ids = symbol_edges.source_ids || $6::jsonb,
            metadata = symbol_edges.metadata || $7::jsonb,
            updated_at = NOW()
        RETURNING id
        """,
        source_id,
        target_id,
        edge_type,
        confidence,
        confidence,
        json.dumps([source_ref]),
        meta_json,
    )
    return row["id"]


async def update_firing_thresholds(pool: asyncpg.Pool):
    """Recalculate firing thresholds based on node degree."""
    await pool.execute("""
        UPDATE symbol_nodes SET firing_threshold = LEAST(0.9, 0.3 + (
            SELECT COUNT(*) FROM symbol_edges
            WHERE source_id = symbol_nodes.id OR target_id = symbol_nodes.id
        )::float / 50.0)
    """)


async def graph_stats(pool: asyncpg.Pool) -> dict:
    """Return current graph statistics."""
    node_count = await pool.fetchval("SELECT COUNT(*) FROM symbol_nodes WHERE NOT archived")
    edge_count = await pool.fetchval("SELECT COUNT(*) FROM symbol_edges")
    archived = await pool.fetchval("SELECT COUNT(*) FROM symbol_nodes WHERE archived")
    return {"nodes": node_count, "edges": edge_count, "archived": archived}
