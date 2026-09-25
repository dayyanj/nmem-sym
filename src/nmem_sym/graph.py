"""
Graph operations: node/edge upsert, threshold updates, stats.

Shared by extraction, clustering, and activation modules.
"""
import asyncio
import json
import logging
import re

import asyncpg

from nmem_sym import config
from nmem_sym.viz_events import viz_emit

log = logging.getLogger(__name__)

# normalize_label v2 helpers (Fix A). Compiled once at import.
# Insert a space at camelCase / PascalCase boundaries BEFORE lowercasing, so
# "DriveEngine" -> "Drive Engine" -> "drive engine".
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
# Separators that are pure formatting noise, collapsed to a space — but only
# when flanked by alphanumerics on BOTH sides, so an interior "_" / "-" / "/"
# ("drive_engine", "state-of-the-art", "http/2") unifies while a leading/edge
# sign is preserved. Critically this keeps "-5%" distinct from "5%" and "-5"
# from "5": a minus sign is not an interior separator. NOT '.', '%', '#' at all
# (decimals/percentages/ID markers) — "1.04" must not become "1 04".
_SEP_CHARS = re.compile(r"(?<=[a-z0-9])[_\-/]+(?=[a-z0-9])")
_WHITESPACE = re.compile(r"\s+")

# Deadlock-retry budget for update_firing_thresholds. Concurrent extraction
# runs (EXTRACT_MAX_PARALLEL) can touch overlapping node sets; even with the
# ordered-lock UPDATE below, Postgres may occasionally pick one transaction as
# a deadlock victim. Retry a few times with small linear backoff.
_THRESHOLD_MAX_RETRIES = 4
_THRESHOLD_RETRY_BACKOFF = 0.05  # seconds, multiplied by attempt number


def normalize_label(label: str) -> str:
    """Normalize a node label for dedup.

    v2 (config.settings.normalize_v2, default on): unify case, separators (_ - /), and
    whitespace so morphological variants collapse to one dedup key —
    "DriveEngine", "drive_engine", and "Drive engine" all become "drive engine".
    Digits and '.', '%', '#' are preserved, so distinct IDs, decimals, and
    percentages stay distinct. This is the safe merge signal: embedding
    similarity collapses antonyms and ID-suffixed entities even at 0.90 cosine;
    lexical equality does not. See docs/investigation-dedup-analogy-waste.md.

    v1 (fallback): plain strip().lower().
    """
    if not config.settings.normalize_v2:
        return label.strip().lower()
    s = _CAMEL_BOUNDARY.sub(" ", label.strip())
    s = s.lower()
    s = _SEP_CHARS.sub(" ", s)
    s = _WHITESPACE.sub(" ", s).strip()
    return s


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
        ON CONFLICT (normalized_label, node_type) WHERE NOT archived
        DO UPDATE SET
            groundedness = symbol_nodes.groundedness + 1,
            source_ids = symbol_nodes.source_ids || $5::jsonb,
            updated_at = NOW()
        RETURNING id, (xmax = 0) AS inserted
        """,
        label,
        node_type,
        norm,
        json.dumps(embedding),
        json.dumps([source_ref]),
    )
    if row["inserted"]:
        await viz_emit("node.added", {"node_id": row["id"], "label": label, "node_type": node_type})
    return row["id"]


async def add_node_source(
    pool: asyncpg.Pool,
    node_id: int,
    source_ltm_id: int,
    agent_id: str | None = None,
) -> None:
    """Record that a NEW source memory mentions an already-known node (T021).

    upsert_node credits provenance (groundedness += 1, source_ids append) only when it actually
    runs — but the extraction loop caches existing nodes and skips upsert_node on a cache hit, so a
    frequently-mentioned entity kept original-source-only provenance and its groundedness never grew.
    This is the cache-hit counterpart: bump groundedness and append the source ref, WITHOUT an
    embedding (the node already exists, and ON CONFLICT never updates the embedding anyway).

    IDEMPOTENT per source memory (codex): the update only fires when THIS ltm source isn't already
    in source_ids. The run loop's `credited` set dedups WITHIN one run, but `extract(entry_ids=[id])`
    deliberately bypasses the extraction-log skip, so a node can be re-visited across runs — without
    this guard, re-extraction would manufacture groundedness. The `@>` containment test matches on
    {tier,id} (ignoring the agent field), so groundedness stays "# of distinct source memories
    mentioning this node", matching upsert_node's once-per-source semantics."""
    source_ref = {"tier": "ltm", "id": source_ltm_id}
    if agent_id:
        source_ref["agent"] = agent_id
    await pool.execute(
        """
        UPDATE symbol_nodes
        SET groundedness = groundedness + 1,
            source_ids = source_ids || $2::jsonb,
            updated_at = NOW()
        WHERE id = $1
          AND NOT (source_ids @> $3::jsonb)
        """,
        node_id,
        json.dumps([source_ref]),
        json.dumps([{"tier": "ltm", "id": source_ltm_id}]),
    )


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
    bare_source = json.dumps([{"tier": "ltm", "id": source_ltm_id}])
    row = await pool.fetchrow(
        """
        INSERT INTO symbol_edges (source_id, target_id, edge_type, weight, confidence, groundedness, source_ids, metadata)
        VALUES ($1, $2, $3, $4, $5, 1, $6::jsonb, $7::jsonb)
        ON CONFLICT (source_id, target_id, edge_type)
        DO UPDATE SET
            -- T064: `weight` is PLASTICITY-owned once the edge exists (apply_ltp raises it,
            -- apply_ltd lowers it toward the floor). Re-extraction must NOT reset it — the old
            -- `GREATEST(weight, confidence)` restored an LTD-weakened edge to its extraction
            -- confidence, so merely re-reading a memory erased what negative outcomes had learned.
            -- Corroboration from a re-read is carried by `confidence` + `groundedness`, not weight.
            confidence = GREATEST(symbol_edges.confidence, $5),
            -- T064: groundedness + source_ids are IDEMPOTENT per SOURCE memory (mirrors
            -- add_node_source): re-extracting a source already credited to this edge must not
            -- manufacture groundedness or duplicate the source ref. Match on {tier,id}, ignoring
            -- the agent field, exactly as add_node_source does. A genuinely NEW source still grounds.
            groundedness = symbol_edges.groundedness
                + CASE WHEN symbol_edges.source_ids @> $8::jsonb THEN 0 ELSE 1 END,
            source_ids = CASE WHEN symbol_edges.source_ids @> $8::jsonb
                              THEN symbol_edges.source_ids
                              ELSE symbol_edges.source_ids || $6::jsonb END,
            metadata = symbol_edges.metadata || $7::jsonb,
            updated_at = NOW()
        RETURNING id, (xmax = 0) AS inserted
        """,
        source_id,
        target_id,
        edge_type,
        confidence,
        confidence,
        json.dumps([source_ref]),
        meta_json,
        bare_source,
    )
    if row["inserted"]:
        await viz_emit(
            "edge.added",
            {"edge_id": row["id"], "source_id": source_id, "target_id": target_id, "edge_type": edge_type},
        )
    return row["id"]


async def update_firing_thresholds(
    pool: asyncpg.Pool,
    node_ids: list[int] | None = None,
):
    """Recalculate firing thresholds based on node degree.

    When ``node_ids`` is provided, only those nodes are recomputed — this is
    the common per-extraction case, where only the nodes touched by the run
    changed degree. Scoping the UPDATE to a handful of rows (instead of a
    whole-table UPDATE) is far cheaper and, crucially, avoids the deadlocks
    that concurrent full-table UPDATEs produced under load: several extraction
    runs each locking every node row in effectively arbitrary order would
    lock-wait on each other and Postgres would kill one as a deadlock victim.

    An empty ``node_ids`` list is a no-op. Passing ``None`` recomputes the
    whole table (used for backfills / one-off recomputes), still guarded by
    the deadlock-retry below.

    The scoped UPDATE locks its rows in ascending id order (via the
    ``ORDER BY id ... FOR UPDATE`` subquery) so two concurrent runs touching
    overlapping node sets acquire locks in the same order and cannot deadlock
    against each other; the retry loop covers any residual contention.
    """
    if node_ids is not None:
        if not node_ids:
            return
        # Dedup + stable order; the FOR UPDATE subquery below locks in id order.
        ids = sorted(set(node_ids))
        query = """
            UPDATE symbol_nodes n
            SET firing_threshold = LEAST(0.9, 0.3 + (
                SELECT COUNT(*) FROM symbol_edges
                WHERE source_id = n.id OR target_id = n.id
            )::float / 50.0)
            FROM (
                SELECT id FROM symbol_nodes
                WHERE id = ANY($1::bigint[])
                ORDER BY id
                FOR UPDATE
            ) locked
            WHERE n.id = locked.id
        """
        args: tuple = (ids,)
    else:
        query = """
            UPDATE symbol_nodes SET firing_threshold = LEAST(0.9, 0.3 + (
                SELECT COUNT(*) FROM symbol_edges
                WHERE source_id = symbol_nodes.id OR target_id = symbol_nodes.id
            )::float / 50.0)
        """
        args = ()

    for attempt in range(1, _THRESHOLD_MAX_RETRIES + 1):
        try:
            status = await pool.execute(query, *args)
            try:
                count = int(status.split()[-1])
            except (ValueError, AttributeError, IndexError):
                count = len(ids) if node_ids is not None else 0
            await viz_emit("edge.retuned", {"count": count})
            return
        except asyncpg.DeadlockDetectedError:
            if attempt == _THRESHOLD_MAX_RETRIES:
                raise
            log.warning(
                "update_firing_thresholds deadlock (attempt %d/%d); retrying",
                attempt, _THRESHOLD_MAX_RETRIES,
            )
            await asyncio.sleep(_THRESHOLD_RETRY_BACKOFF * attempt)


async def graph_stats(pool: asyncpg.Pool) -> dict:
    """Return current graph statistics."""
    node_count = await pool.fetchval("SELECT COUNT(*) FROM symbol_nodes WHERE NOT archived")
    edge_count = await pool.fetchval("SELECT COUNT(*) FROM symbol_edges")
    archived = await pool.fetchval("SELECT COUNT(*) FROM symbol_nodes WHERE archived")
    return {"nodes": node_count, "edges": edge_count, "archived": archived}
