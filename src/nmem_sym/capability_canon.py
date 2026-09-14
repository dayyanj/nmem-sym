"""Canonical capability-need identity (Phase C.3) — collapse the LLM's bespoke near-duplicate
capability names to ONE canonical string so Stage-D portfolio benefit can aggregate.

Stage C's ``_acquire_llm`` names the missing capability in free text; over real traffic it emits
synonyms / word-order / punctuation variants of the SAME underlying need (observed live on
michelle: ``access-to-dj-ai-performance-metrics`` vs ``access-to-proprietary-dj-ai-performance-
metrics`` vs ``…-performance-logs`` — 43 distinct strings for ~a handful of needs). The worth-it
benefit is an EXACT-STRING count over ``source_ref.capability_needed``, so a recurring gap never
*looks* recurring and the acquisition arm stays dormant for exactly the scenario it exists for.

``canonicalize`` maps a freshly-named capability to a cosine-similar EXISTING canonical name (above
a threshold), else registers it as new — reused everywhere capability identity matters (the goal
tag, the acquisition ``for_capability``, the re-emit guard). Opt-in via
``NMEM_SYM_CAPABILITY_ACQUISITION_CANONICALIZE`` (default off → returns the name unchanged =
byte-identical). Best-effort: any error fails OPEN to the original name. Owner-scoped.
"""
from __future__ import annotations

import json
import logging

from nmem_sym import config

log = logging.getLogger(__name__)

_table_ready = False

SYMBOL_CAPABILITY_CANON_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_capability_canon (
    id             BIGSERIAL PRIMARY KEY,
    agent_id       TEXT NOT NULL DEFAULT '',
    canonical      TEXT NOT NULL,                 -- the first-seen (canonical) name for a cluster
    name_embedding vector(384),                   -- of the canonical name, for cosine matching
    seen_count     INT NOT NULL DEFAULT 1,        -- how many named variants collapsed here
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (agent_id, canonical)
);
"""


def _embed(embedder, text: str) -> str:
    vec = embedder.embed(text)
    return json.dumps(vec.tolist() if hasattr(vec, "tolist") else list(vec))


async def _ensure(pool) -> bool:
    global _table_ready
    if _table_ready:
        return True
    try:
        await pool.execute(SYMBOL_CAPABILITY_CANON_TABLE_SQL)
        _table_ready = True
    except Exception as e:  # noqa: BLE001
        log.warning("symbol_capability_canon ensure failed: %s", e)
        return False
    return True


async def canonicalize(pool, embedder, name: str, *, agent_id: str = "",
                       threshold: float | None = None) -> str:
    """Return a canonical capability string for ``name``: a cosine-similar existing canonical
    (whose ``seen_count`` is bumped) if one is >= ``threshold``, else ``name`` registered as new.
    No-op (returns ``name``) unless ``capability_acquisition_canonicalize``. Fail-open to ``name``."""
    if not getattr(config.settings, "capability_acquisition_canonicalize", False):
        return name
    name = (name or "").strip()
    if not name or embedder is None:
        return name
    thr = (threshold if threshold is not None
           else float(getattr(config.settings, "capability_acquisition_canon_threshold", 0.85)))
    if not await _ensure(pool):
        return name
    try:
        emb = _embed(embedder, name)
        row = await pool.fetchrow(
            "SELECT canonical, 1 - (name_embedding <=> $2::vector) AS sim "
            "FROM symbol_capability_canon WHERE agent_id = $1 AND name_embedding IS NOT NULL "
            "ORDER BY name_embedding <=> $2::vector LIMIT 1",
            agent_id, emb)
        if row is not None and row["sim"] is not None and float(row["sim"]) >= thr:
            await pool.execute(
                "UPDATE symbol_capability_canon SET seen_count = seen_count + 1, updated_at = NOW() "
                "WHERE agent_id = $1 AND canonical = $2", agent_id, row["canonical"])
            return row["canonical"]
        await pool.execute(
            "INSERT INTO symbol_capability_canon (agent_id, canonical, name_embedding) "
            "VALUES ($1, $2, $3::vector) ON CONFLICT (agent_id, canonical) "
            "DO UPDATE SET seen_count = symbol_capability_canon.seen_count + 1, updated_at = NOW()",
            agent_id, name, emb)
        return name
    except Exception as e:  # noqa: BLE001 — never break the remedy path over a naming nicety
        log.debug("canonicalize failed (fail-open to %r): %s", name, e)
        return name
