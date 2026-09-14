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


async def _bump(pool, agent_id: str, canonical: str) -> None:
    await pool.execute(
        "UPDATE symbol_capability_canon SET seen_count = seen_count + 1, updated_at = NOW() "
        "WHERE agent_id = $1 AND canonical = $2", agent_id, canonical)


async def _register(pool, agent_id: str, name: str, emb: str) -> None:
    await pool.execute(
        "INSERT INTO symbol_capability_canon (agent_id, canonical, name_embedding) "
        "VALUES ($1, $2, $3::vector) ON CONFLICT (agent_id, canonical) "
        "DO UPDATE SET seen_count = symbol_capability_canon.seen_count + 1, updated_at = NOW()",
        agent_id, name, emb)


async def canonicalize(pool, embedder, name: str, *, agent_id: str = "",
                       threshold: float | None = None, backends=None, model=None,
                       timeout_s: float = 8.0) -> str:
    """Return a canonical capability string for ``name`` — tiered so cosine handles the clear
    cases and the LLM only adjudicates the ambiguous band:
      • Tier 1 (sim >= threshold): reuse the cosine-nearest canonical (no LLM).
      • Tier 2 (canon_llm_floor <= sim < threshold, ``canon_llm`` on + a backend): ask the LLM
        whether ``name`` is the SAME acquisition target as a cosine-retrieved candidate (else NEW).
      • Tier 3 (sim < floor): register ``name`` as a new canonical (no LLM).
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
        rows = await pool.fetch(
            "SELECT canonical, 1 - (name_embedding <=> $2::vector) AS sim "
            "FROM symbol_capability_canon WHERE agent_id = $1 AND name_embedding IS NOT NULL "
            "ORDER BY name_embedding <=> $2::vector LIMIT 5",
            agent_id, emb)
        if rows:
            best_sim = float(rows[0]["sim"]) if rows[0]["sim"] is not None else 0.0
            if best_sim >= thr:                                   # Tier 1 — cosine reuse
                await _bump(pool, agent_id, rows[0]["canonical"])
                return rows[0]["canonical"]
            floor = float(getattr(config.settings, "capability_acquisition_canon_llm_floor", 0.6))
            if (getattr(config.settings, "capability_acquisition_canon_llm", False)
                    and backends and best_sim >= floor):          # Tier 2 — LLM adjudication
                match = await _adjudicate(name, [r["canonical"] for r in rows],
                                          backends=backends, model=model, timeout_s=timeout_s)
                if match:
                    await _bump(pool, agent_id, match)
                    return match
        await _register(pool, agent_id, name, emb)                # Tier 3 — new canonical
        return name
    except Exception as e:  # noqa: BLE001 — never break the remedy path over a naming nicety
        log.debug("canonicalize failed (fail-open to %r): %s", name, e)
        return name


_ADJUDICATE_SCHEMA = {
    "type": "object",
    "properties": {"match": {"type": "string"}},
    "required": ["match"],
}


async def _adjudicate(name: str, candidates: list, *, backends, model, timeout_s: float) -> str | None:
    """Ask the LLM whether ``name`` is the SAME acquisition target as one of ``candidates`` —
    functional identity ('would the same acquisition unblock both?'), not surface similarity.
    Returns the matching candidate (must be one of them) or None (→ register new). Fail-open to
    None on any transport/parse error."""
    import httpx
    system = (
        "You canonicalize an agent's missing-capability names. Two names are the SAME only if the "
        "SAME acquisition (the same account/credential/tool/access) would unblock BOTH — functional "
        "identity, not mere word overlap (e.g. READ vs WRITE access differ; metrics vs logs may "
        "differ). Reply with the EXACT known name that matches, or 'NEW' if none does. JSON only.")
    listing = "\n".join(f"- {c}" for c in candidates)
    user = f"NEW capability need:\n  {name}\n\nKnown capability needs:\n{listing}\n\nSame as one of them, or NEW?"
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{backends[0]}/chat/completions",
                json={"model": model,
                      "messages": [{"role": "system", "content": system},
                                   {"role": "user", "content": user}],
                      "temperature": 0.0, "max_tokens": 120,
                      "chat_template_kwargs": {"enable_thinking": False},
                      "response_format": {"type": "json_schema", "json_schema": {
                          "name": "canon_match", "schema": _ADJUDICATE_SCHEMA}}},
                timeout=timeout_s)
            resp.raise_for_status()
        content = resp.json()["choices"][0]["message"].get("content", "").strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:]
        match = (json.loads(content).get("match") or "").strip()
        return match if match in candidates else None   # only trust an EXACT known name
    except Exception as e:  # noqa: BLE001 — fail-open: no LLM answer → register new (cosine tier)
        log.debug("canon _adjudicate failed (fail-open to NEW): %s", e)
        return None
