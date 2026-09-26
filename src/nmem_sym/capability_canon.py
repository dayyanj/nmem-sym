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


async def _merge_canon(pool, agent_id: str, loser: str, winner: str, loser_seen: int) -> None:
    """Merge canon row ``loser`` into ``winner`` for ``agent_id``: re-point every goal source_ref tag
    that names the loser (capability_needed drives benefit aggregation; for_capability/capability keep
    the acquisition rows consistent), fold loser's seen_count into winner, then drop the loser row.
    Atomic."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            # Re-point ONLY the keys that hold the canonical NEED: capability_needed (the benefit-
            # aggregation key _worth_it counts) and for_capability (the acquisition/workaround top-need,
            # also read by the re-emit guard). Deliberately NOT source_ref.capability — on a workaround
            # goal that is an OWNED descriptor name and on an acquisition CHAIN STEP it is a prerequisite
            # name, neither of which the canon namespace owns; rewriting it would corrupt them (review F1).
            for key in ("capability_needed", "for_capability"):
                await conn.execute(
                    "UPDATE symbol_goals "
                    "SET source_ref = jsonb_set(source_ref, ARRAY[$3::text], to_jsonb($2::text)), "
                    "    updated_at = NOW() "
                    "WHERE ($4::text = '' OR owner_agent = $4) AND source_ref->>$3 = $1",
                    loser, winner, key, agent_id)
            await conn.execute(
                "UPDATE symbol_capability_canon SET seen_count = seen_count + $3, updated_at = NOW() "
                "WHERE agent_id = $1 AND canonical = $2", agent_id, winner, int(loser_seen))
            await conn.execute(
                "DELETE FROM symbol_capability_canon WHERE agent_id = $1 AND canonical = $2",
                agent_id, loser)


async def consolidate(pool, embedder, *, agent_id: str | None = None, backends=None, model=None,
                      timeout_s: float = 8.0, max_per_cycle: int | None = None) -> int:
    """Drift-repair for canonicalize: RE-CLUSTER existing canonicals by FUNCTIONAL identity and merge
    fragments into one survivor, so benefit aggregation (goals counted by source_ref.capability_needed)
    sees a recurring need as recurring. canonicalize dedups per-mint, but a verbose variant that
    embedded below the LLM floor AT MINT TIME became its own canonical; this consolidates the residue.

    Per agent (agent_id=None → every distinct agent in the table, each in isolation): walk canonicals
    highest-seen_count first (survivors), and for each un-merged survivor find the cosine-near, not-yet-
    merged, smaller-or-equal canonicals (>= canon_llm_floor) and LLM-adjudicate FUNCTIONAL identity;
    merge every SAME one into the survivor. Bounded by max_per_cycle. Inert unless
    capability_acquisition_canonicalize AND capability_acquisition_canon_consolidate (+ canon_llm + a
    backend — it is an LLM-arbitrated merge, never cosine-alone, so it can't silently over-collapse)."""
    if not (getattr(config.settings, "capability_acquisition_canonicalize", False)
            and getattr(config.settings, "capability_acquisition_canon_consolidate", False)
            and getattr(config.settings, "capability_acquisition_canon_llm", False)):
        return 0
    if not backends or embedder is None:
        return 0
    if not await _ensure(pool):
        return 0
    cap = int(max_per_cycle if max_per_cycle is not None
              else getattr(config.settings, "capability_acquisition_canon_consolidate_max_per_cycle", 20))
    floor = float(getattr(config.settings, "capability_acquisition_canon_llm_floor", 0.45))
    # Bound TOTAL LLM adjudications per pass, not just merges (review F2): a table of near-but-genuinely-
    # different canonicals would otherwise fire ~survivors×candidates HTTP calls while few merge. When the
    # budget is spent the pass stops and resumes next cycle.
    adj_budget = cap * 5
    merged_total = 0
    adjudications = 0
    try:
        if agent_id is None:
            # Deterministic order (review F5); SKIP the '' (unowned/global) bucket in the auto-sweep —
            # a '' merge would re-point EVERY agent's goals (review F3). A '' consolidation must be an
            # explicit agent_id='' call.
            agents = [r["agent_id"] for r in await pool.fetch(
                "SELECT DISTINCT agent_id FROM symbol_capability_canon "
                "WHERE agent_id <> '' ORDER BY agent_id")]
        else:
            agents = [agent_id]
        for aid in agents:
            if merged_total >= cap or adjudications >= adj_budget:
                break
            rows = await pool.fetch(
                "SELECT canonical, name_embedding, seen_count FROM symbol_capability_canon "
                "WHERE agent_id = $1 AND name_embedding IS NOT NULL "
                "ORDER BY seen_count DESC, canonical ASC", aid)
            merged: set = set()
            for surv in rows:
                if merged_total >= cap or adjudications >= adj_budget:
                    break
                s_name = surv["canonical"]
                if s_name in merged:
                    continue
                # cosine-near, smaller-or-equal, un-merged candidates of THIS survivor
                cands = await pool.fetch(
                    "SELECT canonical, seen_count, 1 - (name_embedding <=> $2::vector) AS sim "
                    "FROM symbol_capability_canon "
                    "WHERE agent_id = $1 AND name_embedding IS NOT NULL AND canonical <> $3 "
                    "  AND seen_count <= $4 "
                    "ORDER BY name_embedding <=> $2::vector ASC LIMIT 12",
                    aid, surv["name_embedding"], s_name, int(surv["seen_count"]))
                near = [c["canonical"] for c in cands
                        if c["sim"] is not None and float(c["sim"]) >= floor
                        and c["canonical"] not in merged]
                if not near:
                    continue
                # LLM adjudicates which of `near` are the SAME acquisition as the survivor. Reuse
                # _adjudicate but from the survivor's POV: for each candidate ask "is it the survivor?".
                for cand in near:
                    if merged_total >= cap or adjudications >= adj_budget:
                        break
                    adjudications += 1
                    match = await _adjudicate(cand, [s_name], backends=backends, model=model,
                                              timeout_s=timeout_s)
                    if match == s_name:
                        c_row = next((c for c in cands if c["canonical"] == cand), None)
                        seen = int(c_row["seen_count"]) if c_row else 1
                        sim = (float(c_row["sim"]) if c_row and c_row["sim"] is not None else 0.0)
                        await _merge_canon(pool, aid, cand, s_name, seen)
                        merged.add(cand)
                        merged_total += 1
                        log.info("canon consolidate: merged %r -> %r (agent=%s sim=%.3f +seen=%d)",
                                 cand, s_name, aid, sim, seen)
    except Exception as e:  # noqa: BLE001 — hygiene pass; never break the cycle
        log.warning("canon consolidate failed (partial, fail-open): %s", e)
    if merged_total:
        log.info("canon consolidate: merged %d fragmented capability canonical(s)", merged_total)
    return merged_total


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
