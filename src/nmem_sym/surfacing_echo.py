"""
Surfacing echo-back — post-hoc attribution (Phase 1, M4).

The participation ledger records which hypotheses were *surfaced* on a turn. Crediting
the whole surfaced set on a good outcome is noisy — the surfacer returns up to 5 items
and the answer may have leaned on one. Echo-back closes that gap: an offline LLM pass
reads each ledger row's ``produced_answer`` + the surfaced hypotheses and returns the
subset the answer actually relied on, written to ``used_ids``. The dreamstate credit
step then reinforces those edges strongly and merely refreshes the rest.

This is the "bridge" mechanism from the design (§8.3): lower-accuracy than an inline
``response_format`` echo captured at generation time, but zero host coupling — it runs
entirely in the cognitive layer over data already on the ledger row, so an agent can
start learning before its generation loop moves into agent_core.

Best-effort throughout: a row we cannot attribute simply keeps ``used_ids`` empty and is
credited against the full surfaced set. Runs only when ``surfacing_echo_enabled``.
"""
import json
import logging

import asyncpg
import httpx

from nmem_sym import config
from nmem_sym.viz_events import viz_llm, viz_record_usage, REGION_HIPPOCAMPAL

log = logging.getLogger(__name__)

_SCHEMA = {
    "type": "object",
    "properties": {"used_ids": {"type": "array", "items": {"type": "integer"}}},
    "required": ["used_ids"],
}

_SYSTEM = (
    "You determine which speculative knowledge-graph hypotheses an assistant actually "
    "RELIED ON when producing its answer. Return only the ids of hypotheses whose content "
    "is reflected, used, or built upon in the answer. If none were used, return an empty "
    "list. Never invent ids — only choose from the ids shown."
)


async def _attribute_one(
    client: httpx.AsyncClient, backend: str, model: str,
    hyps: list[tuple[int, str]], answer: str,
) -> list[int] | None:
    """Ask the LLM which of ``hyps`` (id, description) the ``answer`` relied on.
    Returns the id subset, or None on any failure (caller leaves used_ids empty)."""
    listing = "\n".join(f"[{hid}] {desc}" for hid, desc in hyps)
    user = (
        f"Surfaced hypotheses:\n{listing}\n\n"
        f"The answer that was produced:\n{answer[:4000]}\n\n"
        "Which surfaced hypothesis ids did the answer rely on?"
    )
    try:
        async with viz_llm("surfacing_attrib", REGION_HIPPOCAMPAL, model=model):
            resp = await client.post(
                f"{backend}/chat/completions",
                json={"model": model,
                      "messages": [{"role": "system", "content": _SYSTEM},
                                   {"role": "user", "content": user}],
                      "temperature": 0.1, "max_tokens": 200,
                      "chat_template_kwargs": {"enable_thinking": False},
                      "response_format": {"type": "json_schema", "json_schema": {
                          "name": "used_ids", "schema": _SCHEMA}}},
                timeout=12.0)
            resp.raise_for_status()
            await viz_record_usage(resp.json().get("usage"), model=model)
        content = resp.json()["choices"][0]["message"].get("content", "").strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:]
        data = json.loads(content)
        used = data.get("used_ids") if isinstance(data, dict) else None
        if not isinstance(used, list):
            return None
        out: list[int] = []
        for v in used:
            try:
                out.append(int(v))
            except (TypeError, ValueError):
                continue
        return out
    except Exception as e:  # noqa: BLE001
        log.debug("  echo-back attribution call failed: %s", e)
        return None


async def attribute_used_ids(
    pool: asyncpg.Pool, *,
    vllm_backends: list[str] | None = None,
    vllm_model: str | None = None,
    max_rows: int = 200,
) -> dict:
    """Fill ``used_ids`` on uncredited ledger rows that have a produced answer, so the
    credit step lands on what the answer actually used. Best-effort; returns counts."""
    stats = {"attributed": 0, "skipped": 0}
    backends = vllm_backends or config.settings.vllm_backends
    model = vllm_model or config.settings.vllm_model
    if not (backends and model):
        return stats
    backend = backends[0]
    try:
        rows = await pool.fetch(
            """
            SELECT id, hypothesis_ids, produced_answer
            FROM symbol_surfacing_ledger
            WHERE outcome IS NOT NULL
              AND credited_at IS NULL
              AND produced_answer <> ''
              AND attributed_at IS NULL
              AND hypothesis_ids <> '[]'::jsonb   -- activation-only rows can't be attributed; credit handles them
            ORDER BY surfaced_at
            LIMIT $1
            """,
            max_rows,
        )
    except Exception:
        log.warning("attribute_used_ids: ledger read failed", exc_info=True)
        return stats
    if not rows:
        return stats

    def _as_int_list(raw) -> list[int]:
        if not raw:
            return []
        seq = raw if isinstance(raw, list) else json.loads(raw)
        out: list[int] = []
        for v in seq:
            try:
                out.append(int(v))
            except (TypeError, ValueError):
                continue
        return out

    async with httpx.AsyncClient() as client:
        for r in rows:
            try:
                hyp_ids = _as_int_list(r["hypothesis_ids"])
                if not hyp_ids:
                    stats["skipped"] += 1
                    continue
                hrows = await pool.fetch(
                    "SELECT id, description FROM symbol_hypotheses WHERE id = ANY($1)", hyp_ids)
                hyps = [(int(h["id"]), h["description"] or "") for h in hrows]
                if not hyps:
                    # The surfaced hypotheses were archived/deleted — attribution is impossible.
                    # Terminally stamp the row (nothing used) so credit gives it a light refresh and
                    # it leaves the queue, instead of sitting pending forever and blocking the batch.
                    await pool.execute(
                        "UPDATE symbol_surfacing_ledger "
                        "SET used_ids = '[]'::jsonb, attributed_at = NOW() WHERE id = $1", r["id"])
                    stats["skipped"] += 1
                    continue
                used = await _attribute_one(client, backend, model, hyps, r["produced_answer"])
                if used is None:
                    stats["skipped"] += 1
                    continue
                # Guard against hallucinated ids: keep only genuinely-surfaced ones.
                valid = sorted(set(used) & set(hyp_ids))
                # Stamp attributed_at even when `valid` is empty ("nothing used") — that marks the row
                # DONE so credit_surfacing gives it only a light refresh, not full credit (T048), and
                # so this pass never re-attributes it.
                await pool.execute(
                    "UPDATE symbol_surfacing_ledger "
                    "SET used_ids = $2::jsonb, attributed_at = NOW() WHERE id = $1",
                    r["id"], json.dumps(valid),
                )
                stats["attributed"] += 1
            except Exception:
                stats["skipped"] += 1
                log.warning("attribute_used_ids: row %s failed", r.get("id"), exc_info=True)

    if stats["attributed"]:
        log.info("echo-back: attributed %d rows (%d skipped)",
                 stats["attributed"], stats["skipped"])
    return stats


# ── T068: usage-grounded analogy confirmation ────────────────────────────────
#
# Analogies only ever sat at status='candidate', so retention deleted the whole library every
# ~21 days. They now confirm by USE: a 'analogy' ledger row records which analogies were surfaced
# on a turn; this pass reads the POSITIVELY-graded ones, asks the LLM which the produced answer
# actually referenced, and promotes exactly those candidate→confirmed. Same best-effort/fail-open
# contract as the hypothesis echo above.

_ANALOGY_SYSTEM = (
    "You determine which cross-domain ANALOGIES an assistant actually RELIED ON when producing "
    "its answer. Each analogy maps a source structure to a target structure (shown as "
    "'source ~ target'). Return only the ids of analogies whose mapping is reflected, used, or "
    "built upon in the answer. If none were used, return an empty list. Never invent ids — only "
    "choose from the ids shown."
)


def _as_int_list(raw) -> list[int]:
    if not raw:
        return []
    seq = raw if isinstance(raw, list) else json.loads(raw)
    out: list[int] = []
    for v in seq:
        try:
            out.append(int(v))
        except (TypeError, ValueError):
            continue
    return out


async def _attribute_analogies_one(
    client: httpx.AsyncClient, backend: str, model: str,
    analogies: list[tuple[int, str]], answer: str,
) -> list[int] | None:
    """Ask the LLM which of ``analogies`` (id, 'src ~ tgt (schema)') the ``answer`` relied on.
    Returns the id subset, or None on any failure (caller then confirms nothing for the row)."""
    listing = "\n".join(f"[{aid}] {desc}" for aid, desc in analogies)
    user = (
        f"Surfaced analogies:\n{listing}\n\n"
        f"The answer that was produced:\n{answer[:4000]}\n\n"
        "Which surfaced analogy ids did the answer rely on?"
    )
    try:
        async with viz_llm("analogy_attrib", REGION_HIPPOCAMPAL, model=model):
            resp = await client.post(
                f"{backend}/chat/completions",
                json={"model": model,
                      "messages": [{"role": "system", "content": _ANALOGY_SYSTEM},
                                   {"role": "user", "content": user}],
                      "temperature": 0.1, "max_tokens": 200,
                      "chat_template_kwargs": {"enable_thinking": False},
                      "response_format": {"type": "json_schema", "json_schema": {
                          "name": "used_ids", "schema": _SCHEMA}}},
                timeout=12.0)
            resp.raise_for_status()
            await viz_record_usage(resp.json().get("usage"), model=model)
        content = resp.json()["choices"][0]["message"].get("content", "").strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:]
        data = json.loads(content)
        used = data.get("used_ids") if isinstance(data, dict) else None
        if not isinstance(used, list):
            return None
        out: list[int] = []
        for v in used:
            try:
                out.append(int(v))
            except (TypeError, ValueError):
                continue
        return out
    except Exception as e:  # noqa: BLE001
        log.debug("  analogy echo-back attribution call failed: %s", e)
        return None


async def _analogy_listing(pool: asyncpg.Pool, analogy_ids: list[int]) -> list[tuple[int, str]]:
    """Build (id, 'srcLabels ~ tgtLabels (schema)') for the still-CANDIDATE analogies among
    ``analogy_ids`` — already-confirmed/rejected ones are dropped (nothing to promote)."""
    rows = await pool.fetch(
        """
        SELECT a.id, a.source_nodes, a.target_nodes, s.name AS schema_name
        FROM symbol_analogies a JOIN symbol_schemas s ON s.id = a.schema_id
        WHERE a.id = ANY($1) AND a.status = 'candidate'
        """,
        analogy_ids,
    )
    if not rows:
        return []
    node_ids: set[int] = set()
    parsed: list[tuple[int, list[int], list[int], str]] = []
    for r in rows:
        src = r["source_nodes"] if isinstance(r["source_nodes"], list) else json.loads(r["source_nodes"])
        tgt = r["target_nodes"] if isinstance(r["target_nodes"], list) else json.loads(r["target_nodes"])
        src = [int(x) for x in src]
        tgt = [int(x) for x in tgt]
        node_ids.update(src)
        node_ids.update(tgt)
        parsed.append((int(r["id"]), src, tgt, r["schema_name"] or ""))
    lrows = await pool.fetch(
        "SELECT id, label FROM symbol_nodes WHERE id = ANY($1::bigint[])", list(node_ids))
    labels = {r["id"]: r["label"] for r in lrows}
    out: list[tuple[int, str]] = []
    for aid, src, tgt, schema in parsed:
        s = "→".join(labels.get(n, "?") for n in src[:3])
        t = "→".join(labels.get(n, "?") for n in tgt[:3])
        out.append((aid, f"{s} ~ {t} ({schema})"))
    return out


async def attribute_and_confirm_analogies(
    pool: asyncpg.Pool, *,
    vllm_backends: list[str] | None = None,
    vllm_model: str | None = None,
    max_rows: int = 200,
) -> dict:
    """Confirm analogies the answer actually referenced on a POSITIVE turn (T068). Reads
    'analogy' ledger rows with a positive outcome + a produced answer, attributes the used
    subset via the LLM, and promotes those candidate→confirmed. Best-effort; returns counts."""
    stats = {"confirmed": 0, "attributed": 0, "skipped": 0}
    backends = vllm_backends or config.settings.vllm_backends
    model = vllm_model or config.settings.vllm_model
    if not (backends and model):
        return stats
    backend = backends[0]
    from nmem_sym.analogy import confirm_analogy
    try:
        rows = await pool.fetch(
            """
            SELECT id, analogy_ids, produced_answer
            FROM symbol_surfacing_ledger
            WHERE surface_kind = 'analogy'
              AND outcome IS NOT NULL AND outcome > 0     -- confirm only on a positively-graded turn
              AND produced_answer <> ''
              AND attributed_at IS NULL
              AND analogy_ids <> '[]'::jsonb
            ORDER BY surfaced_at
            LIMIT $1
            """,
            max_rows,
        )
    except Exception:
        log.warning("attribute_and_confirm_analogies: ledger read failed", exc_info=True)
        return stats
    if not rows:
        return stats

    async with httpx.AsyncClient() as client:
        for r in rows:
            try:
                analogy_ids = _as_int_list(r["analogy_ids"])
                listing = await _analogy_listing(pool, analogy_ids) if analogy_ids else []
                if not listing:
                    # None still candidate (already confirmed, or deleted) → mark row done so it
                    # leaves the queue instead of being re-read every cycle.
                    await pool.execute(
                        "UPDATE symbol_surfacing_ledger "
                        "SET used_ids = '[]'::jsonb, attributed_at = NOW() WHERE id = $1", r["id"])
                    stats["skipped"] += 1
                    continue
                used = await _attribute_analogies_one(
                    client, backend, model, listing, r["produced_answer"])
                if used is None:
                    # LLM failure → leave unstamped for a later retry (bounded by the outcome window).
                    stats["skipped"] += 1
                    continue
                candidate_ids = {aid for aid, _ in listing}
                valid = sorted(set(used) & candidate_ids)   # drop hallucinated / non-surfaced ids
                for aid in valid:
                    if await confirm_analogy(pool, aid):
                        stats["confirmed"] += 1
                # Stamp done even when nothing was used, so the row leaves the queue (mirrors the
                # hypothesis echo's attributed-nothing-used handling).
                await pool.execute(
                    "UPDATE symbol_surfacing_ledger "
                    "SET used_ids = $2::jsonb, attributed_at = NOW() WHERE id = $1",
                    r["id"], json.dumps(valid))
                stats["attributed"] += 1
            except Exception:
                stats["skipped"] += 1
                log.warning("attribute_and_confirm_analogies: row %s failed",
                            r.get("id"), exc_info=True)

    if stats["confirmed"] or stats["attributed"]:
        log.info("analogy echo-back: confirmed %d, attributed %d rows (%d skipped)",
                 stats["confirmed"], stats["attributed"], stats["skipped"])
    return stats
