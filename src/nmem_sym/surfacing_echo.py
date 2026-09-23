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
