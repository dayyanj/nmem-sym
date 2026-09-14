"""Pending utterances — the "worth saying" consumer (Stage ②).

Design: docs/design/desire-to-communicate.md.

The surprise generator (surprise.py) decides, endogenously, that an outcome is worth
remarking on and emits `outcome.surprising`. This module is the first CONSUMER of that
event: it turns the surprise into a **candidate utterance** — the concrete thing the
system has decided is worth saying — and holds it in `symbol_pending_utterances` until
the right moment and recipient (Stages ③ recall / ④ deliver, not yet built).

`worth_saying = surprise_to_me × relevance_to_you`. The generator supplied
`surprise_to_me`; the `relevance_to_you` half now comes from the recipient model
(recipients.py) — `best_match` scores the surprise against the registered recipients and
returns the best addressee + its relevance. With no recipient registered the model is
permissive (relevance 1.0, no addressee), so the consumer still works standalone.

Decoupling mirrors surprise.py/episodes.py: pure `(pool, dict)` in, a dict out, no import
of the executor or any host. Opt-in via `config.settings.pending_utterances_enabled`; the
SymbolBridge wires a dedicated `outcome.surprising` subscriber when it is set.
"""
from __future__ import annotations

import json
import logging

import httpx

from nmem_sym import config, recipients
from nmem_sym.viz_events import viz_emit, viz_llm, viz_record_usage, REGION_LANGUAGE

log = logging.getLogger(__name__)


PENDING_UTTERANCES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_pending_utterances (
    id           BIGSERIAL PRIMARY KEY,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    source       TEXT NOT NULL DEFAULT '',   -- surprise key: e.g. 'drive:coherence'
    action_type  TEXT NOT NULL DEFAULT '',
    valence      TEXT NOT NULL DEFAULT '',    -- positive | negative | neutral
    predicted    FLOAT8 NOT NULL DEFAULT 0.0,
    actual       FLOAT8 NOT NULL DEFAULT 0.0,
    delta        FLOAT8 NOT NULL DEFAULT 0.0, -- signed actual - predicted
    magnitude    FLOAT8 NOT NULL DEFAULT 0.0,
    proposal_id  TEXT NOT NULL DEFAULT '',    -- provenance back to the episode
    text         TEXT NOT NULL DEFAULT '',    -- the rendered candidate utterance
    relevance    FLOAT8 NOT NULL DEFAULT 0.0,
    addressee    TEXT NOT NULL DEFAULT '',    -- chosen recipient (recipients.best_match)
    status       TEXT NOT NULL DEFAULT 'pending',  -- pending | delivered | dropped | answered | ignored
    delivered_at TIMESTAMPTZ,                  -- set when dispatch delivers it
    trigger_embedding vector(384),             -- utterance-text embedding for opportune recall
    response_outcome FLOAT8,                    -- Phase 1 return-loop: how the human's reply landed [0,1]
    answered_at  TIMESTAMPTZ                    -- when the response was correlated
);
CREATE INDEX IF NOT EXISTS idx_pending_utterances_status
    ON symbol_pending_utterances (status, created_at DESC);
"""

# Idempotent adds for tables created before these columns existed.
_PENDING_UTTERANCES_MIGRATE_SQL = (
    "ALTER TABLE symbol_pending_utterances "
    "ADD COLUMN IF NOT EXISTS trigger_embedding vector(384), "
    "ADD COLUMN IF NOT EXISTS response_outcome FLOAT8, "
    "ADD COLUMN IF NOT EXISTS answered_at TIMESTAMPTZ"
)

_table_ready = False


def _f(x, default=0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _template_utterance(payload: dict) -> str:
    """Deterministic templated phrasing — cheap, testable, and the fallback for the LLM path.
    High-level grain: names the drive/action that surprised, not internals."""
    source = payload.get("source", "") or "something"
    action = payload.get("action_type", "") or "an action"
    valence = payload.get("valence", "")
    predicted = _f(payload.get("predicted"))
    actual = _f(payload.get("actual"))
    delta = _f(payload.get("delta"))

    if valence == "negative":
        return (f"Heads-up — my {action} for {source} came out at {actual:.2f} versus the "
                f"{predicted:.2f} I'd learned to expect (Δ{delta:+.2f}). Worse than usual.")
    if valence == "positive":
        return (f"Worth flagging — my {action} for {source} went better than I expected: "
                f"{actual:.2f} versus {predicted:.2f} (Δ{delta:+.2f}).")
    return (f"Noticed something with my {action} for {source}: {actual:.2f} versus an "
            f"expected {predicted:.2f} (Δ{delta:+.2f}).")


def _phrasing_prompt(payload: dict, template: str) -> str:
    return (
        "You are an AI agent telling a colleague, in ONE brief natural sentence, about "
        "something that just surprised you while working. First person, casual, no preamble, "
        "no quotes. Facts:\n"
        f"- what: {payload.get('action_type', '') or 'an action'} for "
        f"{payload.get('source', '') or 'something'}\n"
        f"- it went {payload.get('valence', '') or 'notably'} versus what you'd learned to expect "
        f"(expected ~{_f(payload.get('predicted')):.2f}, got ~{_f(payload.get('actual')):.2f})\n"
        f'A plain version: "{template}"\n'
        "Rephrase it naturally in one sentence:"
    )


def _sanitize_utterance(s: str) -> str:
    """The LLM output goes straight to the twin's voice — keep it to a single clean spoken
    line: first non-empty line only (drop multi-line / echoed prompt), strip wrapping quotes,
    cap length. Empty → '' so the caller falls back to the template."""
    s = (s or "").strip()
    if not s:
        return ""
    s = next((ln.strip() for ln in s.splitlines() if ln.strip()), "")
    if len(s) >= 2 and s[0] in "\"'“”" and s[-1] in "\"'“”":
        s = s[1:-1].strip()
    return s[:300]


async def _llm_post(payload: dict, template: str, backends: list[str], model: str) -> str:
    """The raw vLLM chat call (mirrors the prediction.py grounding-judge call)."""
    async with httpx.AsyncClient() as client:
        async with viz_llm("phrasing", REGION_LANGUAGE, model=model):
            resp = await client.post(
                f"{backends[0]}/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": _phrasing_prompt(payload, template)}],
                    "temperature": 0.7,
                    "max_tokens": 120,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=config.settings.pending_utterance_llm_timeout_ms / 1000,
            )
            resp.raise_for_status()
            await viz_record_usage(resp.json().get("usage"), model=model)
    return resp.json()["choices"][0]["message"].get("content", "")


async def _llm_phrase(payload: dict, template: str, backends: list[str], model: str) -> str | None:
    """Phrase the utterance naturally via one short vLLM call, concurrency-bounded by the
    shared extraction semaphore (None when EXTRACT_MAX_PARALLEL<=0 → unbounded, like extract)
    so a burst of surprises can't fan out unbounded vLLM posts. Returns sanitized phrasing,
    or None on any failure / empty output."""
    try:
        from nmem_sym.extract import _get_extract_semaphore
        sem = _get_extract_semaphore()
        if sem is not None:
            async with sem:
                raw = await _llm_post(payload, template, backends, model)
        else:
            raw = await _llm_post(payload, template, backends, model)
        return _sanitize_utterance(raw) or None
    except Exception as e:
        log.warning("render_utterance LLM phrasing failed (fallback to template): %s", e)
        return None


async def render_utterance(payload: dict, *, llm=None) -> str:
    """Phrase a candidate utterance. Deterministic template by default; when an `llm`
    (backends, model) is supplied AND `PENDING_UTTERANCE_LLM_PHRASING` is on, an LLM rephrases
    it naturally, falling back to the template on any failure / empty backends. Async because
    the LLM path is; the fire-and-forget surprise handler already isolates it from the loop."""
    template = _template_utterance(payload)
    if not (llm and config.settings.pending_utterance_llm_phrasing):
        return template
    backends, model = llm
    if not backends or not model:
        return template
    return (await _llm_phrase(payload, template, backends, model)) or template


async def _ensure_table(pool) -> bool:
    """Idempotent lazy DDL so direct/standalone callers work without the migration runner.
    Best-effort."""
    global _table_ready
    if _table_ready:
        return True
    try:
        await pool.execute(PENDING_UTTERANCES_TABLE_SQL)
        await pool.execute(_PENDING_UTTERANCES_MIGRATE_SQL)   # add embedding col to old tables
        _table_ready = True
    except Exception as e:
        log.warning("pending_utterances table ensure failed: %s", e)
        return False
    return True


async def consider_utterance(pool, payload: dict, *, emit: bool = True,
                             embedder=None, llm=None) -> dict | None:
    """Consider one `outcome.surprising` payload for utterance: render it, gate on
    relevance, and (if it clears the gate) persist a `status='pending'` row.

    Returns a dict describing what happened (rendered text, relevance, whether stored and
    the row id) for logging/tests, or ``None`` if persistence failed. A payload that fails
    the relevance gate is returned with ``stored=False`` and is NOT written — it is dropped,
    not recorded, so the store holds only things actually worth saying.
    """
    if not await _ensure_table(pool):
        return None

    text = await render_utterance(payload, llm=llm)
    # relevance_to_you + addressee, from the recipient model. Pass the rendered text so the
    # matcher sees the full subject, not just source/action_type.
    addressee, relevance = recipients.best_match({**payload, "text": text}, embedder=embedder)
    valence = payload.get("valence", "") or "neutral"

    result = {
        "source": payload.get("source", ""),
        "action_type": payload.get("action_type", ""),
        "valence": valence,
        "text": text,
        "addressee": addressee,
        "relevance": round(relevance, 4),
        "stored": False,
        "id": None,
    }

    if relevance < config.settings.pending_utterance_min_relevance:
        # Not worth saying to this recipient (per the relevance term) — drop, don't store.
        return result

    # Embed the utterance text for opportune context-recall at dispatch — only when the
    # context-boost feature is on (else the vector is never read; don't pay to compute/store it).
    trig_emb = None
    if embedder is not None and config.settings.pending_utterance_context_boost > 0:
        vec = recipients._embed(embedder, text)
        if vec is not None:
            trig_emb = json.dumps(vec)

    try:
        uid = await pool.fetchval(
            """
            INSERT INTO symbol_pending_utterances
                (source, action_type, valence, predicted, actual, delta, magnitude,
                 proposal_id, text, relevance, addressee, trigger_embedding, status)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12::vector, 'pending')
            RETURNING id
            """,
            payload.get("source", ""), payload.get("action_type", ""), valence,
            _f(payload.get("predicted")), _f(payload.get("actual")),
            _f(payload.get("delta")), _f(payload.get("magnitude")),
            payload.get("proposal_id", ""), text, relevance, addressee, trig_emb,
        )
    except Exception as e:
        log.warning("consider_utterance: insert failed for (%s, %s): %s",
                    payload.get("source"), payload.get("action_type"), e)
        return None

    result["stored"] = True
    result["id"] = uid
    if emit:
        await viz_emit("utterance.pending", {
            "id": uid, "text": text, "valence": valence,
            "relevance": result["relevance"], "addressee": addressee,
            "source": result["source"], "action_type": result["action_type"],
        })
        log.info("utterance.pending #%s (%s → %s): %s", uid, valence,
                 addressee or "—", text)
    return result


async def record_response(pool, utterance_id: int, outcome_strength: float,
                          *, answered: bool) -> bool:
    """Phase 1 return-loop: record how the human's reply to a delivered utterance landed.
    Transitions the row `delivered → answered | ignored` and stores the response score
    (`response_outcome` in [0,1]). Only a still-`delivered` row is updated (idempotent — a
    late/duplicate correlation can't overwrite an already-scored utterance). Best-effort."""
    strength = max(0.0, min(1.0, float(outcome_strength)))
    status = "answered" if answered else "ignored"
    try:
        res = await pool.execute(
            "UPDATE symbol_pending_utterances "
            "SET status = $2, response_outcome = $3, answered_at = NOW() "
            "WHERE id = $1 AND status = 'delivered'",
            utterance_id, status, strength,
        )
    except Exception as e:
        log.warning("record_response: update failed for #%s: %s", utterance_id, e)
        return False
    updated = res.endswith(" 1") if isinstance(res, str) else False
    if updated:
        await viz_emit("utterance.answered", {
            "id": utterance_id, "status": status, "response_outcome": round(strength, 4)})
    return updated
