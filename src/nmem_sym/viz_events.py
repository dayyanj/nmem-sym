"""
Lightweight event emitter for nmem-sym visualization.

Controlled via env vars (consistent with nmem-sym's config pattern):
    NMEM_SYM_VIZ_ENABLED=1       Enable viz event emission
    NMEM_SYM_VIZ_WS_URL=ws://... WebSocket bridge URL (for direct WS mode)

When NMEM_SYM_VIZ_ENABLED is not set or "0", viz_emit is a no-op (zero cost).

Integration: copy this file to nmem-sym/src/nmem_sym/viz_events.py and add
~10 emit calls across activation.py, plasticity.py, dreamstate.py, bridge.py.
See integration points at the bottom of this file.
"""
import asyncio
import contextlib
import os
import logging
import time
from typing import Any, AsyncIterator, Callable

log = logging.getLogger(__name__)

# --- Configuration (env-var driven, matching nmem-sym's config.py pattern) ---

VIZ_ENABLED = os.environ.get("NMEM_SYM_VIZ_ENABLED", "0") == "1"
VIZ_WS_URL = os.environ.get("NMEM_SYM_VIZ_WS_URL", "ws://localhost:5175/ws")

# --- Global state ---

_handlers: list[Callable[[str, dict], Any]] = []
_enabled = VIZ_ENABLED


def viz_enable():
    """Enable event emission at runtime."""
    global _enabled
    _enabled = True
    log.info("nmem-sym viz events enabled")


def viz_disable():
    """Disable event emission at runtime."""
    global _enabled
    _enabled = False
    log.info("nmem-sym viz events disabled")


def viz_is_enabled() -> bool:
    """Check if viz events are currently enabled."""
    return _enabled


def viz_on(handler: Callable[[str, dict], Any]):
    """
    Register an event handler.

    The handler receives (event_type: str, data: dict).
    Typically the WS bridge's emit function or a JSONL recorder.
    """
    _handlers.append(handler)


def viz_off(handler: Callable[[str, dict], Any]):
    """Unregister an event handler."""
    try:
        _handlers.remove(handler)
    except ValueError:
        pass


async def viz_emit(event_type: str, data: dict) -> None:
    """
    Emit a visualization event. Fire-and-forget — never blocks the caller.

    Performance: when disabled, this is a single boolean check.
    When enabled with no handlers, it's a boolean + empty list check.
    """
    if not _enabled or not _handlers:
        return

    for handler in _handlers:
        try:
            result = handler(event_type, data)
            if asyncio.iscoroutine(result):
                asyncio.create_task(result)
        except Exception as e:
            log.debug("viz_emit handler error for '%s': %s", event_type, e)


# --- Real token-usage recording (Tier B) ----------------------------------
#
# nmem-sym's cognition calls the LLM with its own httpx client (bypassing nmem
# core's backend hook), so real token counts are captured here: each viz_llm
# site hands its response ``usage`` to ``viz_record_usage``, which (a) emits a
# ``llm.usage`` event for the overlay's live counter and (b) persists via a
# recorder the host registers at startup (closing over the agent's DB). Both are
# best-effort; persistence is independent of whether viz emission is enabled.

_usage_recorder: Callable[[int, int, str | None], Any] | None = None


def viz_set_usage_recorder(fn: Callable[[int, int, str | None], Any] | None) -> None:
    """Register the sink that persists real token usage (``fn(input, output, model)``).

    The host (nmem runtime) registers a recorder closing over the agent's DB +
    id. ``None`` clears it. Independent of viz enable/handlers — persistence must
    work even when live emission is off."""
    global _usage_recorder
    _usage_recorder = fn


async def viz_record_usage(usage: dict | None, *, model: str | None = None,
                           agent_id: str | None = None) -> None:
    """Record real LLM usage from one nmem-sym cognition call.

    ``usage`` is the provider block (OpenAI ``prompt_tokens``/``completion_tokens``
    or Anthropic ``input_tokens``/``output_tokens``). Emits ``llm.usage`` (live
    counter, gated by viz-enabled) and calls the registered persistence recorder
    (always, if set). Never raises — token accounting is not load-bearing."""
    if not usage:
        return
    inp = usage.get("prompt_tokens")
    if inp is None:
        inp = usage.get("input_tokens", 0)
    out = usage.get("completion_tokens")
    if out is None:
        out = usage.get("output_tokens", 0)
    inp, out = int(inp or 0), int(out or 0)
    if not inp and not out:
        return
    await viz_emit("llm.usage", {
        "input": inp, "output": out, "total": inp + out,
        "model": model, "agent_id": agent_id,
    })
    rec = _usage_recorder
    if rec is not None:
        try:
            result = rec(inp, out, model)
            if asyncio.iscoroutine(result):
                await result
        except Exception as e:  # noqa: BLE001
            log.debug("viz usage recorder failed: %s", e)


# --- LLM / reasoning instrumentation --------------------------------------
#
# Cortical region hints for the viz. The emit side chooses a region per LLM
# operation; the frontend maps region -> a 3D anchor (prefrontal / parietal
# association / etc.) and lights that area while the call is in flight.

REGION_PREFRONTAL = "prefrontal"          # planning, prediction, goal enrich, converse
REGION_PARIETAL = "parietal_association"  # hypothesis, causal, analogy, strategy, hole-judge
REGION_TEMPORAL = "temporal"              # triple extraction / enrichment (semantic)
REGION_PREMOTOR = "premotor"              # procedure/skill enrichment
REGION_LANGUAGE = "language"              # natural-language phrasing (Broca)
REGION_HIPPOCAMPAL = "hippocampal"        # recall attribution / surfacing


@contextlib.asynccontextmanager
async def viz_llm(
    op: str,
    region: str,
    *,
    model: str | None = None,
    agent_id: str | None = None,
    **extra: Any,
) -> "AsyncIterator[None]":
    """Wrap an LLM call so the viz shows the stack "reasoning".

    Emits ``llm.start`` on entry and ``llm.end`` on exit (with ``ok`` +
    ``latency_ms``). Zero-cost + non-throwing when viz is disabled — it never
    changes the wrapped call's control flow or result.

    Usage:
        async with viz_llm("hypothesis", REGION_PARIETAL, model=model):
            resp = await client.post(...)
    """
    if not _enabled or not _handlers:
        yield
        return
    start = time.monotonic()
    base = {"op": op, "region": region, "model": model, "agent_id": agent_id, **extra}
    await viz_emit("llm.start", dict(base))
    ok = True
    try:
        yield
    except Exception:
        ok = False
        raise
    finally:
        base["ok"] = ok
        base["latency_ms"] = round((time.monotonic() - start) * 1000, 1)
        await viz_emit("llm.end", base)


# === INTEGRATION POINTS IN NMEM-SYM ===
#
# Add `from nmem_sym.viz_events import viz_emit` to each file,
# then insert the viz_emit calls at the locations below.
# All calls are `await viz_emit(...)` — they're fire-and-forget
# when enabled and zero-cost when disabled.
#
# ──────────────────────────────────────────────────────
# activation.py — spread_activation()
# ──────────────────────────────────────────────────────
#
# After seed selection (~line 199):
#     await viz_emit('activation.seed', {
#         'node_id': seed.id, 'label': seed.label,
#         'node_type': seed.node_type, 'similarity': seed.similarity,
#     })
#
# In hop loop, after node fires (~line 266):
#     await viz_emit('activation.fired', {
#         'node_id': node.id, 'label': node.label,
#         'node_type': node.node_type, 'activation': node.activation,
#         'hop': hop, 'edge_ids': [e.id for e in incoming_edges],
#     })
#
# ──────────────────────────────────────────────────────
# plasticity.py
# ──────────────────────────────────────────────────────
#
# apply_ltp() after DB update (~line 93):
#     await viz_emit('plasticity.ltp', {
#         'edge_ids': edge_ids, 'strength': increment,
#         'newly_myelinated': [{'id': e.id, 'source_id': e.source_id,
#             'target_id': e.target_id} for e in newly_myelinated],
#     })
#
# apply_ltd() after DB update (~line 119):
#     await viz_emit('plasticity.ltd', {
#         'edge_ids': edge_ids, 'strength': decrement,
#     })
#
# create_hebbian_shortcut() after edge creation (~line 200):
#     await viz_emit('plasticity.hebbian', {
#         'edge_id': edge.id, 'node_a': node_a_id,
#         'node_b': node_b_id, 'labels': [label_a, label_b],
#     })
#
# ──────────────────────────────────────────────────────
# dreamstate.py
# ──────────────────────────────────────────────────────
#
# After target selection (step 2):
#     await viz_emit('dreamstate.target', {
#         'node_id': target.id, 'label': target.label,
#         'exploration_score': score,
#     })
#
# After hypothesis generation:
#     await viz_emit('dreamstate.hypothesis', {
#         'id': hyp.id, 'description': hyp.description,
#         'novelty': hyp.novelty_score, 'plausibility': hyp.plausibility,
#     })
#
# After salience decay:
#     await viz_emit('dreamstate.salience_decay', {'count': decayed_count})
#
# ──────────────────────────────────────────────────────
# bridge.py
# ──────────────────────────────────────────────────────
#
# In _on_ltm_saved, after extraction:
#     await viz_emit('extraction.triple', {
#         'source_label': src, 'edge_type': etype, 'target_label': tgt,
#         'source_id': src_id, 'target_id': tgt_id, 'edge_id': edge_id,
#     })
#
# In curiosity emission:
#     await viz_emit('bridge.curiosity', {
#         'hypothesis_id': hyp.id, 'description': hyp.description,
#         'novelty_score': hyp.novelty_score,
#     })
