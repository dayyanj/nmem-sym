"""
drive_events — Drive-system event emission channel.

Parallel to viz_events.py:
  - viz_emit(event_type, data)   → visualisation / observability sinks
  - drive_emit(event_type, data) → drive pressure adjustment

These are two distinct channels because they have different purposes,
different cost profiles, and different on/off semantics. A subsystem
that wants the drive system to react to its activity emits via
drive_emit; the SymbolBridge registers itself as a handler when the
drive system is enabled. When drives are off (NMEM_SYM_DRIVES_ENABLED
unset), drive_emit is a single boolean check and returns immediately.

Why this exists: prior to 0.4.2, drives.EVENT_PRESSURE_MAP defined
pressure adjustments for ~20 event types, but bridge.feed_event was
called from exactly 2 sites in the entire package
(bridge.py:_handle_ltm_saved + procedural.py). Every other event source
(extract.py, dreamstate.py, plasticity, self_model, schema_induction,
analogy) emitted via viz_emit but never fed the drive accumulator.
This silently starved 'uncertainty' and 'integration' drives — both
reported as pinned at 0.0 forever in production deployments.

Usage:
    from nmem_sym.drive_events import drive_emit

    # Anywhere a subsystem completes a unit of work:
    await drive_emit('plasticity.ltp', {'edge_id': eid})

The bridge wires itself up automatically when drives are enabled; no
caller action required.

See .dev-notes/0.4.2-implementation-plan.md item 1 for the full event-source
matrix.
"""
import asyncio
import logging
from typing import Any, Callable

log = logging.getLogger(__name__)


_handlers: list[Callable[[str, dict], Any]] = []


def drive_on(handler: Callable[[str, dict], Any]) -> None:
    """Register a drive-event handler.

    Typically the SymbolBridge registers itself so events flow into
    its DriveAccumulator. Multiple handlers are allowed (e.g. for
    test recorders) — all are invoked.
    """
    _handlers.append(handler)


def drive_off(handler: Callable[[str, dict], Any]) -> None:
    """Unregister a drive-event handler. Safe if not registered."""
    try:
        _handlers.remove(handler)
    except ValueError:
        pass


async def drive_emit(event_type: str, data: dict | None = None) -> None:
    """Emit a drive-pressure event. Fire-and-forget — never blocks.

    Performance:
      - No handlers registered → single list-truthiness check, returns.
      - With handlers → each is invoked; coroutines are scheduled as
        tasks so the caller is not blocked.
      - Handler failures are caught and logged at debug — they never
        propagate to the producing subsystem.
    """
    if not _handlers:
        return

    payload = data or {}
    payload.setdefault('type', event_type)

    for handler in _handlers:
        try:
            result = handler(event_type, payload)
            if asyncio.iscoroutine(result):
                asyncio.create_task(result)
        except Exception as e:
            log.debug("drive_emit handler error for '%s': %s", event_type, e)


def drive_handler_count() -> int:
    """Number of currently-registered handlers. For diagnostics."""
    return len(_handlers)
