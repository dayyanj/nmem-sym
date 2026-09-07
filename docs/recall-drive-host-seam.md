# Recall drive — the host pressure-source seam

**Status:** design → implemented (nmem-sym `SymbolBridge.seed_recall`)
**Flag:** `NMEM_SYM_RECALL_DRIVE_ENABLED` (existing) + `CONCERNS_ENABLED`
**Default:** OFF — byte-identical for agents that don't opt in.

## Problem

The `recall` drive (added with the drive system) amplifies nmem's autonomous
retrieve: when it fires it calls `bridge._do_recall(target)` →
`memory.request_surface(query, agent)` → nmem's autonomy layer surfaces relevant
memory/skills and emits `memory.surfaced`. The reverse channel works.

But the drive is **inert as shipped** because *nothing produces the pressure it
fires on*. Its own definition says so:

```python
# It fires on recall pressure that carries a TARGET (a concern/description to
# surface for) — injected by the host via inject_pressure() or a recall-routed
# concern. It is deliberately not wired to diffuse, target-less pressure: with no
# query there is nothing to surface, and deferred relief would keep re-firing it.
```

Two facts confirmed against source:

1. **`EVENT_CONCERN_MAP` has no `recall` entry.** No event routes a
   target-bearing concern to the recall drive. So the only pressure it could get
   is diffuse.
2. **`inject_pressure('recall', …)` is diffuse (target-less).** When diffuse
   recall pressure crosses threshold, the intent fires with `target=None` →
   `_do_recall(None)` → no query → `RuntimeError("recall: no query to surface")`.
   Under the deferred-relief contract the pressure is *not* discharged, so it
   just re-fires (bounded only by `threshold=0.9` + `cooldown=60`). Never useful.

So a target-bearing **recall-routed concern** is the only clean firing path, and
the designer left it "for the host." This doc adds the host seam.

## The seam: `SymbolBridge.seed_recall(query, *, ref=None, pressure=None)`

A host-facing method that seeds a target-bearing recall concern so the recall
drive has something concrete to surface *for*.

```python
bridge.seed_recall("How does Spwig's loyalty engine award points?")
```

- Uses the concern store's **`mirror`** semantics, not `reinforce`:
  - **idempotent** — re-seeding the same query *sets* pressure (doesn't stack),
    so a host that seeds the same objective every cycle can't storm the drive;
  - **`resolve_on_action=True`** — one successful surface clears the concern, so
    the drive fires *once per seeded query* and then drops. No re-fire loop.
- `target_kind='recall_query'`, `target_ref={'query': query[:200]}` (the concern
  identity), `description=query`. When the drive fires, `tick()` builds the intent
  target from the concern (`{kind, ref, description, …}`), and `_do_recall` reads
  `target['description']` as the surface query — end to end with no new plumbing.
- Default pressure = `threshold + 0.02` (just enough to win an arbitration once,
  not enough to permanently starve novelty/coherence — and it self-clears on
  action). Callers can override.
- **No-op returning `False`** when the recall drive isn't enabled or the concern
  store isn't constructed (`CONCERNS_ENABLED` off). Opt-in only.

### Why `mirror`, not `reinforce`

`reinforce` *adds* pressure and leaves the concern resolved only by explicit
resolve events. For recall we want the opposite: a host names a thing to recall,
the drive surfaces it *once*, done. `mirror`'s set-pressure + `resolve_on_action`
gives exactly that single-shot semantics and makes repeated host seeds safe.

## Firing → surfacing → discharge

1. Host: `bridge.seed_recall(obj)` → recall concern at pressure `θ+0.02`.
2. Drive tick: recall wins an arbitration → intent `{action:'recall', target:{description:obj,…}}`.
3. `_do_recall(target)` → `memory.request_surface(obj, recall_agent_id)`.
4. nmem `autonomy.surface_now` (needs `NMEM_AUTONOMY__ENABLED`) searches +
   `skills.find`, emits `memory.surfaced` with `{trigger, results, skills}`.
   Returns True iff it offered something.
5. Offered → `_do_recall` returns cleanly → intent handler strength `None → 1.0`
   → `resolve_on_action` clears the concern. Honest single-shot discharge.
   Offered nothing → `RuntimeError` → deferred relief keeps the concern (it will
   retry, or decay out). Honest — we don't claim a recall we didn't get.

## Host dependency (the other half)

`request_surface` → `autonomy.surface_now` **returns False unless
`NMEM_AUTONOMY__ENABLED`**. So the recall drive is coupled to nmem autonomy:

> `RECALL_DRIVE` requires `NMEM_AUTONOMY__ENABLED` (+ optionally `PROACTIVE_RETRIEVE`
> for the passive journal-triggered surface path; the recall drive uses the
> explicit `surface_now`, which only needs `enabled`).

And `memory.surfaced` surfaces **into the void unless the host consumes it.** The
host must subscribe (`mem.on("memory.surfaced")`) and do something with the
surfaced memory — inject it into the next pursuit's context, show it to a user,
etc. That consumer is host/adapter logic (see michelle `service/recall.py`),
not library logic.

## Future (library, not now)

The most natural *autonomous* recall trigger is a discovered knowledge gap:
`self_model.coverage_gap` / `procedure.coverage_gap` / `self_model.limitation_discovered`
already fire target-bearing events (currently routed to novelty/competence
concerns → explore/extract). Routing those to *also* seed a recall concern
("surface what I already know about the gap region") would make recall fully
autonomous with no host seed. That needs `EVENT_CONCERN_MAP` to support
multi-routing (it's single-spec today), so it's a separate, larger change. The
host seam above is sufficient and correct for now, and is what nmem-agent-core
would expose regardless.
