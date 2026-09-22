# 20 — embedding / sensory integration / interoception SQL (Round 3)

Files: [embedding.py](../../src/nmem_sym/embedding.py), [integration.py](../../src/nmem_sym/integration.py)
(SensoryGroundingReconciler), [sensory_context.py](../../src/nmem_sym/sensory_context.py),
[interoception.py](../../src/nmem_sym/interoception.py) (source-signal SQL only).

## Findings

### BUG — HIGH/MED — the integration state machine silently drops the grounding-LOSS transition on gradual decay
`SensoryGroundingReconciler._transition` ([integration.py:126-158](../../src/nmem_sym/integration.py#L126)):
when a `confirmed` cluster's confidence falls into the promoted band `[0.5, 0.85)`, line 144 sets
`self._phase[cid] = "promoted"` — **erasing the "was confirmed" memory**. The revoke branch (line 150)
only fires `if prev == "confirmed"`. So a solidly-grounded cluster that decays gradually
(`confirmed → promoted-band → <0.4`) never emits `bridge.grounding_revoked`, so the `link` integration
concern is never minted. Only a **single-scan jump** `confirmed → <0.4` (skipping the promoted band)
works — and scans are periodic per drive tick, so gradual decay (the common case) is missed. Test
coverage only exercises the direct jump. **The "grounding lost" half of the integration percept rarely
fires.**

### BUG — MED — the reconciler scan is truncated against exactly the clusters that revoke
`_fetch_rows` does `ORDER BY grounding_confidence DESC NULLS LAST LIMIT 512`
([integration.py:100-109](../../src/nmem_sym/integration.py#L100)). Low-confidence clusters (those
losing grounding) sort to the **bottom** and get truncated on a >512-cluster store, so their
`confirmed → revoked` drop is never observed and the in-memory phase stays `confirmed` forever. The
comment claims the "actionable" most-grounded clusters are covered, but revocation detection needs the
low-confidence tail. Bounded to large sensory stores.

### LEARNING — MED — integration is wired at intake, dead-stub at discharge
Reconciler → `feed_event` → integration concerns is real ([bridge.py:2344-2354](../../src/nmem_sym/bridge.py#L2344),
`drive_registry.py:547`). But `relief_action="ground_sensory"` is a 0.0 stub
([bridge.py:4841,6182](../../src/nmem_sym/bridge.py#L4841) "would trigger sensory grounding (external
system)"), and there are **zero `ground_sensory` actuators and zero consumers of
`sensory.promoted/grounded/grounding_*`** in nmem/nmem-act (grep). The generic `discharge_drive` only
fires on a verified `drive:<name>` outcome, which never exists for integration. So integration pressure
can fall **only** when the external sensor autonomously re-grounds and the reconciler emits the
resolving event — the agent has no behaviour that actively grounds. Deliberately capped at
`integration_setpoint=0.85` ("awaiting actuator"); acknowledged in-repo. Combined with the HIGH bug
above, integration barely perceives loss and cannot act on it.

### UNCLOSED LOOP — MED — `impasse_rate` runs 2 DB queries per `sense()` but is dead under default config
`_collect_signals` unconditionally runs the `impasse_count`/`active_goals` queries
([interoception.py:267-280](../../src/nmem_sym/interoception.py#L267)), but `impasse_rate` is read only
in `_compute_dominance`'s legacy `else` branch (line 408), which runs only when
`goal_planning_enabled=False` — and the default is `True`. So under the shipping config this is **2 DB
round-trips per tick, discarded** (and, moot-ly, not owner-scoped unlike its sibling query). Same dead
pattern as `procedure_match_rate` (from `_cached_stats`, no DB cost). Move both behind the same gate.

## Checked clean (no bug — recorded)
- **Embedding dimension mismatch is well-guarded on the SymbolGraph path**: `api.py:125-130` probes a
  real embedding and raises on `len != 384`, defeating nmem's lazy 384-placeholder; standalone
  `default_embedder` callers skip the probe but a wrong-dim vector fails loud at the pgvector
  `vector(384)` boundary — no silent similarity corruption. No embedding cache exists (moot concern).
  All indexes are `vector_cosine_ops` and `LocalEmbedder` normalizes → ranking-invariant.
- **Interoception source-signal SQL arithmetic is safe**: divisions guarded (`GREATEST(...,1)`/`or 1`);
  `dead_end_count::float` avoids integer division; time windows consistent; every source column is
  genuinely written (`dead_end_count`, `resolved_at`, `impasse_cycles`, `somatic_marker`, `myelinated`);
  `goal_plan_steps` join is G1-guarded. `verified_advancement_events` + obligation signals are correctly
  owner-scoped and fully consumed. (The frozen `_cached_stats` valence/appraisal issue remains — R1 #1.)
