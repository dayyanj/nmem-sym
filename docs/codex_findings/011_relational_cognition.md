# Pass 011: relational cognition

2026-09-22 · base commit `c91fe4104b4c436584319d1f959f0ca21c0c2c2e` · documentation only · finding open.

Scope: interaction-event production, relational consolidation and decay, attention/stance consumers, relationship identity, open follow-up threads and attunement updates. P2 = conditional loss of an outstanding social commitment. Delivery/response attribution is covered separately in pass 013.

## REL-001 — P2: concurrent thread updates silently lose follow-ups

**Evidence:** [note_thread](../../src/nmem_sym/relationships.py#L514) reads `open_threads`, modifies a local list, then replaces the stored JSON array through `upsert_relationship`. [resolve_thread](../../src/nmem_sym/relationships.py#L714) does the same. Neither operation locks, checks a version nor modifies just the matching thread atomically.

**Reproduction:** two real concurrent `note_thread()` calls, with mocked reads synchronized to return the same initial empty relationship, both return thread IDs but leave only one thread in the simulated persisted array. The same interleaving between addition and resolution can lose a new thread or reopen a resolved one.

**Impact:** the social-pressure projection never sees the lost commitment; there is no failed-write indication to retry. Multiple asynchronous host events are sufficient—high write volume is not required.

**Fix/test:** use atomic keyed JSON updates or normalized thread rows, or lock the relationship through read/update. Test concurrent add/add and add/resolve against PostgreSQL. Also propagate `upsert_relationship` failure from `resolve_thread`, which currently returns its local `changed` result even when persistence failed.

## Learning closure / validation

The consolidator uses a transaction, row claims, per-belief serialization and distinct-episode accounting before stamping consumption. Grounded stance has attention and narrative consumers; attunement's per-person baseline and efficacy updates are read by behavioral gates. These are closed implementation paths, not measured evidence of improved social outcomes.

A remaining design question: consolidation resets `last_decayed` for the entire accumulated evidence mass, and runs before decay. Continued reinforcement therefore preserves old evidence as well as adding new evidence. If the intended model is time-weighted evidence, decay the old mass before adding fresh events; if relationship-wide rejuvenation is intentional, retain it and test its resistance to outdated beliefs. This is **not counted as a confirmed bug**.

REL-001 was reproduced with isolated async calls. Existing relational consolidator/surface/producers/eval/budget/A-B, interaction-event and companion-attunement tests: **232 passed**. Full identity merging, communication policy and longitudinal calibration remain deeper follow-ups.
