"""Owner-scope normalization for ISOLATED agents.

Folds legacy ``''``/NULL-owned rows onto the agent's ``effective_owner`` so every
owner-scoped subsystem keys the SAME value (fixes the historical write≠read splits
where one subsystem stored under '' and another read under the recall id).

**ISOLATED (single-tenant DB) ONLY.** Never run on a shared hive DB — there a ''
row may belong to a different agent and folding it onto one owner would misattribute
it. The caller gates on ``bridge._is_isolated()``.

Runs **every isolated boot** (idempotent by effect: only ''/NULL rows move; a no-op
once clean). Deliberately NOT gated on a persistent marker — that would (a) risk
marking success after a partial failure, and (b) miss NEW ''/NULL rows produced by
external writers that still stamp a legacy owner (e.g. host persona re-seeding goals
under a null hive id on a later boot). Per-table best-effort: a missing table or a
unique-constraint collision is logged (WARNING — never silent) and skipped rather
than aborting the pass or being recorded as done.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

# (table, owner_column) — the owner-scoped subsystems that historically wrote under ''.
# Includes the surfacing ledger (its agent_id propagates into interaction-events →
# relational beliefs, so a legacy '' there re-splits the relational self). Excludes:
# shared self_* nodes (unowned by design), interoception tables (internally consistent,
# left under their own key), and the dead owner columns on symbol_episodes/
# _pending_utterances/_requestors/_obligations (never read).
_TABLES = [
    ("symbol_goals", "owner_agent"),
    ("self_capability_stats", "agent_id"),
    ("self_capability_scoped", "agent_id"),
    ("symbol_surfacing_ledger", "agent_id"),
    ("symbol_interaction_events", "owner_agent"),
    ("symbol_relational_edges", "owner_agent"),
    ("symbol_concerns", "owner_agent"),
    # NOTE: symbol_transitions (T019) is NOT a simple UPDATE fold — see the count-summing merge
    # below. A scoped writer (record_action_outcome) can create an owner-owned transition BEFORE
    # this normalization runs on the first tick, so the owner partition is not guaranteed empty;
    # a plain owner UPDATE would then hit UNIQUE (agent_id, state_sig, action, next_state) and
    # abort — stranding every legacy '' transition permanently. Merge counts instead.
    # NOTE: symbol_relationships (companion C1) is deliberately NOT folded here. It is born
    # owner-scoped (upsert_relationship always writes the caller's owner_agent), so there is never
    # legacy ''-owned data to migrate — a fold entry would be pure speculation. It also carries a
    # collision-capable UNIQUE (owner_agent, person_ref) index, so a ''→owner move is all-or-nothing
    # (one collision strands every ''-owned row, unlike the collision-free interaction_events fold),
    # and adding it would make normalize_owner_scope touch a possibly-not-yet-migrated table on an
    # isolated boot when the lane is off. If a genuine legacy-fold need ever arises, add it with the
    # episodes-style INSERT-ON-CONFLICT-DO-NOTHING + DELETE dedup, not this simple UPDATE.
]


def _rowcount(status: str | None) -> int:
    # asyncpg execute() returns e.g. "UPDATE 7"
    try:
        return int((status or "").split()[-1])
    except (ValueError, IndexError):
        return 0


async def normalize_owner_scope(pool, owner: str) -> dict:
    """Fold ''/NULL → ``owner`` across the owner-scoped tables. Returns {table: n_moved}
    for tables that changed. No-op (returns {}) if owner is empty. Best-effort per table;
    a collision/missing table is logged (WARNING) and skipped."""
    stats: dict = {}
    if not owner:
        return stats
    failed: list[str] = []
    for table, col in _TABLES:
        try:
            # table/col come from the hardcoded _TABLES list (never user input) — safe to
            # interpolate (identifiers can't be bound parameters); owner IS bound.
            status = await pool.execute(
                f"UPDATE {table} SET {col} = $1 WHERE {col} = '' OR {col} IS NULL", owner)
            n = _rowcount(status)
            if n:
                stats[table] = n
        except Exception:  # noqa: BLE001 — missing table / unique collision → skip that table
            failed.append(table)
            log.debug("owner-normalize: %s update raised (missing or unique collision)",
                      table, exc_info=True)
    # Episode ledger (codex P1): its PK includes turn_id, so a plain owner UPDATE aborts
    # on ANY turn collision between the ''-owned and owner-owned sets. Move-with-dedup —
    # copy the legacy rows onto `owner` ignoring conflicts, then drop the originals — so
    # historical episodes follow their belief (else post-normalization consolidation would
    # overwrite the moved belief's absolute episode_count without its history).
    #
    # Move episodes ONLY when the relational-edges move itself succeeded (codex): the edges
    # UPDATE is atomic (all-or-nothing), so if a legacy edge collided with an existing owner
    # edge it aborted and ALL legacy beliefs stayed under ''. Detaching their episode history
    # onto `owner` there would count legacy episodes against a destination belief that never
    # received the matching evidence stats — premature grounding — while orphaning the
    # originals. Keep belief and episode moves coupled: skip episodes if edges didn't move.
    if "symbol_relational_edges" in failed:
        log.warning("owner-normalize: relational-edges move failed (collision) — leaving the "
                    "episode ledger under the legacy owner too, so history stays with its belief")
    else:
        try:
            await pool.execute(
                """
                INSERT INTO symbol_relational_episodes
                      (owner_agent, counterpart_ref, relation, domain, turn_id, first_seen)
                SELECT $1, counterpart_ref, relation, domain, turn_id, first_seen
                FROM symbol_relational_episodes
                WHERE owner_agent = '' OR owner_agent IS NULL
                ON CONFLICT DO NOTHING
                """, owner)
            deleted = await pool.execute(
                "DELETE FROM symbol_relational_episodes WHERE owner_agent = '' OR owner_agent IS NULL")
            n = _rowcount(deleted)
            if n:
                stats["symbol_relational_episodes"] = n
        except Exception:  # noqa: BLE001 — missing table → skip
            failed.append("symbol_relational_episodes")
            log.debug("owner-normalize: symbol_relational_episodes move raised (missing table)",
                      exc_info=True)
    # World-model transitions (T019): count-summing merge. Copy each legacy '' transition onto
    # `owner`, and where the owner already observed the same (state_sig, action, next_state) ADD
    # the counts (never drop history to a unique collision), then delete the originals.
    try:
        await pool.execute(
            """
            INSERT INTO symbol_transitions
                  (agent_id, state_sig, action, next_state, count, updated_at)
            SELECT $1, state_sig, action, next_state, count, updated_at
            FROM symbol_transitions
            WHERE agent_id = '' OR agent_id IS NULL
            ON CONFLICT (agent_id, state_sig, action, next_state)
            DO UPDATE SET count = symbol_transitions.count + EXCLUDED.count, updated_at = NOW()
            """, owner)
        deleted = await pool.execute(
            "DELETE FROM symbol_transitions WHERE agent_id = '' OR agent_id IS NULL")
        n = _rowcount(deleted)
        if n:
            stats["symbol_transitions"] = n
    except Exception:  # noqa: BLE001 — missing table → skip
        failed.append("symbol_transitions")
        log.debug("owner-normalize: symbol_transitions merge raised (missing table)", exc_info=True)

    # Failure memory (T035): its owner partition is NOT empty — the postmortem Stage A
    # distiller already writes lessons under effective_owner() while the raw outcome path
    # historically wrote under ''. So a plain owner UPDATE would abort on any situation_key
    # shared between the '' (raw) and owner (distilled) sets (UNIQUE (agent_id, situation_key)).
    # Move-with-reconcile — copy the '' rows onto `owner`; on a collision KEEP the richer distilled
    # owner row's fields but take GREATEST(seen_count) so a repeatedly-failing strategy isn't
    # under-reported (postmortem distillation writes seen_count=1 with bump_seen=False, so the raw
    # '' row is the one carrying the true recurrence count). Then drop the originals.
    try:
        # Guarantee the current symbol_failures schema (the `distilled` column + its backfill, and the
        # other lazily-added columns this move references) exists BEFORE the fold. Owner normalization
        # can run before any failure-memory op on an upgraded DB; without this the INSERT would fail on
        # the missing column, the move would be skipped, and the once-per-process guard would not retry
        # it until a restart (codex). Idempotent + cached (_table_ready).
        from nmem_sym.failures import _ensure_table as _ensure_failures_table
        await _ensure_failures_table(pool)
        await pool.execute(
            """
            INSERT INTO symbol_failures
                  (agent_id, situation_key, action_type, goal_id, failure_signature,
                   signature_embedding, attempted_strategy, reason_failed, recovery_action,
                   preventative_rule, failure_class, episode_id, remedy, seen_count,
                   created_at, updated_at, distilled)
            SELECT $1, situation_key, action_type, goal_id, failure_signature,
                   signature_embedding, attempted_strategy, reason_failed, recovery_action,
                   preventative_rule, failure_class, episode_id, remedy, seen_count,
                   created_at, updated_at, distilled
            FROM symbol_failures
            WHERE agent_id = '' OR agent_id IS NULL
            ON CONFLICT (agent_id, situation_key)
            -- The non-colliding move (INSERT) carries the T037 `distilled` marker in the column list
            -- above, so a moved distilled lesson keeps its protection. On a COLLISION the policy is
            -- "the owner row wins its fields" — so leave its `distilled` marker UNTOUCHED (tied to the
            -- lesson we're keeping). OR-ing the incoming marker in would flag the retained (possibly
            -- raw) fields as distilled without copying the lesson, wrongly freezing a raw error (codex).
            DO UPDATE SET seen_count = GREATEST(symbol_failures.seen_count, EXCLUDED.seen_count)
            """, owner)
        deleted = await pool.execute(
            "DELETE FROM symbol_failures WHERE agent_id = '' OR agent_id IS NULL")
        n = _rowcount(deleted)
        if n:
            stats["symbol_failures"] = n
    except Exception:  # noqa: BLE001 — missing table → skip
        failed.append("symbol_failures")
        log.debug("owner-normalize: symbol_failures move raised (missing table)", exc_info=True)
    if failed:
        # Not silent (codex): a collision means some ''-owned rows are genuine duplicates
        # of an existing effective-owner row and can't be folded; surface which.
        log.warning("owner-normalize: could not fold legacy owner for %s (unique collision "
                    "or missing table) — those rows stay under their old key", failed)
    return stats
