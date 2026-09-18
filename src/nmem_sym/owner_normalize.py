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
    if failed:
        # Not silent (codex): a collision means some ''-owned rows are genuine duplicates
        # of an existing effective-owner row and can't be folded; surface which.
        log.warning("owner-normalize: could not fold legacy owner for %s (unique collision "
                    "or missing table) — those rows stay under their old key", failed)
    return stats
