"""T037 / FAIL-001 — the symbol_failures upsert must not let an OLDER failure's distillation clobber
a NEWER lesson. Undistilled failures are distilled newest-first, but the upsert overwrote the lesson
unconditionally, so the oldest (applied last) won. The episode-time guard (EXCLUDED.episode_id >=
stored.episode_id; symbol_episodes.id is BIGSERIAL) makes the newest episode's lesson win regardless
of processing order. These exercise the real ON CONFLICT SQL, so they need Postgres.
"""
import os

import pytest

_DSN = os.environ.get("NMEM_SYM_TEST_DSN")
pytestmark = [
    pytest.mark.skipif(not _DSN, reason="set NMEM_SYM_TEST_DSN to a throwaway Postgres (pgvector)"),
    pytest.mark.asyncio,
]


class _Emb:
    def embed(self, _text):
        return [0.0] * 384          # signature_embedding is vector(384)


async def _conn():
    import asyncpg
    from nmem_sym import failures, config
    config.settings.failure_memory_enabled = True
    failures._table_ready = False
    c = await asyncpg.connect(_DSN)
    await c.execute("CREATE EXTENSION IF NOT EXISTS vector; DROP TABLE IF EXISTS symbol_failures;")
    return c


async def _distill(conn, *, episode_id, tag, cls="wrong_strategy", seen=False):
    from nmem_sym import failures
    await failures.record_failure(
        conn, _Emb(), action_type="web_research", goal_id=7, failure_signature=f"sig-{tag}",
        attempted_strategy=f"strategy-{tag}", reason_failed=f"cause {tag}",
        recovery_action=f"fix {tag}", preventative_rule=f"avoid {tag}",
        failure_class=cls, remedy=f"remedy-{tag}", episode_id=episode_id,
        bump_seen=seen, distilled=True)


async def _row(conn):
    return await conn.fetchrow(
        "SELECT failure_signature, attempted_strategy, reason_failed, recovery_action, "
        "preventative_rule, failure_class, remedy, episode_id, seen_count "
        "FROM symbol_failures WHERE situation_key = 'web_research|7'")


async def test_older_distillation_does_not_clobber_newer_lesson():
    conn = await _conn()
    try:
        await _distill(conn, episode_id=200, tag="B")      # newest distilled first (as the sweep does)
        await _distill(conn, episode_id=100, tag="A", cls="goal_ill_posed")  # older, applied last
        r = await _row(conn)
        assert r["recovery_action"] == "fix B"             # newer lesson survives
        assert r["reason_failed"] == "cause B"
        assert r["preventative_rule"] == "avoid B"
        assert r["failure_class"] == "wrong_strategy"
        assert r["remedy"] == "remedy-B"
        assert r["episode_id"] == 200
        # codex: retrieval metadata must stay consistent with the RETAINED (newer) lesson —
        # the older episode's signature/strategy must NOT leak in.
        assert r["failure_signature"] == "sig-B"
        assert r["attempted_strategy"] == "strategy-B"
    finally:
        await conn.execute("DROP TABLE IF EXISTS symbol_failures")
        await conn.close()


async def test_distillation_without_episode_id_does_not_partially_overwrite():
    """codex: a distillation with a NULL episode_id can't be verified newer — it must not partially
    overwrite an episode-backed lesson (no new diagnosis paired with old advice)."""
    from nmem_sym import failures
    conn = await _conn()
    try:
        await _distill(conn, episode_id=200, tag="B")
        await failures.record_failure(                     # distillation, but NO episode_id
            conn, _Emb(), action_type="web_research", goal_id=7, failure_signature="sig-C",
            attempted_strategy="strategy-C", reason_failed="cause C", recovery_action="fix C",
            preventative_rule="avoid C", failure_class="goal_ill_posed", remedy="remedy-C",
            episode_id=None, distilled=True)
        r = await _row(conn)
        # the whole record stays B — no field mixes in C
        assert (r["reason_failed"], r["recovery_action"], r["preventative_rule"],
                r["failure_class"], r["remedy"], r["episode_id"]) == (
                "cause B", "fix B", "avoid B", "wrong_strategy", "remedy-B", 200)
        assert r["failure_signature"] == "sig-B"
    finally:
        await conn.execute("DROP TABLE IF EXISTS symbol_failures")
        await conn.close()


async def test_guard_is_order_independent_newer_still_wins():
    conn = await _conn()
    try:
        await _distill(conn, episode_id=100, tag="A")      # older distilled FIRST this time
        await _distill(conn, episode_id=200, tag="B")      # newer applied last → still wins
        r = await _row(conn)
        assert r["recovery_action"] == "fix B"
        assert r["episode_id"] == 200
    finally:
        await conn.execute("DROP TABLE IF EXISTS symbol_failures")
        await conn.close()


async def test_distillation_with_empty_recovery_is_still_applied():
    """codex: an accepted post-mortem may leave recovery_action empty. Because `distilled=True` is
    the explicit discriminator (not recovery text), its class/preventative/reason must still land
    and the episode stamp — not be silently discarded as if it were a raw write."""
    from nmem_sym import failures
    conn = await _conn()
    try:
        await failures.record_failure(              # raw first → undistilled row (episode_id NULL)
            conn, _Emb(), action_type="web_research", goal_id=7,
            failure_signature="sig-raw", reason_failed="err")
        await failures.record_failure(              # distillation with EMPTY recovery
            conn, _Emb(), action_type="web_research", goal_id=7, failure_signature="sig-D",
            attempted_strategy="strategy-D", reason_failed="root cause D", recovery_action="",
            preventative_rule="avoid D", failure_class="policy_blocked", remedy="respect_policy",
            episode_id=500, distilled=True)
        r = await _row(conn)
        assert r["failure_class"] == "policy_blocked"   # NOT discarded
        assert r["preventative_rule"] == "avoid D"
        assert r["reason_failed"] == "root cause D"
        assert r["remedy"] == "respect_policy"
        assert r["episode_id"] == 500                    # episode stamped as the lesson's
        assert r["recovery_action"] == ""                # the distilled (empty) recovery, atomically
    finally:
        await conn.execute("DROP TABLE IF EXISTS symbol_failures")
        await conn.close()


async def test_episode_backed_distillation_replaces_episodeless_lesson():
    """codex R4: a stored distilled lesson that lacks an episode_id must NOT be permanently frozen —
    a later distillation that DOES carry an episode replaces it (an unstamped lesson is less
    authoritative than an episode-backed one)."""
    from nmem_sym import failures
    conn = await _conn()
    try:
        await failures.record_failure(              # distilled lesson, NO episode_id
            conn, _Emb(), action_type="web_research", goal_id=7, failure_signature="sig-E",
            attempted_strategy="strategy-E", reason_failed="cause E", recovery_action="fix E",
            preventative_rule="avoid E", failure_class="wrong_strategy", remedy="remedy-E",
            episode_id=None, distilled=True)
        await _distill(conn, episode_id=500, tag="F")   # episode-backed distillation → must replace
        r = await _row(conn)
        assert r["recovery_action"] == "fix F"
        assert r["reason_failed"] == "cause F"
        assert r["episode_id"] == 500
        assert r["failure_signature"] == "sig-F"        # metadata follows the applied lesson
    finally:
        await conn.execute("DROP TABLE IF EXISTS symbol_failures")
        await conn.close()


async def test_backfill_marks_preexisting_distilled_rows():
    """codex R4 (P1): ADD COLUMN distilled DEFAULT FALSE would strip protection from lessons distilled
    BEFORE the column existed. The schema DDL backfills the marker from distillation evidence, so a
    pre-upgrade lesson is still protected against a raw recurrence."""
    import asyncpg
    from nmem_sym import failures, config
    config.settings.failure_memory_enabled = True
    conn = await asyncpg.connect(_DSN)
    await conn.execute("CREATE EXTENSION IF NOT EXISTS vector; DROP TABLE IF EXISTS symbol_failures;")
    try:
        failures._table_ready = False
        await failures._ensure_table(conn)                 # current schema (has `distilled`)
        await conn.execute("ALTER TABLE symbol_failures DROP COLUMN distilled")   # simulate pre-upgrade DB
        await conn.execute(
            "INSERT INTO symbol_failures (situation_key, failure_signature, reason_failed, "
            "recovery_action, episode_id) "
            "VALUES ('web_research|7', 'sig-old', 'old cause', 'old fix', 100)")  # a pre-existing lesson
        failures._table_ready = False
        await failures._ensure_table(conn)                 # re-run DDL → re-add column + BACKFILL
        assert await conn.fetchval(
            "SELECT distilled FROM symbol_failures WHERE situation_key = 'web_research|7'") is True
        # protection now holds: a raw recurrence must not overwrite the (backfilled) lesson
        await failures.record_failure(conn, _Emb(), action_type="web_research", goal_id=7,
                                      failure_signature="sig-raw", reason_failed="raw error")
        r = await _row(conn)
        assert r["reason_failed"] == "old cause"
        assert r["recovery_action"] == "old fix"
    finally:
        await conn.execute("DROP TABLE IF EXISTS symbol_failures")
        await conn.close()


async def test_owner_normalization_preserves_distilled_marker():
    """codex R5: the owner fold copies legacy '' rows onto the owner. The copy must carry the
    `distilled` marker, or a moved distilled lesson silently loses protection (a later raw recurrence
    would overwrite its root cause)."""
    from nmem_sym import failures, owner_normalize, config
    config.settings.failure_memory_enabled = True
    conn = await _conn()
    try:
        failures._table_ready = False
        await failures._ensure_table(conn)
        await failures.record_failure(              # a DISTILLED lesson under the legacy '' owner
            conn, _Emb(), action_type="web_research", goal_id=7, failure_signature="sig-D",
            reason_failed="root cause D", recovery_action="fix D", preventative_rule="avoid D",
            failure_class="wrong_strategy", remedy="remedy-D", episode_id=100,
            distilled=True, agent_id="")
        await owner_normalize.normalize_owner_scope(conn, "michelle")
        assert await conn.fetchval(
            "SELECT distilled FROM symbol_failures WHERE agent_id='michelle' "
            "AND situation_key='web_research|7'") is True           # marker carried across the fold
        await failures.record_failure(              # raw recurrence under the owner
            conn, _Emb(), action_type="web_research", goal_id=7, failure_signature="sig-raw",
            reason_failed="raw error", agent_id="michelle")
        r = await conn.fetchrow(
            "SELECT reason_failed, recovery_action FROM symbol_failures WHERE agent_id='michelle'")
        assert r["reason_failed"] == "root cause D"                 # protection held
        assert r["recovery_action"] == "fix D"
    finally:
        await conn.execute("DROP TABLE IF EXISTS symbol_failures")
        await conn.close()


async def test_owner_fold_collision_keeps_owner_marker():
    """codex R7: on a fold collision the owner row's fields win, so its `distilled` marker must stay
    tied to THOSE fields — not be flipped True from the incoming '' row, which would freeze a raw
    error against future refresh."""
    from nmem_sym import failures, owner_normalize, config
    config.settings.failure_memory_enabled = True
    conn = await _conn()
    try:
        failures._table_ready = False
        await failures._ensure_table(conn)
        await failures.record_failure(              # owner already has a RAW row for this situation
            conn, _Emb(), action_type="web_research", goal_id=7, failure_signature="sig-ownerraw",
            reason_failed="owner raw error", agent_id="michelle")
        await failures.record_failure(              # a legacy '' DISTILLED lesson, same situation
            conn, _Emb(), action_type="web_research", goal_id=7, failure_signature="sig-D",
            reason_failed="cause D", recovery_action="fix D", preventative_rule="avoid D",
            failure_class="wrong_strategy", remedy="remedy-D", episode_id=100,
            distilled=True, agent_id="")
        await owner_normalize.normalize_owner_scope(conn, "michelle")
        row = await conn.fetchrow(
            "SELECT reason_failed, distilled FROM symbol_failures WHERE agent_id='michelle'")
        assert row["distilled"] is False                 # owner's raw marker, not falsely protected
        assert row["reason_failed"] == "owner raw error" # owner fields won
        await failures.record_failure(              # a later raw recurrence CAN still refresh reason
            conn, _Emb(), action_type="web_research", goal_id=7, failure_signature="sig-raw2",
            reason_failed="newer raw error", agent_id="michelle")
        assert await conn.fetchval(
            "SELECT reason_failed FROM symbol_failures WHERE agent_id='michelle'") == "newer raw error"
    finally:
        await conn.execute("DROP TABLE IF EXISTS symbol_failures")
        await conn.close()


async def test_owner_normalization_upgrades_schema_first():
    """codex R6: owner normalization can run BEFORE any failure-memory op on an upgraded DB. It must
    self-ensure the current schema (adds `distilled` + backfill), or the fold fails on the missing
    column and is skipped until a restart — leaving legacy rows invisible to owner-scoped retrieval."""
    import asyncpg
    from nmem_sym import failures, owner_normalize, config
    config.settings.failure_memory_enabled = True
    conn = await asyncpg.connect(_DSN)
    await conn.execute("CREATE EXTENSION IF NOT EXISTS vector; DROP TABLE IF EXISTS symbol_failures;")
    try:
        failures._table_ready = False
        await failures._ensure_table(conn)
        await conn.execute("ALTER TABLE symbol_failures DROP COLUMN distilled")   # pre-upgrade shape
        await conn.execute(
            "INSERT INTO symbol_failures (agent_id, situation_key, failure_signature, reason_failed, "
            "recovery_action, episode_id) VALUES ('', 'web_research|7', 'sig', 'old cause', 'old fix', 100)")
        failures._table_ready = False              # nothing has ensured the CURRENT schema yet
        await owner_normalize.normalize_owner_scope(conn, "michelle")   # must self-upgrade + move
        row = await conn.fetchrow(
            "SELECT distilled FROM symbol_failures WHERE agent_id='michelle' "
            "AND situation_key='web_research|7'")
        assert row is not None and row["distilled"] is True   # row moved AND its marker backfilled
    finally:
        await conn.execute("DROP TABLE IF EXISTS symbol_failures")
        await conn.close()


async def test_raw_recurrence_after_episodeless_distillation_keeps_reason():
    """codex R3: a distilled lesson that lacks an episode_id is still protected by the sticky
    `distilled` marker — a later raw recurrence must not refresh reason_failed while keeping the
    distilled recovery (which would pair an unrelated error with the advice)."""
    from nmem_sym import failures
    conn = await _conn()
    try:
        await failures.record_failure(              # distilled lesson, NO episode_id
            conn, _Emb(), action_type="web_research", goal_id=7, failure_signature="sig-D",
            attempted_strategy="strategy-D", reason_failed="root cause D", recovery_action="fix D",
            preventative_rule="avoid D", failure_class="wrong_strategy", remedy="remedy-D",
            episode_id=None, distilled=True)
        await failures.record_failure(              # later RAW recurrence, different error text
            conn, _Emb(), action_type="web_research", goal_id=7, failure_signature="sig-raw",
            reason_failed="unrelated new error")
        r = await _row(conn)
        assert r["reason_failed"] == "root cause D"  # NOT overwritten by the raw error
        assert r["recovery_action"] == "fix D"       # advice intact — no mixed record
        assert r["seen_count"] == 2                   # recurrence still counted
    finally:
        await conn.execute("DROP TABLE IF EXISTS symbol_failures")
        await conn.close()


async def test_raw_refailure_preserves_lesson_and_does_not_bump_episode():
    from nmem_sym import failures
    conn = await _conn()
    try:
        await _distill(conn, episode_id=200, tag="B")      # distilled lesson from episode 200
        # a later RAW re-failure (no distilled fields) from a newer episode 300
        await failures.record_failure(
            conn, _Emb(), action_type="web_research", goal_id=7, failure_signature="sig-raw",
            reason_failed="fresh error text", episode_id=300, bump_seen=True)
        r = await _row(conn)
        assert r["recovery_action"] == "fix B"             # lesson intact
        assert r["reason_failed"] == "cause B"             # distilled root cause preserved over raw
        assert r["episode_id"] == 200                      # NOT bumped to 300 (tracks the lesson)
        assert r["seen_count"] == 2                        # recurrence still counted
    finally:
        await conn.execute("DROP TABLE IF EXISTS symbol_failures")
        await conn.close()
