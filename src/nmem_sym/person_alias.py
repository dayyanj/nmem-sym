"""Person-alias layer (relational self, Phase 6-A — dossier convergence).

The relational producers key a counterpart by whatever STABLE id its own signal carries: an
approval decision keys deference under ``authority:{id}``, an obligation keys accountability
under ``requestor:{id}``, and the identity system knows the same human as ``person:{pid}`` (or a
declared name). So one person is several differently-keyed shadows, and standing accrued under
one id is invisible when the person is later addressed by another.

This module is the convergence substrate: a small, per-owner, **additive and REVERSIBLE** record
that two identifiers name the SAME person. It is deliberately NOT a destructive merge — the
producers' id-keying is load-bearing (a wrong merge collapses two people, a wrong split loses
one), so we never rewrite a counterpart_ref; we record that two refs *alias* one person and let
reads union over them. A wrong alias is a single row to delete; a wrong merge is unrecoverable.

Consumers:
- the obligation gate's deference read unions a requester's aliases so deference recorded under a
  declared name is found when the speaker later resolves to a ``person:{id}`` (and vice-versa);
- ``delete_aliases_for`` is the forget-cascade hook (privacy — the person's aliases are removed
  alongside the identity + entity rows).

Everything is fail-open: a hiccup returns a safe empty/false and never raises into a caller.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

_table_ready = False

PERSON_ALIASES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_person_aliases (
    id            BIGSERIAL PRIMARY KEY,
    owner_agent   TEXT NOT NULL,
    ref_a         TEXT NOT NULL,          -- canonical order ref_a < ref_b so (a,b)==(b,a)
    ref_b         TEXT NOT NULL,
    source        TEXT NOT NULL DEFAULT '',
    first_seen    TIMESTAMPTZ DEFAULT NOW(),
    last_seen     TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT ck_alias_distinct CHECK (ref_a <> ref_b),
    -- COLLATE "C" so the DB's canonical-order check matches Python's codepoint ordering in
    -- _order() (a locale collation like en_US.UTF-8 orders differently and would reject valid,
    -- code-canonicalized pairs — codex).
    CONSTRAINT ck_alias_order CHECK (ref_a COLLATE "C" < ref_b COLLATE "C"),
    UNIQUE (owner_agent, ref_a, ref_b)
);
CREATE INDEX IF NOT EXISTS ix_person_alias_a ON symbol_person_aliases (owner_agent, ref_a);
CREATE INDEX IF NOT EXISTS ix_person_alias_b ON symbol_person_aliases (owner_agent, ref_b);
"""


async def _ensure_table(pool) -> bool:
    global _table_ready
    if _table_ready:
        return True
    try:
        await pool.execute(PERSON_ALIASES_TABLE_SQL)
        _table_ready = True
    except Exception as e:  # noqa: BLE001
        log.warning("symbol_person_aliases table ensure failed: %s", e)
        return False
    return True


def _norm(ref) -> str:
    return str(ref or "").strip()


def _order(a: str, b: str) -> tuple[str, str]:
    """Canonical (ref_a, ref_b) with ref_a < ref_b, so an alias is symmetric — recording
    (X, Y) and (Y, X) is the same row (matches the ck_alias_order + UNIQUE constraint)."""
    return (a, b) if a < b else (b, a)


async def record_alias(pool, *, owner_agent: str, ref_a, ref_b, source: str = "") -> bool:
    """Record that ``ref_a`` and ``ref_b`` name the SAME person for ``owner_agent`` (additive,
    reversible). No-op (returns False) when either is empty or the two are equal — an alias to
    self is meaningless. Idempotent: re-recording refreshes ``last_seen``/``source``. Fail-open."""
    a, b = _norm(ref_a), _norm(ref_b)
    if not a or not b or a == b:
        return False
    a, b = _order(a, b)
    try:
        if not await _ensure_table(pool):
            return False
        await pool.execute(
            """
            INSERT INTO symbol_person_aliases (owner_agent, ref_a, ref_b, source)
            VALUES ($1, $2, $3, $4)
            ON CONFLICT (owner_agent, ref_a, ref_b) DO UPDATE SET
                last_seen = NOW(),
                source = CASE WHEN EXCLUDED.source <> '' THEN EXCLUDED.source
                              ELSE symbol_person_aliases.source END
            """,
            owner_agent, a, b, source or "",
        )
        return True
    except Exception:  # noqa: BLE001
        log.debug("record_alias failed (non-fatal)", exc_info=True)
        return False


async def aliases_of(pool, *, owner_agent: str, ref) -> set[str]:
    """The direct (one-hop) aliases of ``ref`` for ``owner_agent`` — the other id-strings recorded
    as the same person. One hop is deliberate: the seed records direct (id ↔ name / id ↔ id) pairs,
    and a bounded single-hop union avoids unbounded transitive-closure cost on the read path.
    Excludes ``ref`` itself. Fail-open → empty set (a person with no known aliases)."""
    r = _norm(ref)
    if not r:
        return set()
    try:
        if not await _ensure_table(pool):
            return set()
        rows = await pool.fetch(
            """
            SELECT ref_a, ref_b FROM symbol_person_aliases
            WHERE owner_agent = $1 AND (ref_a = $2 OR ref_b = $2)
            """,
            owner_agent, r,
        )
    except Exception:  # noqa: BLE001
        log.debug("aliases_of failed (non-fatal)", exc_info=True)
        return set()
    out: set[str] = set()
    for row in rows:
        other = row["ref_b"] if row["ref_a"] == r else row["ref_a"]
        if other and other != r:
            out.add(other)
    return out


async def delete_aliases_for(pool, *, owner_agent: str, refs) -> int:
    """Forget-cascade hook (privacy): remove every alias row touching any of ``refs`` for
    ``owner_agent`` — call this alongside the identity + entity purge when a person is deleted so
    no alias outlives the person it linked. Returns the number of rows removed. Fail-open → 0."""
    wanted = sorted({_norm(x) for x in (refs or []) if _norm(x)})
    if not wanted:
        return 0
    try:
        if not await _ensure_table(pool):
            return 0
        rows = await pool.fetch(
            """
            DELETE FROM symbol_person_aliases
            WHERE owner_agent = $1 AND (ref_a = ANY($2::text[]) OR ref_b = ANY($2::text[]))
            RETURNING id
            """,
            owner_agent, wanted,
        )
        return len(rows)
    except Exception:  # noqa: BLE001
        log.debug("delete_aliases_for failed (non-fatal)", exc_info=True)
        return 0
