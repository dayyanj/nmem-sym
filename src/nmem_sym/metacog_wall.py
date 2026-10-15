"""Metacognition Track-1 — Slice A0 (OBSERVE, shadow): the standing-wall registry.

The first "regulate"-wire substrate. A0 only OBSERVES — it does NO admission test, goal mutation, concern
suspension, principal messaging, or retry authorization (those are A1/A2). It maintains
``metacog_wall_registry`` (migration 085) with two row kinds:

  • ``host_fact``       — a deterministic, host-confirmed precondition. The host hands us a SECRET-FREE
    :class:`WallSnapshot` (built from the SAME config reader the tool handlers use — never the token
    itself). When the credential is absent the token-gated operations (``repo_list_repos`` /
    ``repo_search_code``) are ACTIVE walls; when present they are ``resolved``; when the snapshot is
    unavailable they are ``unknown`` (NOT "active"). ``operation_key`` is the registered tool name.
  • ``failure_cluster`` — a NOMINATION from the failure-memory snapshot (``symbol_failures`` normalized-
    reason clusters). ``operation_key`` is NULL (we never invent an operation dependency); ``state`` is
    always ``candidate`` (volume alone never activates a wall); the raw observed reason + ``distilled``
    flag + provenance are preserved verbatim for audit.

Contracts (codex disposition #2): host-owned secret-free snapshot; ``unknown`` ≠ ``active``; nominations
carry no invented dependency; runs on a DEDICATED bounded observer pool (``quest_obs_pool``); fail-open
(any error → drop, never raises into the caller); flag-gated (``metacog_wall_observe``), default OFF ⇒
byte-identical (no loop, no query, no write).
"""
from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

from nmem_sym import config

log = logging.getLogger(__name__)

# The token-gated repo operations whose "needs an access token" precondition IS the wall
# (nmem/agent_core/repo_tools.py: listing + code search require a token; read/browse/commits do not).
# (registered_tool_name, provider, resource_scope, human condition).
_KNOWN_TOKEN_WALLS: tuple[tuple[str, str, str, str], ...] = (
    ("repo_list_repos", "github", "repo:listing", "env:NMEM_REPO_TOKEN present (provider=github)"),
    ("repo_search_code", "github", "repo:code_search", "env:NMEM_REPO_TOKEN present (provider=github)"),
)

# Nomination threshold — a normalized-reason cluster must span at least this many DISTINCT goals to be
# worth recording as a candidate (the real walls span hundreds; this excludes incidental noise). DISCOVERY
# only — never activates a wall (codex P2-7).
_MIN_NOMINATE_GOALS = 25
_MAX_NOMINATIONS = 40          # bound the per-cycle candidate upserts
_KEY_VERSION = 1

_counters = {"cycles": 0, "host_facts": 0, "nominations": 0, "dropped": 0, "errors": 0}


def counters() -> dict:
    return dict(_counters)


def observe_enabled() -> bool:
    """A0 runs only when armed. Explicit bool, fail-safe to False."""
    return bool(getattr(config.settings, "metacog_wall_observe", False))


@dataclass(frozen=True, slots=True)
class WallSnapshot:
    """A host-owned, SECRET-FREE credential/config fact (built by the host from the tool handlers' own
    config reader — NEVER carries the token). ``token_present`` is None when the host could not read the
    config → the derived walls become ``unknown`` (not "active"). ``tools_offered`` distinguishes "the tool
    is currently exposed" from "the credential is present" (public mode can offer token-less tools)."""
    provider: str
    token_present: bool | None          # None ⇒ unknown
    public_mode: bool = False
    api_scope: str = ""
    tools_offered: frozenset[str] | None = None
    issuer: str = ""
    observed_at: float | None = None     # epoch secs; host-supplied (no wall-clock read in this module)


async def ensure_schema(pool) -> None:
    """Create the registry table if absent (idempotent; mirrors migration 085 for self-heal)."""
    await pool.execute("""
        CREATE TABLE IF NOT EXISTS metacog_wall_registry (
            wall_id              BIGSERIAL PRIMARY KEY,
            owner_agent          TEXT NOT NULL DEFAULT '',
            source_kind          TEXT NOT NULL CHECK (source_kind IN ('host_fact','failure_cluster')),
            wall_key             TEXT NOT NULL,
            operation_key        TEXT,
            provider             TEXT NOT NULL DEFAULT '',
            resource_scope       TEXT NOT NULL DEFAULT '',
            condition_dependency TEXT NOT NULL DEFAULT '',
            state                TEXT NOT NULL CHECK (state IN ('active','candidate','unknown','resolved')),
            evidence             JSONB NOT NULL DEFAULT '{}'::jsonb,
            observed_text        TEXT NOT NULL DEFAULT '',
            distilled            BOOLEAN,
            provenance           JSONB NOT NULL DEFAULT '{}'::jsonb,
            confirmed_as_of      DOUBLE PRECISION,
            condition_generation BIGINT NOT NULL DEFAULT 0,
            principal_policy     TEXT NOT NULL DEFAULT '',
            override             JSONB,
            first_seen           DOUBLE PRECISION NOT NULL DEFAULT extract(epoch from now()),
            last_confirmed       DOUBLE PRECISION,
            key_version          INTEGER NOT NULL DEFAULT 1,
            policy_version       INTEGER NOT NULL DEFAULT 1,
            created_at           DOUBLE PRECISION NOT NULL DEFAULT extract(epoch from now()),
            updated_at           DOUBLE PRECISION NOT NULL DEFAULT extract(epoch from now()),
            UNIQUE (owner_agent, source_kind, wall_key, key_version)
        );
        CREATE INDEX IF NOT EXISTS idx_metacog_wall_owner_state
            ON metacog_wall_registry (owner_agent, state);
    """)


def _host_fact_state(snapshot: WallSnapshot | None) -> str:
    """active (condition holds — token absent) | resolved (cleared) | unknown (no observation)."""
    if snapshot is None or snapshot.token_present is None:
        return "unknown"
    return "resolved" if snapshot.token_present else "active"


async def seed_host_facts(conn, owner: str, snapshot: WallSnapshot | None) -> int:
    """Upsert the known token-gated walls from the host snapshot. An unavailable/mismatched-provider
    snapshot records them as ``unknown`` (never fabricates "active"). Returns rows upserted."""
    state = _host_fact_state(snapshot)
    n = 0
    for op_key, provider, scope, cond in _KNOWN_TOKEN_WALLS:
        # Provider mismatch → we cannot assert this GitHub-specific wall → unknown.
        row_state = state
        if snapshot is not None and snapshot.provider and snapshot.provider != provider:
            row_state = "unknown"
        offered = None
        if snapshot is not None and snapshot.tools_offered is not None:
            offered = op_key in snapshot.tools_offered
        evidence = {"token_present": (None if snapshot is None else snapshot.token_present),
                    "public_mode": (None if snapshot is None else snapshot.public_mode),
                    "tool_offered": offered, "issuer": (snapshot.issuer if snapshot else "")}
        await conn.execute("""
            INSERT INTO metacog_wall_registry
              (owner_agent, source_kind, wall_key, operation_key, provider, resource_scope,
               condition_dependency, state, evidence, provenance, confirmed_as_of, last_confirmed,
               key_version, updated_at)
            VALUES ($1,'host_fact',$2,$2,$3,$4,$5,$6,$7::jsonb,$8::jsonb,$9,$9,$10, extract(epoch from now()))
            ON CONFLICT (owner_agent, source_kind, wall_key, key_version) DO UPDATE SET
              state = EXCLUDED.state,
              provider = EXCLUDED.provider,
              resource_scope = EXCLUDED.resource_scope,
              condition_dependency = EXCLUDED.condition_dependency,
              evidence = EXCLUDED.evidence,
              confirmed_as_of = EXCLUDED.confirmed_as_of,
              last_confirmed = EXCLUDED.last_confirmed,
              updated_at = extract(epoch from now())
        """, owner, op_key, provider, scope, cond, row_state,
             _dumps(evidence), _dumps({"source": "host_snapshot", "issuer": snapshot.issuer if snapshot else ""}),
             (snapshot.observed_at if snapshot else None), _KEY_VERSION)
        n += 1
    return n


# The normalized-reason cluster key (§2): digits→N, bounded prefix. DISCOVERY ONLY — never an admission key.
_NOMINATE_SQL = """
    WITH n AS (
      SELECT goal_id,
             left(regexp_replace(lower(reason_failed), '[0-9]+', 'N', 'g'), 70) AS nreason,
             reason_failed, distilled, updated_at
      FROM symbol_failures
      WHERE agent_id = $1 AND reason_failed IS NOT NULL AND btrim(reason_failed) <> ''),
    g AS (
      SELECT nreason,
             count(DISTINCT goal_id) AS goals,
             (array_agg(reason_failed ORDER BY updated_at DESC))[1] AS sample_reason,
             bool_or(distilled) AS any_distilled,
             (array_agg(goal_id ORDER BY updated_at DESC))[1:5] AS sample_goals
      FROM n GROUP BY nreason)
    SELECT nreason, goals, sample_reason, any_distilled, sample_goals
    FROM g WHERE goals >= $2 ORDER BY goals DESC LIMIT $3
"""


def _nreason_hash(nreason: str) -> str:
    return hashlib.sha256(nreason.encode("utf-8", "replace")).hexdigest()[:24]


async def nominate_from_failures(conn, owner: str, *, min_goals: int = _MIN_NOMINATE_GOALS) -> int:
    """Upsert candidate walls from the failure-memory snapshot. operation_key stays NULL (no invented
    dependency); state is always 'candidate'; the raw sample reason + distilled flag + provenance are
    preserved. Returns rows upserted."""
    rows = await conn.fetch(_NOMINATE_SQL, owner, int(min_goals), _MAX_NOMINATIONS)
    n = 0
    for r in rows:
        wall_key = _nreason_hash(r["nreason"])
        provenance = {"source": "failure_cluster", "distinct_goals": int(r["goals"]),
                      "sample_goal_ids": [int(x) for x in (r["sample_goals"] or [])],
                      "normalized_reason": r["nreason"]}
        await conn.execute("""
            INSERT INTO metacog_wall_registry
              (owner_agent, source_kind, wall_key, operation_key, state, observed_text, distilled,
               evidence, provenance, confirmed_as_of, last_confirmed, key_version, updated_at)
            VALUES ($1,'failure_cluster',$2,NULL,'candidate',$3,$4,$5::jsonb,$6::jsonb,
                    extract(epoch from now()), extract(epoch from now()), $7, extract(epoch from now()))
            ON CONFLICT (owner_agent, source_kind, wall_key, key_version) DO UPDATE SET
              observed_text = EXCLUDED.observed_text,
              distilled = EXCLUDED.distilled,
              evidence = EXCLUDED.evidence,
              provenance = EXCLUDED.provenance,
              last_confirmed = EXCLUDED.last_confirmed,
              updated_at = extract(epoch from now())
        """, owner, wall_key, (r["sample_reason"] or "")[:2000], r["any_distilled"],
             _dumps({"distinct_goals": int(r["goals"])}), _dumps(provenance), _KEY_VERSION)
        n += 1
    return n


async def run_observe(producer_pool, owner: str, snapshot: WallSnapshot | None) -> dict:
    """One A0 observe cycle: seed host-fact walls + nominate failure-cluster candidates, on a DEDICATED
    bounded observer pool. Flag-gated, fail-open (any error → drop, never raises). Returns a counters dict.
    Does NOT read wall-clock / credentials in this module (snapshot.observed_at is host-supplied)."""
    if not observe_enabled():
        return {"skipped": "disabled"}
    if not (isinstance(owner, str) and owner):
        return {"skipped": "no_owner"}
    from nmem_sym import quest_obs_pool
    try:
        pool = await quest_obs_pool.get_observer_pool(producer_pool)
    except Exception as e:  # noqa: BLE001
        _counters["errors"] += 1
        log.debug("metacog_wall: observer pool unavailable (drop): %s", e)
        pool = None
    if pool is None:
        _counters["dropped"] += 1
        return {"skipped": "no_pool"}
    try:
        async with pool.acquire() as conn:
            await ensure_schema(conn)
            hf = await seed_host_facts(conn, owner, snapshot)
            nom = await nominate_from_failures(conn, owner)
        _counters["cycles"] += 1
        _counters["host_facts"] += hf
        _counters["nominations"] += nom
        return {"host_facts": hf, "nominations": nom}
    except Exception as e:  # noqa: BLE001 — observation must never perturb the agent
        _counters["errors"] += 1
        log.debug("metacog_wall: observe cycle failed (ignored): %s", e)
        return {"error": type(e).__name__}


def _dumps(obj) -> str:
    import json
    try:
        return json.dumps(obj, default=str)
    except Exception:  # noqa: BLE001
        return "{}"
