"""Conditional self-model (Slice D+) — quantified, metacognitive capability stats.

The graph self-model (self_model.py) derives qualitative self_capability / self_limitation
NODES from prediction accuracy. This adds the ACTION side: a per-capability quantified
record that answers a metacognitive question the node model can't — "do I have enough
experience here to trust myself, or should I test rather than assume?"

``self_capability_stats`` accrues one row per capability (coarsely, the ``action_type``),
updated incrementally as outcomes land. On read, ``assess_capability`` derives:
  - success_rate = successes / samples
  - confidence   = min(1, samples / CONFIDENT_N)   — how much to trust the rate
  - known        = samples >= KNOWN_MIN_SAMPLES     — enough experience to have an opinion
  - stance       = unfamiliar | strong | weak | mixed

so a proposer can act confidently where it's *known-strong*, change approach where it's
*known-weak*, and TEST rather than assume where it's *unfamiliar*.

Opt-in via ``NMEM_SYM_SELF_CAPABILITY`` (default off → no table, no update, byte-identical).
``best_strategy`` / ``failure_modes`` are optional, distilled later. Best-effort throughout.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from nmem_sym import config
from nmem_sym.viz_events import viz_emit

log = logging.getLogger(__name__)

_table_ready = False

# A capability is "known" once it has this many samples; confidence in its success-rate
# saturates at CONFIDENT_N. Strong/weak split the known rate.
KNOWN_MIN_SAMPLES = 5
CONFIDENT_N = 20
STRONG_RATE = 0.7
WEAK_RATE = 0.4

SELF_CAPABILITY_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS self_capability_stats (
    id                BIGSERIAL PRIMARY KEY,
    agent_id          TEXT NOT NULL DEFAULT '',
    capability        TEXT NOT NULL,               -- coarse self-assessment unit: the action_type
    success_count     INT NOT NULL DEFAULT 0,
    failure_count     INT NOT NULL DEFAULT 0,
    sample_size       INT NOT NULL DEFAULT 0,
    mean_task_success FLOAT NOT NULL DEFAULT 0.0,
    best_strategy     TEXT NOT NULL DEFAULT '',    -- distilled later (may be empty)
    failure_modes     TEXT NOT NULL DEFAULT '',    -- distilled later (may be empty)
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (agent_id, capability)
);
"""

_UPSERT_SQL = """
INSERT INTO self_capability_stats
    (agent_id, capability, success_count, failure_count, sample_size,
     mean_task_success, updated_at)
VALUES ($1, $2, $3, $4, 1, $5, NOW())
ON CONFLICT (agent_id, capability) DO UPDATE SET
    success_count = self_capability_stats.success_count + EXCLUDED.success_count,
    failure_count = self_capability_stats.failure_count + EXCLUDED.failure_count,
    mean_task_success = (
        (self_capability_stats.mean_task_success * self_capability_stats.sample_size
         + EXCLUDED.mean_task_success)
        / (self_capability_stats.sample_size + 1)
    ),
    sample_size = self_capability_stats.sample_size + 1,
    updated_at = NOW()
"""

_FETCH_COLS = ("agent_id, capability, success_count, failure_count, sample_size, "
               "mean_task_success, best_strategy, failure_modes")


@dataclass
class CapabilityStat:
    """A capability's accrued stats plus derived metacognitive assessment.

    ``venture``/``domain`` are populated only for scoped stats
    (self_capability_scoped); they stay '' for the coarse per-action stats."""
    capability: str
    success_count: int
    failure_count: int
    sample_size: int
    mean_task_success: float
    best_strategy: str = ""
    failure_modes: str = ""
    venture: str = ""
    domain: str = ""

    @property
    def success_rate(self) -> float:
        return self.success_count / self.sample_size if self.sample_size else 0.0

    @property
    def confidence(self) -> float:
        return min(1.0, self.sample_size / CONFIDENT_N)

    @property
    def known(self) -> bool:
        return self.sample_size >= KNOWN_MIN_SAMPLES

    @property
    def stance(self) -> str:
        """unfamiliar (too few samples) | strong | weak | mixed."""
        if not self.known:
            return "unfamiliar"
        if self.success_rate >= STRONG_RATE:
            return "strong"
        if self.success_rate <= WEAK_RATE:
            return "weak"
        return "mixed"


async def _ensure_table(pool) -> bool:
    global _table_ready
    if _table_ready:
        return True
    try:
        await pool.execute(SELF_CAPABILITY_TABLE_SQL)
        _table_ready = True
    except Exception as e:  # noqa: BLE001
        log.warning("self_capability_stats table ensure failed: %s", e)
        return False
    return True


def _row_to_stat(row) -> CapabilityStat:
    return CapabilityStat(
        capability=row["capability"],
        success_count=row["success_count"],
        failure_count=row["failure_count"],
        sample_size=row["sample_size"],
        mean_task_success=float(row["mean_task_success"]),
        best_strategy=row["best_strategy"] or "",
        failure_modes=row["failure_modes"] or "",
    )


async def record_capability_outcome(
    pool,
    *,
    capability: str,
    success: bool,
    task_success: float | None = None,
    agent_id: str = "",
) -> bool:
    """Fold one outcome into the capability's running stats (incremental — no episode
    sweep, so it never contends with consolidation's watermark). ``task_success`` defaults
    to 1.0/0.0 from ``success``. No-op (returns False) unless ``SELF_CAPABILITY_ENABLED``;
    best-effort — never raises into the outcome path."""
    if not getattr(config.settings, "self_capability_enabled", False):
        return False
    if not capability:
        return False
    if not await _ensure_table(pool):
        return False
    # A failed/errored attempt never raises mean_task_success, even if the caller reported
    # a positive diagnostic utility — mirror episodes.record_action_outcome's A2 rule.
    ts = (task_success if task_success is not None else 1.0) if success else 0.0
    try:
        await pool.execute(_UPSERT_SQL, agent_id, capability,
                           1 if success else 0, 0 if success else 1, float(ts))
        return True
    except Exception as e:  # noqa: BLE001
        log.debug("record_capability_outcome failed (non-fatal): %s", e)
        return False


async def assess_capability(pool, capability: str, *, agent_id: str = "") -> CapabilityStat | None:
    """Read one capability's stats (+ derived stance/confidence/known). Returns None if
    disabled, unknown, or on error. Best-effort."""
    if not getattr(config.settings, "self_capability_enabled", False):
        return None
    try:
        row = await pool.fetchrow(
            f"SELECT {_FETCH_COLS} FROM self_capability_stats "
            "WHERE agent_id = $1 AND capability = $2", agent_id, capability)
        stat = _row_to_stat(row) if row else None
        if stat is not None:
            await viz_emit("capability.assessed",
                           {"capability": capability, "verdict": getattr(stat, "stance", None)})
        return stat
    except Exception as e:  # noqa: BLE001
        log.debug("assess_capability failed (fail-open to None): %s", e)
        return None


async def format_capability_context(pool, *, agent_id: str = "", max_items: int = 6) -> str:
    """A compact metacognitive self-assessment block: KNOWN strengths/weaknesses (act on
    them) and the most-attempted UNFAMILIAR capabilities (test rather than assume). Returns
    '' if disabled, empty, or on error — additive context, never a blocker."""
    if not getattr(config.settings, "self_capability_enabled", False):
        return ""
    try:
        rows = await pool.fetch(
            f"SELECT {_FETCH_COLS} FROM self_capability_stats "
            "WHERE agent_id = $1 ORDER BY sample_size DESC LIMIT $2",
            agent_id, max_items)
    except Exception as e:  # noqa: BLE001
        log.debug("format_capability_context failed: %s", e)
        return ""
    stats = [_row_to_stat(r) for r in rows]
    if not stats:
        return ""
    strong = [s for s in stats if s.stance == "strong"]
    weak = [s for s in stats if s.stance == "weak"]
    unfamiliar = [s for s in stats if s.stance == "unfamiliar"]
    if not (strong or weak or unfamiliar):
        return ""
    lines = ["## Self-assessment (act confidently where strong; test where unfamiliar)"]
    for s in strong:
        lines.append(f"- ✅ strong at {s.capability}: {s.success_rate:.0%} over {s.sample_size}")
    for s in weak:
        lines.append(f"- ⚠️ weak at {s.capability}: {s.success_rate:.0%} over {s.sample_size} "
                     "— change approach or verify")
    for s in unfamiliar:
        lines.append(f"- ❓ unfamiliar with {s.capability}: only {s.sample_size} tries "
                     "— test rather than assume")
    return "\n".join(lines)


# ── Scoped competence (metacog step 1.5) ─────────────────────
# A venture+domain-scoped self-model: "strong on product-A architecture, barely touched
# client-X's codebase". Keyed (agent_id, venture, domain, capability) so a multi-venture
# agent tells its domains apart instead of averaging them into one useless global rate.
# A NEW table (a coarse (agent, capability) UNIQUE can't be widened in place — codex B2),
# and started fresh: the metacog path reads THIS, never backfilled from the coarse table.
# `capability` may be '' = a domain-level aggregate (the granularity the activation/host
# gate uses when it has no finer action_type). Lazy-created (no migration references it, so
# the 017-race footgun does not apply); opt-in via NMEM_SYM_METACOG_SCOPED_COMPETENCE.

_scoped_table_ready = False

SELF_CAPABILITY_SCOPED_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS self_capability_scoped (
    id                BIGSERIAL PRIMARY KEY,
    agent_id          TEXT NOT NULL DEFAULT '',
    venture           TEXT NOT NULL DEFAULT '',    -- tenant partition: tenant-A | tenant-B | client-X
    domain            TEXT NOT NULL DEFAULT '',    -- area within the venture: architecture | outreach | ...
    capability        TEXT NOT NULL DEFAULT '',    -- action_type; '' = domain-level aggregate
    success_count     INT NOT NULL DEFAULT 0,
    failure_count     INT NOT NULL DEFAULT 0,
    sample_size       INT NOT NULL DEFAULT 0,
    mean_task_success FLOAT NOT NULL DEFAULT 0.0,
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (agent_id, venture, domain, capability)
);
"""

_SCOPED_UPSERT_SQL = """
INSERT INTO self_capability_scoped
    (agent_id, venture, domain, capability, success_count, failure_count, sample_size,
     mean_task_success, updated_at)
VALUES ($1, $2, $3, $4, $5, $6, 1, $7, NOW())
ON CONFLICT (agent_id, venture, domain, capability) DO UPDATE SET
    success_count = self_capability_scoped.success_count + EXCLUDED.success_count,
    failure_count = self_capability_scoped.failure_count + EXCLUDED.failure_count,
    mean_task_success = (
        (self_capability_scoped.mean_task_success * self_capability_scoped.sample_size
         + EXCLUDED.mean_task_success)
        / (self_capability_scoped.sample_size + 1)
    ),
    sample_size = self_capability_scoped.sample_size + 1,
    updated_at = NOW()
"""

_SCOPED_FETCH_COLS = ("venture, domain, capability, success_count, failure_count, "
                      "sample_size, mean_task_success")


def _scoped_row_to_stat(row) -> CapabilityStat:
    return CapabilityStat(
        capability=row["capability"],
        success_count=row["success_count"],
        failure_count=row["failure_count"],
        sample_size=row["sample_size"],
        mean_task_success=float(row["mean_task_success"]),
        venture=row["venture"],
        domain=row["domain"],
    )


async def _ensure_scoped_table(pool) -> bool:
    global _scoped_table_ready
    if _scoped_table_ready:
        return True
    try:
        await pool.execute(SELF_CAPABILITY_SCOPED_TABLE_SQL)
        _scoped_table_ready = True
    except Exception as e:  # noqa: BLE001
        log.warning("self_capability_scoped table ensure failed: %s", e)
        return False
    return True


async def record_scoped_capability_outcome(
    pool,
    *,
    venture: str,
    domain: str,
    capability: str = "",
    success: bool,
    task_success: float | None = None,
    agent_id: str = "",
) -> bool:
    """Fold one outcome into the (agent, venture, domain, capability) scoped stats.
    No-op unless ``METACOG_SCOPED_COMPETENCE_ENABLED``; best-effort, never raises.

    Requires a venture AND a domain (the scope is meaningless without both); a bare
    ``capability`` records the domain-level aggregate (capability='')."""
    if not getattr(config.settings, "metacog_scoped_competence_enabled", False):
        return False
    if not (venture and domain):
        return False
    if not await _ensure_scoped_table(pool):
        return False
    ts = (task_success if task_success is not None else 1.0) if success else 0.0
    try:
        await pool.execute(_SCOPED_UPSERT_SQL, agent_id, venture, domain, capability,
                           1 if success else 0, 0 if success else 1, float(ts))
        return True
    except Exception as e:  # noqa: BLE001
        log.debug("record_scoped_capability_outcome failed (non-fatal): %s", e)
        return False


async def assess_scoped_capability(
    pool, *, venture: str, domain: str, capability: str = "", agent_id: str = "",
) -> CapabilityStat | None:
    """Read one scoped competence cell (+ derived stance/confidence/known). Returns None
    if disabled, unknown, or on error. Best-effort. `capability=''` reads the domain-level
    aggregate."""
    if not getattr(config.settings, "metacog_scoped_competence_enabled", False):
        return None
    if not (venture and domain):
        return None
    try:
        row = await pool.fetchrow(
            f"SELECT {_SCOPED_FETCH_COLS} FROM self_capability_scoped "
            "WHERE agent_id = $1 AND venture = $2 AND domain = $3 AND capability = $4",
            agent_id, venture, domain, capability)
        return _scoped_row_to_stat(row) if row else None
    except Exception as e:  # noqa: BLE001
        log.debug("assess_scoped_capability failed (fail-open to None): %s", e)
        return None
