"""Goal planning G2a — capability registry + actuator-bound planning.

docs/goal-planning-design.md §25/§26. PLANNING-ONLY: produce a plan that binds a goal's requirements
to LIVE registered host actuators and validate it deterministically (reject invented tools, DAG-check
dependencies, schema-check invocations), then move the goal `deferred`→`planned`. The
execution/dispatch protocol (G2b — leases, idempotency, verifier evidence, approval, advancement-from-
steps) is REBUILD-COUPLED and deliberately NOT here; a `planned` goal parks (excluded from impasse-aging
and abandon, §23.1) awaiting execution.

Honesty (codex §26): there is NO name-match fallback — binding requires the LLM planner (or an injected
planner in tests) to extract requirements and bind them; with no planner / no backend / no registered
actuators, a goal stays `deferred` (can't plan ⇒ defer, never a hallucinated plan and never a
self_limitation). A live actuator NAME is necessary but not sufficient: the step's invocation args are
schema-checked against the descriptor's `action_schema` (concrete authority/verification is G2b/host).
"""
from __future__ import annotations

import hashlib
import json
import logging
from typing import Awaitable, Callable

from . import config
from .viz_events import viz_emit, viz_llm, viz_record_usage, REGION_PREFRONTAL

log = logging.getLogger(__name__)


# ── Schema (idempotent; the library's CREATE-TABLE-IF-NOT-EXISTS pattern) ──

CAPABILITY_REGISTRY_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS capability_registry (
    id                BIGSERIAL PRIMARY KEY,
    agent_id          TEXT,
    name              TEXT NOT NULL,
    action_schema     JSONB NOT NULL DEFAULT '{}',
    authority         TEXT NOT NULL DEFAULT '',
    parameters        JSONB NOT NULL DEFAULT '{}',
    quota             JSONB NOT NULL DEFAULT '{}',
    approval_required  BOOLEAN NOT NULL DEFAULT FALSE,
    availability      TEXT NOT NULL DEFAULT 'available',
    outcome_verifier  TEXT NOT NULL DEFAULT '',
    catch_all         BOOLEAN NOT NULL DEFAULT FALSE,
    descriptor_hash   TEXT NOT NULL,
    registry_version  INTEGER NOT NULL DEFAULT 1,
    superseded_at     TIMESTAMP WITH TIME ZONE,
    created_at        TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
);
-- G2-integration (§30.2): catch_all marks a host-declared GENERIC actuator (e.g. a host's
-- knowledge sandbox) that a goal may be bound to as a single-step plan when the goal's source_type
-- is in parameters.accepts_source_types. Backfill for a pre-§30 table.
ALTER TABLE capability_registry ADD COLUMN IF NOT EXISTS catch_all BOOLEAN NOT NULL DEFAULT FALSE;
-- Reversibility: whether this actuator's effect can be UNDONE. Independent of `authority` (how far
-- it reaches) — a deploy with a rollback is wide but recoverable; one email is narrow and
-- permanent. Host-DECLARED, never inferred: asking the planner how reversible its own proposed
-- action is would be the model self-certifying its own safety (cf. the §26 "never trust the
-- planner" rule). Mirrors nmem_act.Reversibility; 'unknown' is the default and is treated as
-- IRREVERSIBLE by a gate configured to check it (an undeclared effect is exactly the one you
-- cannot promise to undo). Backfill for a pre-reversibility table.
ALTER TABLE capability_registry ADD COLUMN IF NOT EXISTS
    reversibility TEXT NOT NULL DEFAULT 'unknown';
-- Exactly one LIVE descriptor per (agent, actuator name) → supports resolve-current-by-name (§23.7).
-- COALESCE so an unscoped (NULL agent) registry still enforces uniqueness.
CREATE UNIQUE INDEX IF NOT EXISTS uq_capreg_live_name
    ON capability_registry (COALESCE(agent_id, ''), name) WHERE superseded_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_capreg_agent_live
    ON capability_registry (agent_id) WHERE superseded_at IS NULL;
"""

GOAL_PLANS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS goal_plans (
    id                  BIGSERIAL PRIMARY KEY,
    goal_id             BIGINT NOT NULL REFERENCES symbol_goals(id) ON DELETE CASCADE,
    agent_id            TEXT,
    state               TEXT NOT NULL DEFAULT 'draft',   -- draft|accepted|executing|done|failed|superseded
    registry_generation INTEGER NOT NULL DEFAULT 0,       -- registry state the plan was bound against (G2b supersession)
    created_at          TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    accepted_at         TIMESTAMP WITH TIME ZONE,
    superseded_at       TIMESTAMP WITH TIME ZONE
);
CREATE INDEX IF NOT EXISTS idx_goal_plans_goal ON goal_plans (goal_id, created_at DESC);
"""

GOAL_PLAN_STEPS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS goal_plan_steps (
    id             BIGSERIAL PRIMARY KEY,
    plan_id        BIGINT NOT NULL REFERENCES goal_plans(id) ON DELETE CASCADE,
    step_index     INTEGER NOT NULL,
    requirement    TEXT NOT NULL DEFAULT '',
    actuator       TEXT NOT NULL,
    invocation     JSONB NOT NULL DEFAULT '{}',          -- {args, expected_effect}
    capability_id  BIGINT REFERENCES capability_registry(id) ON DELETE SET NULL,
    expected_hash  TEXT NOT NULL DEFAULT '',             -- bound descriptor hash snapshot (§23.7)
    depends_on     INTEGER[] NOT NULL DEFAULT '{}',
    state          TEXT NOT NULL DEFAULT 'pending',      -- pending|ready|running|done|failed|blocked
    attempts       INTEGER NOT NULL DEFAULT 0,
    created_at     TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    updated_at     TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    UNIQUE (plan_id, step_index)
);
CREATE INDEX IF NOT EXISTS idx_plan_steps_plan ON goal_plan_steps (plan_id);
"""

# Semantic fields that define a descriptor's identity (canonical hash — codex §26 P3). A change to any
# of these supersedes the live row; cosmetic/timestamp fields are excluded.
_HASH_FIELDS = ("name", "action_schema", "authority", "parameters", "quota",
                "approval_required", "availability", "outcome_verifier", "catch_all",
                "reversibility")

# NOTE ON THE ONE-TIME CHURN THIS CAUSED (see _design/core-agent-drives-design.md §7.2).
# `descriptor_hash` hashes `{k: desc.get(k) for k in _HASH_FIELDS}`, so ADDING "reversibility"
# changed EVERY pre-existing descriptor's hash. On the first boot after that change each live row
# was superseded and re-inserted at registry_version+1. That is noisy but not harmful, and it was
# verified rather than assumed:
#   * resolve-current-by-name (§23.7) stays valid across a supersede+insert.
#   * `goal_plans.registry_generation` feeds `goals._feasibility_fingerprint` ("reg{gen}|caps{n}"),
#     so the bump INVALIDATES feasibility fingerprints and forces re-assessment — the desired
#     direction, not a regression.
#   * `goal_plan_steps.expected_hash` is WRITTEN here and read by NOTHING: G2b execution does not
#     exist yet, so no consumer could observe the stale snapshot. FORWARD OBLIGATION for whoever
#     builds G2b: every expected_hash written before this field existed predates it and must not be
#     trusted as a bind-time match.
# Adding a field here is never cosmetic. Weigh the same three points before doing it again.


async def ensure_tables(pool) -> None:
    """Create the G2a tables (idempotent). Additive — unused when goal_registry_enabled is off."""
    await pool.execute(CAPABILITY_REGISTRY_TABLE_SQL)
    await pool.execute(GOAL_PLANS_TABLE_SQL)
    await pool.execute(GOAL_PLAN_STEPS_TABLE_SQL)


_REVERSIBILITY_VALUES = frozenset({"reversible", "recoverable", "irreversible", "unknown"})


def _norm_reversibility(value) -> str:
    """Coerce a host-supplied reversibility to a known value. Anything unrecognised — absent, a
    typo, a new vocabulary this build does not know — becomes 'unknown', which a gate checking this
    axis treats as IRREVERSIBLE.

    The fallback direction is deliberate and must not be flipped: an unreadable declaration is the
    SAME epistemic state as no declaration, and defaulting it to 'reversible' would let a typo buy
    an actuator unattended permission to do something permanent."""
    if isinstance(value, str):
        v = value.strip().lower()
        if v in _REVERSIBILITY_VALUES:
            return v
    return "unknown"


def descriptor_hash(desc: dict) -> str:
    """Canonical content hash over the semantic fields only (stable across key order).

    `reversibility` is hashed in its NORMALIZED form — the same value `register_actuators` stores.
    Hashing the raw input instead would let identity diverge from what is on disk: two descriptors
    that store identically ('REVERSIBLE' and 'reversible', or two different typos that both fall
    back to 'unknown') would hash differently, and a host that alternated between them would
    supersede + re-insert the row on every boot for no semantic change."""
    payload = {k: desc.get(k) for k in _HASH_FIELDS}
    payload["reversibility"] = _norm_reversibility(payload.get("reversibility"))
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:32]


async def register_actuators(pool, agent_id: str | None, descriptors: list[dict]) -> dict:
    """Host → nmem-sym: upsert actuator descriptors (§16/§25.3). Immutable+versioned: an unchanged
    descriptor (same hash) is a no-op; a changed one supersedes the live row and inserts a new one at
    registry_version+1 (resolve-current-by-name stays valid, §23.7). Serialized per-agent with an
    advisory xact lock so concurrent multi-descriptor registration can't race the supersede+insert
    (codex §26 P2). Returns {registered, updated, unchanged}."""
    await ensure_tables(pool)
    stats = {"registered": 0, "updated": 0, "unchanged": 0}
    async with pool.acquire() as conn:
        async with conn.transaction():
            # Per-agent lock (hashtext is stable); NULL agent → '' bucket.
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext($1))", agent_id or "")
            for desc in descriptors:
                name = desc.get("name")
                if not name:
                    continue
                h = descriptor_hash(desc)
                live = await conn.fetchrow("""
                    SELECT id, descriptor_hash, registry_version FROM capability_registry
                    WHERE COALESCE(agent_id,'') = COALESCE($1,'') AND name = $2
                      AND superseded_at IS NULL
                """, agent_id, name)
                if live and live["descriptor_hash"] == h:
                    stats["unchanged"] += 1
                    continue
                next_ver = (live["registry_version"] + 1) if live else 1
                if live:
                    await conn.execute(
                        "UPDATE capability_registry SET superseded_at = NOW() WHERE id = $1",
                        live["id"])
                await conn.execute("""
                    INSERT INTO capability_registry
                        (agent_id, name, action_schema, authority, parameters, quota,
                         approval_required, availability, outcome_verifier, catch_all,
                         reversibility, descriptor_hash, registry_version)
                    VALUES ($1,$2,$3::jsonb,$4,$5::jsonb,$6::jsonb,$7,$8,$9,$10,$11,$12,$13)
                """, agent_id, name,
                    json.dumps(desc.get("action_schema") or {}),
                    desc.get("authority") or "",
                    json.dumps(desc.get("parameters") or {}),
                    json.dumps(desc.get("quota") or {}),
                    bool(desc.get("approval_required", False)),
                    desc.get("availability") or "available",
                    desc.get("outcome_verifier") or "",
                    bool(desc.get("catch_all", False)),
                    _norm_reversibility(desc.get("reversibility")),
                    h, next_ver)
                stats["updated" if live else "registered"] += 1
    return stats


async def registry_generation(pool, agent_id: str | None) -> int:
    """A per-agent registry 'generation' that changes on EVERY descriptor mutation. Using MAX(id)
    over ALL rows (incl superseded) for the agent — every register AND every supersede INSERTs a new
    (higher-id) row, so the value bumps on each change (codex: MAX(registry_version) would NOT move
    when a second actuator is newly added at v1 while another sits at v2 → deferred goals wouldn't
    re-assess). Folded into the feasibility fingerprint (§23.4) so a registry change re-opens deferred
    goals; snapshotted on a plan for G2b supersession checks."""
    try:
        return await pool.fetchval("""
            SELECT COALESCE(MAX(id), 0) FROM capability_registry
            WHERE COALESCE(agent_id,'') = COALESCE($1,'')
        """, agent_id) or 0
    except Exception:
        return 0


async def live_descriptors(pool, agent_id: str | None) -> list[dict]:
    """The LIVE (non-superseded) descriptors for this agent — what the planner may bind to."""
    try:
        rows = await pool.fetch("""
            SELECT id, name, action_schema, authority, parameters, quota,
                   approval_required, availability, outcome_verifier, catch_all,
                   reversibility, descriptor_hash
            FROM capability_registry
            WHERE COALESCE(agent_id,'') = COALESCE($1,'') AND superseded_at IS NULL
              AND availability = 'available'
            ORDER BY name
        """, agent_id)
    except Exception:
        return []
    out = []
    for r in rows:
        d = dict(r)
        for k in ("action_schema", "parameters", "quota"):
            if isinstance(d.get(k), str):
                try:
                    d[k] = json.loads(d[k])
                except Exception:
                    d[k] = {}
        out.append(d)
    return out


_JSON_TYPES = {
    "string": str, "integer": int, "number": (int, float), "boolean": bool,
    "array": list, "object": dict, "null": type(None),
}


def _check_value(val, schema: dict, loc: str) -> str | None:
    """Recursively check one value against a (sub)schema node. Covers type/enum/numeric-bounds/
    string-length, plus ARRAY `items` and nested OBJECT `properties`/`required`/`additionalProperties`
    (codex §26 P1 follow-up: a non-recursive check accepted `[1]` for items:string and skipped nested
    required). Dependency-free; unknown keywords are permissive (never a false reject)."""
    if not isinstance(schema, dict):
        return None
    loc = loc or "value"
    t = schema.get("type")
    if isinstance(t, str) and t in _JSON_TYPES:
        # bool is a subclass of int — don't let True satisfy integer/number.
        if t in ("integer", "number") and isinstance(val, bool):
            return f"{loc} must be {t}"
        if not isinstance(val, _JSON_TYPES[t]):
            return f"{loc} must be {t}"
    if "enum" in schema and val not in schema["enum"]:
        return f"{loc} not in enum {schema['enum']}"
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if "minimum" in schema and val < schema["minimum"]:
            return f"{loc} below minimum {schema['minimum']}"
        if "maximum" in schema and val > schema["maximum"]:
            return f"{loc} above maximum {schema['maximum']}"
    if isinstance(val, str):
        if "minLength" in schema and len(val) < schema["minLength"]:
            return f"{loc} shorter than minLength {schema['minLength']}"
        if "maxLength" in schema and len(val) > schema["maxLength"]:
            return f"{loc} longer than maxLength {schema['maxLength']}"
    if isinstance(val, list) and isinstance(schema.get("items"), dict):
        for i, item in enumerate(val):
            err = _check_value(item, schema["items"], f"{loc}[{i}]")
            if err:
                return err
    if isinstance(val, dict):
        props = schema.get("properties") or {}
        for rk in schema.get("required") or []:
            if rk not in val:
                return f"missing required arg {rk!r} in {loc}"
        if schema.get("additionalProperties") is False:
            extra = [k for k in val if k not in props]
            if extra:
                return f"unexpected arg(s) {extra} in {loc}"
        for k, sub in props.items():
            if k in val and isinstance(sub, dict):
                err = _check_value(val[k], sub, f"{loc}.{k}" if loc != "value" else k)
                if err:
                    return err
    return None


def _validate_args(args: dict, schema: dict) -> str | None:
    """Dependency-free structural check of an invocation against a descriptor's action_schema
    (codex §26 P1: `required`-only is insufficient — a host can't invoke a schema-violating call).
    Recurses into array items + nested objects. Returns the first violation message, or None if
    valid. Not a full JSON-Schema engine (no new dep); unknown/absent constraints are permissive."""
    if not isinstance(schema, dict):
        return None
    return _check_value(args, schema, "")


def validate_plan(steps: list[dict], by_name: dict[str, dict],
                  source_type: str | None = None) -> tuple[list[dict] | None, str]:
    """Deterministic post-LLM validation (codex §26: never trust the planner). Each step:
    {step_index, requirement, actuator, args, expected_effect, depends_on}. Rules:
      - actuator must resolve to a LIVE registry descriptor (reject invented tools);
      - args must satisfy the descriptor's action_schema 'required' list (schema-check the invocation);
      - step_index unique; depends_on reference only real, earlier-declared indices; DAG (no cycle).
    Returns (normalized_steps, "") with capability_id + expected_hash bound, or (None, reason)."""
    if not steps:
        return None, "empty plan"
    if len(steps) > config.settings.goal_plan_max_steps:
        return None, f"plan exceeds max steps ({len(steps)} > {config.settings.goal_plan_max_steps})"

    indices = [s.get("step_index") for s in steps]
    if len(set(indices)) != len(indices) or any(not isinstance(i, int) for i in indices):
        return None, "duplicate or non-integer step_index"
    index_set = set(indices)

    norm = []
    for s in steps:
        actuator = s.get("actuator")
        desc = by_name.get(actuator)
        if desc is None:
            return None, f"invented/unregistered actuator: {actuator!r}"
        # §30.3 (codex P1-2): a CATCH-ALL actuator may ONLY be bound to a goal whose source_type is in
        # its declared accepts_source_types — enforced HERE so the guarantee holds on the LLM path too
        # (the LLM could otherwise pick a catch-all knowledge actuator for a dispositional goal).
        if desc.get("catch_all"):
            accepts = ((desc.get("parameters") or {}).get("accepts_source_types")) or []
            if source_type not in accepts:
                return None, (f"catch-all actuator {actuator!r} not eligible for source_type "
                              f"{source_type!r} (accepts {accepts})")
        # T110 (§7.4 reversibility axis): a `planned` goal is pursued AUTONOMOUSLY (no execution-time
        # approval gate yet — T111), so a plan must not silently bind an actuator that REQUIRES APPROVAL
        # or is IRREVERSIBLE. Reject deterministically here (covers the LLM, catch-all, AND injected
        # planner paths — "never trust the planner") unless the operator has opted in. The goal then
        # defers, honestly unplanned, rather than being written `planned` with an ungated mutation.
        if not config.settings.goal_plan_allow_unsafe_actuators:
            if desc.get("approval_required"):
                return None, (f"step {s.get('step_index')} ({actuator}): actuator requires approval — "
                              "not autonomously plannable (goal_plan_allow_unsafe_actuators is off)")
            rev = _norm_reversibility(desc.get("reversibility"))
            if rev != "reversible":
                # Require a POSITIVE 'reversible': _norm_reversibility maps absent/typo/unknown to
                # 'unknown', whose contract is "treat as IRREVERSIBLE" (an unreadable declaration is the
                # same epistemic state as none — can't promise to undo). A step must EARN autonomy by a
                # positive reversible declaration, not default into it (§7.4 don't-act-under-uncertainty).
                return None, (f"step {s.get('step_index')} ({actuator}): reversibility is {rev!r}, not "
                              "'reversible' — not autonomously plannable (goal_plan_allow_unsafe_actuators is off)")
        args = s.get("args") or {}
        if not isinstance(args, dict):
            return None, f"step {s.get('step_index')}: args must be an object"
        # Schema-check the invocation against the descriptor's FULL action_schema (types/enum/bounds/
        # additionalProperties), not just required keys (§26 P1) — a schema-violating call the host
        # can't invoke must NOT be accepted as a plan.
        violation = _validate_args(args, desc.get("action_schema") or {})
        if violation:
            return None, f"step {s.get('step_index')} ({actuator}): {violation}"
        deps = s.get("depends_on") or []
        if not isinstance(deps, list) or any(d not in index_set for d in deps):
            return None, f"step {s.get('step_index')}: depends_on references unknown step(s)"
        if s.get("step_index") in deps:
            return None, f"step {s.get('step_index')}: self-dependency"
        norm.append({
            "step_index": s["step_index"],
            "requirement": (s.get("requirement") or "")[:300],
            "actuator": actuator,
            "invocation": {"args": args, "expected_effect": (s.get("expected_effect") or "")[:300]},
            "capability_id": desc["id"],
            "expected_hash": desc["descriptor_hash"],
            "depends_on": [int(d) for d in deps],
        })

    # Cycle check over depends_on (Kahn's algorithm on the declared indices).
    incoming = {s["step_index"]: set(s["depends_on"]) for s in norm}
    ready = [i for i, deps in incoming.items() if not deps]
    seen = 0
    while ready:
        n = ready.pop()
        seen += 1
        for i, deps in incoming.items():
            if n in deps:
                deps.discard(n)
                if not deps:
                    ready.append(i)
    if seen != len(norm):
        return None, "dependency cycle"

    return sorted(norm, key=lambda s: s["step_index"]), ""


def _planner_safety_clause(allow_unsafe: bool) -> str:
    """T110: the LLM-prompt half of the safety gate. When autonomous unsafe actuators are NOT allowed
    (default), instruct the planner to avoid approval-required / non-'reversible' actuators so it doesn't
    waste a round-trip on a plan validate_plan will reject. When the operator has opted in, drop the
    restriction so the LLM path can actually bind them (else those goals would stay deferred despite the
    override). The deterministic validate_plan gate is the real guarantee either way."""
    if allow_unsafe:
        return ""
    return (" Do NOT bind an actuator whose approval_required is true or whose reversibility is not "
            "'reversible' — these run autonomously and such steps are rejected; if the goal can only be "
            "achieved with one of those, return an EMPTY steps list.")


async def plan_goal_llm(backends: list[str], model: str, objective: str,
                        descriptors: list[dict], *, max_steps: int,
                        timeout_s: float = 12.0, lesson: dict | None = None) -> list[dict] | None:
    """Ask the LLM to extract the goal's requirements and bind each to a registered actuator, as an
    ordered step list. Reuses the _enrich_goal_objective httpx + response_format pattern
    (response_format is the only enforcing path; guided_json is a no-op). Returns raw steps (validated
    by validate_plan) or None on no-backend / bad reply / error — never raises into the lifecycle.

    T036: ``lesson`` carries the post-mortem of a PRIOR failed attempt at this goal
    (``preventative_rule`` / ``recovery_action``, stashed in source_ref.postmortem by the
    wrong-strategy remedy). When present it is injected into the prompt so the re-plan actually
    avoids the strategy that failed — otherwise the planner re-derives the same failed plan and the
    remedy loop never converges."""
    import httpx
    if not backends:
        return None
    catalogue = [{
        "name": d["name"],
        "action_schema": d.get("action_schema") or {},
        "authority": d.get("authority") or "",
        # T110: surface the safety axes so the planner can avoid binding them (the deterministic
        # validate_plan gate is the real guarantee, but exposing them saves a rejected round-trip).
        "approval_required": bool(d.get("approval_required", False)),
        "reversibility": _norm_reversibility(d.get("reversibility")),
    } for d in descriptors]
    system = (
        "You are a planner. Given a GOAL and a CATALOGUE of the actuators the agent actually has, "
        "produce the MINIMAL ordered plan of steps that achieves the goal using ONLY those actuators. "
        "Bind every step to one actuator by its exact name and provide its args (satisfying that "
        "actuator's action_schema)."
        + _planner_safety_clause(config.settings.goal_plan_allow_unsafe_actuators)
        + " If the goal cannot be achieved with the available actuators, return an EMPTY steps list — "
        "never invent an actuator. No preamble.")
    lesson_block = ""
    prevent = (lesson or {}).get("preventative_rule") or ""
    recover = (lesson or {}).get("recovery_action") or ""
    if prevent or recover:
        lesson_block = (
            "\n\nA PRIOR ATTEMPT AT THIS GOAL FAILED. Do NOT repeat the failed strategy:\n"
            + (f"- Avoid: {prevent}\n" if prevent else "")
            + (f"- Prefer: {recover}\n" if recover else ""))
    user = (
        f"GOAL: {objective}\n\nCATALOGUE (the ONLY actuators you may use):\n"
        f"{json.dumps(catalogue, indent=2)}"
        f"{lesson_block}\n\n"
        f"Return up to {max_steps} steps. Each step: step_index (int, from 0), requirement (what it "
        "satisfies), actuator (exact name from the catalogue), args (object), expected_effect "
        "(string), depends_on (list of earlier step_index it needs).")
    schema = {
        "type": "object",
        "properties": {"steps": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "step_index": {"type": "integer"},
                "requirement": {"type": "string"},
                "actuator": {"type": "string"},
                "args": {"type": "object"},
                "expected_effect": {"type": "string"},
                "depends_on": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["step_index", "actuator", "args"],
        }}},
        "required": ["steps"],
    }
    try:
        async with httpx.AsyncClient() as client:
            async with viz_llm("planning", REGION_PREFRONTAL, model=model):
                resp = await client.post(
                    f"{backends[0]}/chat/completions",
                    json={"model": model,
                          "messages": [{"role": "system", "content": system},
                                       {"role": "user", "content": user}],
                          "response_format": {"type": "json_schema",
                                              "json_schema": {"name": "plan", "schema": schema}},
                          "temperature": 0.2, "max_tokens": 1200},
                    timeout=timeout_s)
                resp.raise_for_status()
                await viz_record_usage(resp.json().get("usage"), model=model)
        content = resp.json()["choices"][0]["message"]["content"]
        data = json.loads(content)
        steps = data.get("steps")
        return steps if isinstance(steps, list) else None
    except Exception as e:  # noqa: BLE001
        log.debug("plan_goal_llm failed (→ no plan): %s", e)
        return None


def _catch_all_plan(objective: str, source_type: str | None,
                    descriptors: list[dict]) -> list[dict] | None:
    """G2-integration (§30.3): deterministic single-step plan for a host-declared CATCH-ALL actuator
    (e.g. a host's knowledge sandbox). Binds the goal as one step ONLY when the goal's `source_type`
    is in the descriptor's `parameters.accepts_source_types` — a host-declared ELIGIBILITY contract, so
    a knowledge sandbox is never bound to a dispositional goal it can't honestly achieve (codex P1-4).
    No LLM. Returns raw steps or None (→ fall through to the LLM planner / defer)."""
    if not source_type:
        return None
    for d in descriptors:
        if not d.get("catch_all"):
            continue
        accepts = ((d.get("parameters") or {}).get("accepts_source_types")) or []
        if source_type in accepts:
            return [{"step_index": 0, "actuator": d["name"],
                     "args": {"objective": objective},
                     "requirement": objective[:200],
                     "expected_effect": "knowledge found / honestly reported unverifiable",
                     "depends_on": []}]
    return None


async def try_plan_goal(pool, graph, goal_id: int, objective: str, owner_agent: str | None,
                        *, source_type: str | None = None,
                        planner: Callable[[str, list], Awaitable[list | None]] | None = None
                        ) -> tuple[bool, list[dict]]:
    """Attempt to PLAN one goal against the live registry. Returns (planned, requirements).
    `planned=True` means a validated plan was written (goal_plans + goal_plan_steps) and the goal moved
    to plan_state='planned', atomically — ONLY from an UNCLAIMED status (never a goal the drive loop is
    pursuing, §30.1). `planned=False` → caller defers (G1). Planner precedence: a deterministic catch-all
    bind (§30.3, eligibility-gated by source_type) → an injected `planner` (tests) → the LLM planner
    (iff goal_planner_llm_enabled + backend). Never raises into the lifecycle."""
    if not config.settings.goal_registry_enabled:
        return False, []
    try:
        descriptors = await live_descriptors(pool, owner_agent)
        if not descriptors:
            return False, []  # no actuators → can't plan → defer (honest)

        # T036: read the wrong-strategy remedy's stashed lesson (source_ref.postmortem) so a RE-plan
        # avoids the strategy that just failed. Best-effort — a missing/malformed ref plans as before.
        lesson = None
        try:
            sref = await pool.fetchval(
                "SELECT source_ref->'postmortem' FROM symbol_goals WHERE id = $1", goal_id)
            if sref:
                pm = json.loads(sref) if isinstance(sref, str) else sref
                if pm and (pm.get("preventative_rule") or pm.get("recovery_action")):
                    lesson = pm
        except Exception as e:  # noqa: BLE001 — lesson is additive; never block planning
            log.debug("try_plan_goal: lesson read failed (planning without it): %s", e)

        # §30.3: deterministic catch-all first (eligibility-gated); then injected/LLM planner.
        raw_steps = _catch_all_plan(objective, source_type, descriptors)
        if not raw_steps:
            if planner is not None:
                raw_steps = await planner(objective, descriptors)
            elif config.settings.goal_planner_llm_enabled:
                backends = (getattr(graph, "vllm_backends", None) or config.settings.vllm_backends)
                model = (getattr(graph, "vllm_model", None) or config.settings.vllm_model)
                if backends:
                    raw_steps = await plan_goal_llm(
                        backends, model, objective, descriptors,
                        max_steps=config.settings.goal_plan_max_steps, lesson=lesson)
        if not raw_steps:
            return False, []

        by_name = {d["name"]: d for d in descriptors}
        valid, reason = validate_plan(raw_steps, by_name, source_type=source_type)
        if valid is None:
            log.info("Goal #%s plan rejected (→ defer): %s", goal_id, reason)
            return False, []

        requirements = [{
            "requirement_id": f"s{s['step_index']}",
            "text": s["requirement"] or s["invocation"].get("expected_effect", ""),
            "bucket": "exists",
            "basis": "registry",
            "capability_ref": s["actuator"],
            "method": None,
        } for s in valid]

        async with pool.acquire() as conn:
            async with conn.transaction():
                gen = await registry_generation(conn, owner_agent)
                # Only transition a goal that is still un-planned AND in an OPEN/ACTIONABLE status
                # (§30.1): requiring status IN (pending,active,decomposed) excludes BOTH a claimed
                # goal (status='pursuing', the drive-loop race) AND a terminal goal
                # (achieved/failed/abandoned) that another path resolved between selection and here —
                # planning a terminal row would corrupt it with a 'planned' state + accepted plan.
                moved = await conn.fetchval("""
                    UPDATE symbol_goals SET plan_state = 'planned', updated_at = NOW()
                    WHERE id = $1 AND status IN ('pending','active','decomposed')
                      AND plan_state IN ('none','assessing','feasible','deferred')
                    RETURNING id
                """, goal_id)
                if moved is None:
                    return False, []  # raced/claimed/terminal — txn rolls back with nothing written
                plan_id = await conn.fetchval("""
                    INSERT INTO goal_plans (goal_id, agent_id, state, registry_generation, accepted_at)
                    VALUES ($1, $2, 'accepted', $3, NOW()) RETURNING id
                """, goal_id, owner_agent, gen)
                for s in valid:
                    await conn.execute("""
                        INSERT INTO goal_plan_steps
                            (plan_id, step_index, requirement, actuator, invocation, capability_id,
                             expected_hash, depends_on)
                        VALUES ($1,$2,$3,$4,$5::jsonb,$6,$7,$8)
                    """, plan_id, s["step_index"], s["requirement"], s["actuator"],
                        json.dumps(s["invocation"]), s["capability_id"], s["expected_hash"],
                        s["depends_on"])
        log.info("Goal #%s PLANNED: %d steps bound to registered actuators", goal_id, len(valid))
        await viz_emit("planning.goal_planned", {"goal_id": goal_id, "steps": len(valid)})
        return True, requirements
    except Exception as e:  # noqa: BLE001
        log.warning("try_plan_goal failed for #%s (→ defer): %s", goal_id, e, exc_info=True)
        return False, []
