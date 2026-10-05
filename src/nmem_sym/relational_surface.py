"""The relational surface layer (Step 3, design §14) — making the relational self
causal.

The consolidator (Step 2) writes durable relationship *beliefs* to
``symbol_relational_edges`` but they are quarantined — they do not touch cognition.
This module reads the grounded beliefs into a **stance** ("what my cognition is
organised around") and turns it into a structured **RelationalDirective** — a
bounded attention/orientation nudge — that an actuator can consume.

Discipline (mirrors the metacog controller, §8):
- The directive is **structured, consumed by an actuator, NEVER narrated** (a signal
  that is both narrated and gated is uninterpretable in eval — the info-gain
  confound). The prose/narrative path is separate (slice 2).
- **Canary → active.** ``relational_surfacing_mode`` = off | canary | active. Canary
  computes + logs the would-boost and applies NOTHING; active is promoted only on
  eval evidence.
- **Circularity guard baked in (§14.4).** Engagement→attention is self-reinforcing,
  so the boost is weighted by *outcome valence* (only relationships that PAY OFF
  boost attention — a fraught one does not) and hard-bounded. The novelty budget is
  preserved by the actuator, not overridden here.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

from nmem_sym import config

log = logging.getLogger(__name__)


def mode() -> str:
    """'off' | 'canary' | 'active' — off unless the surface layer is enabled."""
    if not getattr(config.settings, "relational_surfacing_enabled", False):
        return "off"
    m = str(getattr(config.settings, "relational_surfacing_mode", "canary")).strip().lower()
    return m if m in ("off", "canary", "active") else "canary"


@dataclass(frozen=True)
class StanceItem:
    counterpart_ref: str
    node_id: int | None
    label: str
    relation: str
    strength: float
    valence: float


@dataclass(frozen=True)
class RelationalDirective:
    """What the relational self would have cognition attend to — structured, audited,
    NEVER rendered to prose. ``attention_boost`` maps a counterpart node id to a
    bounded, valence-weighted priority boost; ``oriented_around`` is the stance for
    provenance/eval."""
    oriented_around: tuple[StanceItem, ...] = ()
    attention_boost: dict = field(default_factory=dict)   # node_id -> boost in [0, max_boost]
    input_state: str = "ok"                               # ok | missing | disabled | error
    provenance: dict = field(default_factory=dict)        # eval/audit only


def _clamp01(x: float) -> float:
    """Finite-safe clamp to [0,1]; NaN/inf → 0 (fails closed — codex surface #3)."""
    if not math.isfinite(x):
        return 0.0
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def _boost_for(strength: float, valence: float, max_boost: float) -> float:
    """Bounded, valence-weighted attention boost (§14.4 circularity guard):
    boost ∝ strength × max(0, valence) — only relationships that pay off pull
    attention; a fraught (negative-valence) relationship gets no boost. Nonfinite or
    negative inputs (incl. a bad cap) fail closed to 0."""
    mb = max_boost if (math.isfinite(max_boost) and max_boost > 0.0) else 0.0
    return _clamp01(strength) * _clamp01(valence) * mb


def compute_directive(stance: list[StanceItem], *, max_boost: float | None = None) -> RelationalDirective:
    """Pure: stance → directive. Empty stance → a neutral directive (no boosts)."""
    mb = config.settings.relational_surface_max_boost if max_boost is None else max_boost
    mb = mb if (math.isfinite(mb) and mb > 0.0) else 0.0
    boosts: dict = {}
    for it in stance:
        if it.node_id is None:
            continue
        b = _boost_for(it.strength, it.valence, mb)
        if b <= 0.0:
            continue
        b = min(mb, round(b, 4))                        # clamp AFTER rounding (codex #3)
        if b <= 0.0:
            continue
        # Deterministic dedup: strongest boost wins for a repeated node id (codex #7).
        prev = boosts.get(it.node_id)
        if prev is None or b > prev:
            boosts[it.node_id] = b
    prov = {
        "n_grounded": len(stance),
        "top": [(it.label or it.counterpart_ref, round(_clamp01(it.strength), 3),
                 round(max(-1.0, min(1.0, it.valence)) if math.isfinite(it.valence) else 0.0, 3))
                for it in stance[:5]],
    }
    return RelationalDirective(
        oriented_around=tuple(stance), attention_boost=boosts,
        input_state="ok" if stance else "missing", provenance=prov,
    )


# ─────────────────────────────────────────────────────────────────────────────
# The active actuator (design §14.4) — novelty-QUOTA attention selection.
#
# The eval proved that applying the situated boost as a plain re-rank of the attended
# set (priority = base + boost) erodes the novelty budget REGARDLESS of boost size:
# a reference deployment's salience is saturated (73% of activated nodes at ≥0.99), so any positive
# boost tie-breaks against equally-scored novel nodes and evicts them (displacement
# plateaus ~0.33, never passing the gate). Shrinking the boost cannot fix it.
#
# The fix is structural, not magnitudinal: RESERVE a quota of the attended slots for
# the competitive novel/under-explored nodes — the ones that WOULD be attended without
# the boost — so the relationship boost can only compete for the remaining slots. This
# bounds novel displacement by construction (≤ attended_novel − quota), independent of
# the base ranking signal, which is why the eval (base = salience) validates the live
# actuator (base = activation) equally.
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class AttendCandidate:
    node_id: int
    base: float          # the base priority (salience live / activation) BEFORE the boost
    novel: bool          # under-explored this turn (host marks it — e.g. low activation_count)


def select_attended(
    candidates: list[AttendCandidate], boosts: dict, *, k: int, novelty_quota: int,
) -> set:
    """The active actuator: choose the attended node-id set of size ≤k from ``candidates``,
    applying the relationship ``boosts`` (node_id → additive boost) WITHOUT letting them
    evict the competitive novel nodes beyond ``novelty_quota``.

    Mechanism (novelty budget preserved by construction):
      1. RESERVE up to ``novelty_quota`` slots for the novel nodes that would already be
         attended without the boost (top by base among {novel ∩ baseline top-k}) — the
         boost cannot touch these.
      2. Fill the remaining k−reserved slots by (base + boost), promoting the situated
         relationships. Deterministic tie-break on id.

    So novel displacement ≤ max(0, attended_novel − quota) on EVERY turn. quota=0 → pure
    boost re-rank (the unsafe ablation the eval fails)."""
    if k <= 0 or not candidates:
        return set()
    k = min(k, len(candidates))
    quota = max(0, min(int(novelty_quota), k))
    base = {c.node_id: c.base for c in candidates}
    baseline_top = _top_k_by(base, k)                       # what's attended WITHOUT the boost
    # competitive novelty = novel nodes the boost would otherwise displace
    protected = sorted(
        (c for c in candidates if c.novel and c.node_id in baseline_top),
        key=lambda c: (-c.base, c.node_id),
    )
    reserved = {c.node_id for c in protected[:quota]}
    rest = sorted(
        (c for c in candidates if c.node_id not in reserved),
        key=lambda c: (-(c.base + float(boosts.get(c.node_id, 0.0))), c.node_id),
    )
    return reserved | {c.node_id for c in rest[: k - len(reserved)]}


def _top_k_by(scored: dict, k: int) -> set:
    """Ids of the k highest scores (desc score, asc id tie-break)."""
    if k <= 0 or not scored:
        return set()
    return {nid for nid, _ in sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))[:k]}


def attend_params() -> tuple[int, int]:
    """(attend_k, novelty_quota) from config, with safe fallbacks."""
    k = int(getattr(config.settings, "relational_surface_attend_k", 12) or 12)
    quota = int(getattr(config.settings, "relational_surface_novelty_quota", 4) or 0)
    return k, quota


async def _read_stance_or_raise(pool, owner_agent: str, lim: int) -> list[StanceItem]:
    """Fetch the grounded stance; RAISES on a real read error so callers can tell an
    error apart from genuinely-no-relationships (codex surface #5)."""
    from nmem_sym.relational_consolidator import _ensure_table, strength_of, valence_of
    if not await _ensure_table(pool):
        raise RuntimeError("relational edges table not ready")
    rows = await pool.fetch(
        """
        -- `label` for DISPLAY, normalized only as a fallback. Self-model nodes
        -- key on a structural identity now, and a grounded conflict can carry a
        -- self node as its counterpart, so reading the normalized column here
        -- would surface "self:coverage:entity" to a person. A review found this
        -- after I claimed bridge.py was the only such reader; it was not.
        SELECT re.counterpart_ref, re.counterpart_node_id, re.counterpart_type,
               re.relation, re.evidence_mass, re.sum_weighted_valence,
               COALESCE(n.label, n.normalized_label) AS label, re.metadata->>'name' AS meta_name
        FROM symbol_relational_edges re
        LEFT JOIN symbol_nodes n ON n.id = re.counterpart_node_id
        WHERE re.owner_agent = $1 AND re.status = 'grounded' AND re.valid_until IS NULL
        ORDER BY re.evidence_mass DESC, re.counterpart_ref
        LIMIT $2
        """,
        owner_agent, lim,
    )
    return [
        StanceItem(
            counterpart_ref=r["counterpart_ref"], node_id=r["counterpart_node_id"],
            label=_role_label(r["counterpart_ref"], r["label"], r["meta_name"]),
            relation=r["relation"],
            strength=strength_of(r["evidence_mass"]),
            valence=valence_of(r["sum_weighted_valence"], r["evidence_mass"]),
        )
        for r in rows
    ]


async def read_stance(pool, *, owner_agent: str, limit: int | None = None) -> list[StanceItem]:
    """The grounded relational stance for an owner — top relationships by strength,
    strongest first (deterministic tie-break on ref). Grounded-only. Fail-open → []."""
    if mode() == "off":
        return []
    lim = int(limit if limit is not None else config.settings.relational_surface_top_n)
    try:
        return await _read_stance_or_raise(pool, owner_agent, lim)
    except Exception:  # noqa: BLE001
        log.debug("read_stance failed (non-fatal)", exc_info=True)
        return []


async def directive_for(pool, *, owner_agent: str) -> RelationalDirective:
    """Read the (global) stance and compute the directive. A read ERROR →
    input_state='error'; a successful read of nothing → 'missing' (kept distinct —
    codex surface #5).

    This is the AMBIENT directive ("what I'm oriented around overall") — used for the
    drive-tick calibration canary. The situated path below is what the ACTIVE apply
    path must use (§14.8): never inject the whole self."""
    if mode() == "off":
        return RelationalDirective(input_state="disabled")
    lim = int(config.settings.relational_surface_top_n)
    try:
        stance = await _read_stance_or_raise(pool, owner_agent, lim)
    except Exception:  # noqa: BLE001
        log.debug("directive_for read failed (non-fatal)", exc_info=True)
        return RelationalDirective(input_state="error")
    return compute_directive(stance)


# ─────────────────────────────────────────────────────────────────────────────
# Per-counterpart deference read (Phase 6-B) — the standing-authority lookup.
#
# The surface above answers "what is my cognition oriented around?" (a ranked stance).
# This answers a narrower, per-turn question the obligation gate needs: "how much do I
# defer to THIS specific counterpart?" — so an ask from an authority the agent has
# grounded self_defers_to evidence for can land as a HIGHER-authority obligation than a
# stranger's (nmem chat-style Phase 6-B). It is a direct, addressed read (not the
# activation-projected stance): the requester is definitionally present — they just asked.
#
# Discipline mirrors the stance reads: GROUNDED-only (a speculative bond confers no
# standing), valence is reported so the consumer can refuse to lift on a FRAUGHT bond
# (§14.4 — you don't grant more authority to someone whose judgement you keep blocking),
# and it is fail-open → a stranger, NEVER an exception into the gate.
# ─────────────────────────────────────────────────────────────────────────────

_DEFERENCE_RELATION = "self_defers_to"


@dataclass(frozen=True)
class Deference:
    """The agent's grounded standing deference toward one counterpart. ``strength`` ∈ [0,1]
    (saturating in evidence mass), ``valence`` ∈ [-1,1] (the warmth of the bond), ``grounded``
    is False for a stranger / ungrounded / read-error (the fail-open default). ``counterpart_ref``
    is the ref that actually matched, for provenance."""
    strength: float
    valence: float
    grounded: bool
    counterpart_ref: str


_NO_DEFERENCE = Deference(strength=0.0, valence=0.0, grounded=False, counterpart_ref="")


async def deference_for(pool, *, owner_agent: str, counterpart_refs) -> Deference:
    """The strongest GROUNDED ``self_defers_to`` edge the agent holds toward any of
    ``counterpart_refs`` (a person may be addressable under several refs — see the Phase 6-A
    person-alias convergence; Phase 6-B passes the single ``authority:{id}`` ref). Grounded-only
    and finite-safe. Absent / ungrounded / read error → ``_NO_DEFERENCE`` (a stranger), never
    raises — the obligation gate must degrade to the stranger default, not fail the turn."""
    refs = [str(r) for r in (counterpart_refs or []) if r]
    if not refs:
        return _NO_DEFERENCE
    try:
        from nmem_sym.relational_consolidator import _ensure_table, strength_of, valence_of
        if not await _ensure_table(pool):
            return _NO_DEFERENCE
        rows = await pool.fetch(
            """
            SELECT re.counterpart_ref, re.evidence_mass, re.sum_weighted_valence
            FROM symbol_relational_edges re
            WHERE re.owner_agent = $1 AND re.relation = $2
              AND re.status = 'grounded' AND re.valid_until IS NULL
              AND re.counterpart_ref = ANY($3::text[])
            ORDER BY re.evidence_mass DESC, re.counterpart_ref
            LIMIT 1
            """,
            owner_agent, _DEFERENCE_RELATION, refs,
        )
    except Exception:  # noqa: BLE001
        log.debug("deference_for failed (non-fatal)", exc_info=True)
        return _NO_DEFERENCE
    if not rows:
        return _NO_DEFERENCE
    r = rows[0]
    # Validate the RAW evidence before deriving: strength_of/valence_of clamp their inputs, so a
    # non-finite stored value (NaN mass/swv) would otherwise pass through as max warm deference
    # instead of the stranger default (codex P2). Check the raw fields, then derive.
    mass, swv = r["evidence_mass"], r["sum_weighted_valence"]
    if not (isinstance(mass, (int, float)) and isinstance(swv, (int, float))
            and math.isfinite(mass) and math.isfinite(swv)):
        return _NO_DEFERENCE
    s = strength_of(mass)
    v = valence_of(swv, mass)
    return Deference(strength=s, valence=v, grounded=True, counterpart_ref=r["counterpart_ref"])


async def deference_with_aliases(pool, *, owner_agent: str, ref: str) -> Deference:
    """The deference toward ``ref``, UNIONED over its person-aliases (Phase 6-A convergence): look
    for a grounded ``self_defers_to`` edge under ``authority:{ref}`` OR ``authority:{alias}`` for
    every id ``ref`` is aliased to — so standing accrued under a declared name is found when the
    person is later addressed by a voice-resolved ``person:{id}`` (and vice-versa). Colocated with
    the read (not the caller) so any consumer converges identically. Fail-open → stranger."""
    who = str(ref or "").strip()
    if not who:
        return _NO_DEFERENCE
    refs = [f"authority:{who}"]
    try:
        from nmem_sym.person_alias import aliases_of
        for a in await aliases_of(pool, owner_agent=owner_agent, ref=who):
            candidate = f"authority:{a}"
            if candidate not in refs:
                refs.append(candidate)
    except Exception:  # noqa: BLE001 — alias expansion is best-effort; fall back to the literal ref
        log.debug("deference_with_aliases: alias expansion failed (non-fatal)", exc_info=True)
    return await deference_for(pool, owner_agent=owner_agent, counterpart_refs=refs)


# ─────────────────────────────────────────────────────────────────────────────
# Situated surfacing (design §14.8) — the relational self is CONTEXT-CONDITIONED.
#
# You do not carry your whole relational self into every moment: you relate to your
# child differently than to a colleague, because the *situation* selects which
# relationships are live. The current activation IS that situation — the nodes that
# lit up for this turn are "what is present" — so the situated stance is simply the
# grounded relationships whose counterpart is among the activated nodes. This is the
# projection of the relational self onto the here-and-now, and it is what any ACTIVE
# apply path must consume (never the global stance).
# ─────────────────────────────────────────────────────────────────────────────


async def _read_situated_stance_or_raise(
    pool, owner_agent: str, active_node_ids: list[int], lim: int,
) -> list[StanceItem]:
    """Grounded relationships whose counterpart node is among the currently-activated
    nodes, strongest first. RAISES on a real read error (so 'error' stays distinct
    from 'no live relationship here'). Empty situation → [] without a query."""
    if not active_node_ids:
        return []
    from nmem_sym.relational_consolidator import _ensure_table, strength_of, valence_of
    if not await _ensure_table(pool):
        raise RuntimeError("relational edges table not ready")
    rows = await pool.fetch(
        """
        SELECT re.counterpart_ref, re.counterpart_node_id, re.counterpart_type,
               re.relation, re.evidence_mass, re.sum_weighted_valence,
               COALESCE(n.label, n.normalized_label) AS label, re.metadata->>'name' AS meta_name
        FROM symbol_relational_edges re
        LEFT JOIN symbol_nodes n ON n.id = re.counterpart_node_id
        WHERE re.owner_agent = $1 AND re.status = 'grounded' AND re.valid_until IS NULL
          AND re.counterpart_node_id = ANY($2::bigint[])
        ORDER BY re.evidence_mass DESC, re.counterpart_ref
        LIMIT $3
        """,
        owner_agent, [int(n) for n in active_node_ids], lim,
    )
    return [
        StanceItem(
            counterpart_ref=r["counterpart_ref"], node_id=r["counterpart_node_id"],
            label=_role_label(r["counterpart_ref"], r["label"], r["meta_name"]),
            relation=r["relation"],
            strength=strength_of(r["evidence_mass"]),
            valence=valence_of(r["sum_weighted_valence"], r["evidence_mass"]),
        )
        for r in rows
    ]


async def read_situated_stance(
    pool, *, owner_agent: str, active_node_ids, limit: int | None = None,
) -> list[StanceItem]:
    """The relational stance PROJECTED onto the current situation (the activated
    nodes) — the situationally-live relationships only. Grounded-only. Fail-open → []."""
    if mode() == "off":
        return []
    ids = [int(n) for n in (active_node_ids or [])]
    if not ids:
        return []
    lim = int(limit if limit is not None else config.settings.relational_surface_top_n)
    try:
        return await _read_situated_stance_or_raise(pool, owner_agent, ids, lim)
    except Exception:  # noqa: BLE001
        log.debug("read_situated_stance failed (non-fatal)", exc_info=True)
        return []


async def situated_directive_for(
    pool, *, owner_agent: str, active_node_ids,
) -> RelationalDirective:
    """Read the SITUATED stance (relationships live in the current activation) and
    compute the directive. This is the §14.8 context-conditioned path — the only one
    the active apply path may consume. Distinguishes error / missing like directive_for:
    an empty situation or no live relationship → 'missing'; a real read error → 'error'."""
    if mode() == "off":
        return RelationalDirective(input_state="disabled")
    ids = [int(n) for n in (active_node_ids or [])]
    if not ids:
        return RelationalDirective(input_state="missing")
    lim = int(config.settings.relational_surface_top_n)
    try:
        stance = await _read_situated_stance_or_raise(pool, owner_agent, ids, lim)
    except Exception:  # noqa: BLE001
        log.debug("situated_directive_for read failed (non-fatal)", exc_info=True)
        return RelationalDirective(input_state="error")
    d = compute_directive(stance)
    # Provenance carries the situation size for eval (how much of the self was live).
    return RelationalDirective(
        oriented_around=d.oriented_around, attention_boost=d.attention_boost,
        input_state=d.input_state,
        provenance={**d.provenance, "n_situation": len(ids)},
    )


def stance_prose(stance: list[StanceItem], *, limit: int = 4) -> str | None:
    """A grounded one-liner for the NARRATIVE path (slice 2) — 'oriented around X, Y,
    Z'. Kept here so prose and control read the SAME stance, but the two are wired
    through separate seams (never fused). Returns None for an empty stance."""
    top = [it for it in stance if (it.label or it.counterpart_ref)][:limit]
    if not top:
        return None
    parts = [(it.label or it.counterpart_ref) for it in top]
    return "You are oriented around " + ", ".join(parts) + "."


async def relational_self_prose(
    pool, *, owner_agent: str, context_node_ids=None, limit: int = 4,
) -> str | None:
    """The NARRATIVE-path surface (slice 2): a grounded, SITUATION-CONDITIONED one-liner
    of who the agent is to its world — for the wake snapshot / persona, NOT the control
    path (kept on separate seams so a narrated-and-gated signal never confounds eval).

    Situated per §14.8: when ``context_node_ids`` is given (the agent's current situation —
    e.g. recently-engaged nodes at wake), surface only the relationships LIVE in that
    situation; with no situation, fall back to the durable top grounded stance. Both are
    grounded-only. Fail-open → None (never raises, never blocks a wake read)."""
    if mode() == "off":
        return None
    try:
        ids = [int(n) for n in (context_node_ids or [])]
        if ids:
            stance = await read_situated_stance(pool, owner_agent=owner_agent, active_node_ids=ids)
            if not stance:
                # nothing of the self is live in this situation → fall back to the durable core
                stance = await read_stance(pool, owner_agent=owner_agent)
        else:
            stance = await read_stance(pool, owner_agent=owner_agent)
    except Exception:  # noqa: BLE001
        log.debug("relational_self_prose failed (non-fatal)", exc_info=True)
        return None
    return stance_prose(stance, limit=limit)


# ─────────────────────────────────────────────────────────────────────────────
# The self_role rollup (design §6) — "my place in the world", derived from the
# TOPOLOGY of the relational edges, grounded to them, NEVER authored/confabulated.
#
# A dedicated relational NARRATIVE, deliberately separate from the episode-provenance
# autobiography (run_narrative_synthesis) whose value is that every claim traces to a
# journal id — relational beliefs don't, so they get their own grounded artifact instead.
# Deterministic composition (no LLM): every clause maps to grounded edges, so it is
# confabulation-proof and reads as EMERGENT structure, not an assertion. On-demand /
# always-fresh (the edges are the durable store); persisting it as a durable self_role
# node with revision history is the deferred §6 option.
# ─────────────────────────────────────────────────────────────────────────────

# relation → how it reads in the niche statement. Order = reading order.
_ROLE_FRAME = [
    ("self_engages",        "oriented around {items}"),
    ("self_collaborates_with", "collaborating with {items}"),
    ("self_defers_to",      "deferring to {items}"),
    ("self_accountable_to", "accountable to {items}"),               # commitments owed
    ("self_relates_to",     "in regular contact with {items}"),
    ("self_conflicts_with", "in unresolved tension with {items}"),   # the fraught pole
]


def _role_label(counterpart_ref: str, node_label: str | None, meta_name: str | None = None) -> str:
    """Readable counterpart name: the graph-node label when present (engages/conflicts),
    else the display name carried on the belief for id-keyed relations (authority/peer/
    recipient — trust/social/peer), else the ref with its stable-id prefix stripped."""
    if node_label:
        return node_label
    if meta_name:
        return meta_name
    ref = counterpart_ref or ""
    for pre in ("symbol_node:", "authority:", "peer:", "recipient:", "requestor:"):
        if ref.startswith(pre):
            return ref[len(pre):]
    return ref


async def relational_self_narrative(
    pool, *, owner_agent: str, per_relation: int = 3,
) -> str | None:
    """The §6 self_role rollup: a grounded, cross-relation statement of the agent's place
    in its world — "You are oriented around X, Y; in unresolved tension with Z." Reads the
    grounded relational edges (all relations, current validity), takes the strongest few
    per relation, and composes them deterministically in reading order. Grounded-only,
    fail-open → None (never raises, never blocks a wake read)."""
    if mode() == "off":
        return None
    try:
        from nmem_sym.relational_consolidator import _ensure_table
        if not await _ensure_table(pool):
            return None
        rows = await pool.fetch(
            """
            SELECT re.relation, re.counterpart_ref, re.evidence_mass,
                   COALESCE(n.label, n.normalized_label) AS label, re.metadata->>'name' AS meta_name
            FROM symbol_relational_edges re
            LEFT JOIN symbol_nodes n ON n.id = re.counterpart_node_id
            WHERE re.owner_agent = $1 AND re.status = 'grounded' AND re.valid_until IS NULL
            ORDER BY re.evidence_mass DESC, re.counterpart_ref
            """,
            owner_agent,
        )
    except Exception:  # noqa: BLE001
        log.debug("relational_self_narrative failed (non-fatal)", exc_info=True)
        return None
    if not rows:
        return None
    per_rel: dict = {}
    for r in rows:
        bucket = per_rel.setdefault(r["relation"], [])
        if len(bucket) < max(1, int(per_relation)):
            bucket.append(_role_label(r["counterpart_ref"], r["label"], r["meta_name"]))
    clauses = []
    for relation, frame in _ROLE_FRAME:
        items = per_rel.get(relation)
        if items:
            clauses.append(frame.format(items=", ".join(items)))
    if not clauses:
        return None
    return "You are " + "; ".join(clauses) + "."
