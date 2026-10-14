"""
0.7.0 Stage D — MCP tools for nmem-sym.

Seven tools registered under nmem's `memory_*` namespace so LLMs and
agents see one coherent memory-and-reasoning surface. Each tool is a
thin adapter over the existing SymbolGraph / SymbolBridge / hypothesis
module API — no new business logic here.

Return contract: every tool returns a JSON string, matching nmem's
existing tool convention. Callers who want structured dicts can
json.loads the return value.

Registered by nmem_sym.mcp_integration.wire_into_mcp() at MCP server
startup — the `register(mcp, state)` function below hooks each tool
into the FastMCP instance.
"""
from __future__ import annotations

import json
import logging
from typing import Any

log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# Serialisation helpers
# ──────────────────────────────────────────────────────────────


def _dumps(obj: Any) -> str:
    """Serialise to JSON with a stable shape. Handles the common
    non-JSON types (Decimal, datetime, sets) via a default fallback."""
    def _default(o):
        # Datetimes → ISO 8601 strings
        if hasattr(o, "isoformat"):
            return o.isoformat()
        # Sets / frozensets → sorted lists
        if isinstance(o, (set, frozenset)):
            return sorted(o)
        # Fallback: str() representation
        return str(o)
    return json.dumps(obj, default=_default, ensure_ascii=False)


def _decode_jsonb(d: dict, keys: tuple) -> dict:
    """Decode JSONB columns that asyncpg returned as raw JSON *strings*.

    The graph pool registers no jsonb codec (see api.py — a pool-wide codec
    would break the many readers that defensively `json.loads` a str), so
    JSONB columns arrive as text. Passing that text straight to `_dumps`
    double-encodes it — lineage fields reach the agent as escaped strings
    instead of structured values. Decode the named fields in place; leave a
    field untouched if it isn't a str or isn't valid JSON (already-decoded /
    unexpected shapes are tolerated, never raised).
    """
    for k in keys:
        v = d.get(k)
        if isinstance(v, str):
            try:
                d[k] = json.loads(v)
            except (ValueError, TypeError):
                pass
    return d


def _serialise_candidate(c: Any) -> dict:
    """Serialise a HypothesisCandidate for MCP output. Selects the
    fields agents actually consume; omits internal implementation
    details like path_edge_ids."""
    return {
        "hypothesis_type": getattr(c, "hypothesis_type", "path_bridge"),
        "description": getattr(c, "description", ""),
        "mechanism": getattr(c, "mechanism", ""),
        "test": getattr(c, "test_description", ""),
        "plausibility": getattr(c, "plausibility", 0.0),
        "confidence": getattr(c, "confidence", 0.0),
        "surprise_level": getattr(c, "surprise_level", ""),
        "path_labels": list(getattr(c, "path_labels", [])),
        "seed_query": getattr(c, "seed_query", ""),
    }


# ──────────────────────────────────────────────────────────────
# Tool implementations (module-level so they're testable
# without a running FastMCP)
# ──────────────────────────────────────────────────────────────


async def _memory_augment(state: Any, query: str) -> str:
    """Activate the symbol graph from `query` and return typed
    connections + relevant grounded hypotheses.

    Used by an LLM to append symbolic context to its prompt beyond
    what memory_search returns from LTM alone."""
    if not state or not state.enabled or state.bridge is None:
        return _dumps({"context": "", "reason": "nmem-sym not wired"})
    try:
        context = await state.bridge.augment_search(query)
    except Exception as e:
        log.exception("memory_augment failed")
        return _dumps({"context": "", "error": str(e)})
    return _dumps({"context": context or "", "query": query})


async def _memory_hypothesize(
    state: Any,
    question: str,
    shapes: list[str] | None = None,
    max_per_shape: int = 3,
    store: bool = True,
) -> str:
    """Generate hypotheses targeted to answer a specific question.

    Wraps SymbolGraph.hypothesize (0.6.0 Stage E) via the bridge's
    hypothesize_for_query when available (which also handles journal
    dual-write + curiosity surfacing)."""
    if not state or not state.enabled or state.bridge is None:
        return _dumps({"candidates": [], "reason": "nmem-sym not wired"})
    if not question:
        return _dumps({"candidates": [], "reason": "empty question"})
    try:
        # Codex P2 (0.7.0 Stage D): branch on `store` BEFORE choosing
        # the code path. bridge.hypothesize_for_query stores + emits
        # side effects (journal dual-write, curiosity signals); calling
        # it and then overwriting results from a dry-run graph.hypothesize
        # would still leak persisted rows before the dry-run replaced
        # them. Take the correct path from the start.
        if store:
            # bridge.hypothesize_for_query returns serialised dicts already
            results = await state.bridge.hypothesize_for_query(
                question, query_id=None, shapes=shapes,
                max_per_shape=max_per_shape,
            )
        else:
            # Genuine dry-run: no bridge, no journal, no curiosity
            candidates = await state.graph.hypothesize(
                question, shapes=shapes, max_per_shape=max_per_shape,
                store=False,
            )
            results = [_serialise_candidate(c) for c in candidates]
    except Exception as e:
        log.exception("memory_hypothesize failed")
        return _dumps({"candidates": [], "error": str(e)})
    return _dumps({"candidates": results, "question": question})


async def _memory_hypothesis_stats(state: Any) -> str:
    """Belief health snapshot — hit_rate_v06, by_type breakdown,
    average_evidence_score, competition_count. Surface for agents
    that want to introspect the system's belief state."""
    if not state or not state.enabled or state.graph is None:
        return _dumps({"reason": "nmem-sym not wired"})
    try:
        stats = await state.graph.hypothesis_stats()
    except Exception as e:
        log.exception("memory_hypothesis_stats failed")
        return _dumps({"error": str(e)})
    return _dumps(stats)


async def _memory_hypothesis_list(
    state: Any,
    status: str | None = None,
    hypothesis_type: str | None = None,
    limit: int = 10,
) -> str:
    """Retrieve hypotheses ordered by created_at DESC. Filter by
    status ('speculative' | 'grounded' | 'disputed' | 'superseded'
    | 'unfalsified' | 'archived') and/or hypothesis_type."""
    if not state or not state.enabled or state.graph is None:
        return _dumps({"hypotheses": [], "reason": "nmem-sym not wired"})
    limit = max(1, min(int(limit or 10), 100))
    try:
        pool = state.graph.pool
        clauses = []
        args = []
        if status:
            clauses.append(f"status = ${len(args) + 1}")
            args.append(status)
        if hypothesis_type:
            clauses.append(f"hypothesis_type = ${len(args) + 1}")
            args.append(hypothesis_type)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        args.append(limit)
        rows = await pool.fetch(
            f"""
            SELECT id, hypothesis_type, description, mechanism,
                   status, novelty_score, plausibility, confidence,
                   surprise_level, evidence_score, posterior,
                   evidence_confirming, evidence_refuting,
                   seed_query, created_at, evaluated_at
            FROM symbol_hypotheses
            {where}
            ORDER BY created_at DESC
            LIMIT ${len(args)}
            """,
            *args,
        )
    except Exception as e:
        log.exception("memory_hypothesis_list failed")
        return _dumps({"hypotheses": [], "error": str(e)})
    return _dumps({"hypotheses": [dict(r) for r in rows]})


async def _memory_hypothesis_explain(state: Any, hypothesis_id: int) -> str:
    """Lineage view — everything an agent needs to reason about a
    specific hypothesis: path, seed, test predicate, evidence trail,
    competitors, superseded_by."""
    if not state or not state.enabled or state.graph is None:
        return _dumps({"reason": "nmem-sym not wired"})
    try:
        pool = state.graph.pool
        row = await pool.fetchrow(
            """
            SELECT id, hypothesis_type, description, mechanism,
                   test_description, test_predicate,
                   status, novelty_score, plausibility, confidence,
                   surprise_level, evidence_score,
                   evidence_confirming, evidence_refuting,
                   evidence_ids, grounded_by,
                   competes_with, posterior, superseded_by,
                   surprise_source, seed_query, seed_node_ids,
                   path_nodes, path_edges,
                   journal_entry_id, journal_consolidation_tier,
                   domain_context, created_at, evaluated_at
            FROM symbol_hypotheses
            WHERE id = $1
            """,
            int(hypothesis_id),
        )
    except Exception as e:
        log.exception("memory_hypothesis_explain failed")
        return _dumps({"error": str(e)})
    if row is None:
        return _dumps({"error": "not_found", "hypothesis_id": hypothesis_id})
    return _dumps({"hypothesis": _decode_jsonb(dict(row), (
        "test_predicate", "evidence_ids", "grounded_by", "competes_with",
        "surprise_source", "seed_node_ids", "path_nodes", "path_edges",
    ))})


async def _memory_hypothesis_evaluate(
    state: Any,
    hypothesis_id: int,
    verdict: str,
    notes: str = "",
) -> str:
    """Explicit human/agent verdict on a hypothesis.

    Four verdict semantics:
      'confirms' → observe_hypothesis_evidence(supports=True); counts
        as one supporting observation toward HYPOTHESIS_EVIDENCE_THRESHOLD
      'refutes' → observe_hypothesis_evidence(supports=False); counts
        as one refuting observation
      'decisive_confirm' → directly transitions status='grounded'
        (skips accumulator for high-confidence verdicts)
      'decisive_refute' → directly transitions status='disputed'

    The distinction matters — an agent may have low confidence and
    want its verdict to be one vote toward N=3, or high confidence
    and want the transition immediate.

    Note: `notes` is captured in the LTM entry's description so the
    audit trail is preserved."""
    if not state or not state.enabled or state.graph is None:
        return _dumps({"outcome": "skipped", "reason": "nmem-sym not wired"})
    verdict = (verdict or "").strip().lower()
    if verdict not in ("confirms", "refutes", "decisive_confirm", "decisive_refute"):
        return _dumps({
            "outcome": "invalid_verdict",
            "expected": ["confirms", "refutes", "decisive_confirm", "decisive_refute"],
            "got": verdict,
        })
    try:
        graph = state.graph
        if verdict in ("confirms", "refutes"):
            supports = (verdict == "confirms")
            # Craft the evidence description with the notes appended
            desc_parts = [
                f"Agent verdict on hypothesis #{hypothesis_id}: "
                f"{'supports' if supports else 'refutes'}"
            ]
            if notes:
                desc_parts.append(f"Notes: {notes}")
            evidence_description = " — ".join(desc_parts)
            ltm_id = await graph.observe_hypothesis_evidence(
                hypothesis_id=int(hypothesis_id),
                evidence_description=evidence_description,
                supports=supports,
            )
            return _dumps({
                "outcome": "recorded",
                "ltm_id": ltm_id,
                "verdict": verdict,
            })
        # Decisive verdicts — direct status transition
        new_status = "grounded" if verdict == "decisive_confirm" else "disputed"
        await graph.update_hypothesis(
            hypothesis_id=int(hypothesis_id),
            status=new_status,
            grounded_by=None,
        )
        return _dumps({
            "outcome": "transitioned",
            "verdict": verdict,
            "new_status": new_status,
        })
    except Exception as e:
        log.exception("memory_hypothesis_evaluate failed")
        return _dumps({"outcome": "error", "error": str(e)})


async def _memory_drive_state(state: Any) -> str:
    """Read-only snapshot of the drive / attention landscape: per-drive pressure
    (plus object-bound concerns when enabled), the dominant drive, and the drive
    that would fire next. Lets an agent introspect what the system is currently
    'motivated' to do. Empty when the drive system is off."""
    if not state or not state.enabled or state.bridge is None:
        return _dumps({"drives": {}, "reason": "nmem-sym not wired"})
    try:
        bridge = state.bridge
        drives = bridge.drive_state()
        if not drives:
            return _dumps({"drives": {}, "reason": "drives disabled"})
        dominant = bridge.dominant_drive()
        ready = bridge.peek_ready()
        out = {
            "drives": drives,
            "dominant": ({"drive": dominant[0], "pressure": round(dominant[1], 4)}
                         if dominant else None),
            "ready": ({"drive": ready[0], "pressure": round(ready[1], 4)}
                      if ready else None),
        }
    except Exception as e:
        log.exception("memory_drive_state failed")
        return _dumps({"drives": {}, "error": str(e)})
    return _dumps(out)


async def _memory_episodes(state: Any, limit: int = 10) -> str:
    """Read-only: the agent's OWN recent action -> outcome episodes, newest first — its causal
    trajectory ('what have I been doing and how did it go'). The symbol_episodes store was previously
    write-only from the agent's view (consumed by post-mortem / plasticity); this is the introspection
    read over it. Owner-scoped EXACTLY (``owner_agent = <me>``) and FAIL-CLOSED: a NULL-owner row is
    never returned, and an unresolved owner returns nothing — so on a shared graph this can never
    disclose a peer's episodes (a NULL-owner row a peer recorded with post-mortem off would otherwise
    leak). Episodes are now owner-labelled unconditionally at write (bridge.record_action_outcome), so
    an agent sees its own history whether or not post-mortem is on; only pre-change legacy NULL rows are
    invisible here (safe). Empty + reason when the graph isn't wired, the owner can't be resolved, the
    table doesn't exist yet, or on error."""
    if not state or not state.enabled or state.graph is None:
        return _dumps({"episodes": [], "reason": "nmem-sym not wired"})
    limit = 10 if limit is None else int(limit)   # default only on None, THEN clamp (0 → floor, not default)
    limit = max(1, min(limit, 50))
    owner = ""
    try:
        owner = state.bridge.effective_owner() if state.bridge is not None else ""
    except Exception:  # noqa: BLE001 — owner probe is best-effort
        owner = ""
    if not owner:
        # Fail CLOSED: without a resolved owner we cannot scope, and an unscoped read could disclose a
        # peer's episodes on a shared DB. Return nothing rather than risk it.
        return _dumps({"episodes": [], "reason": "owner unresolved — cannot owner-scope"})
    try:
        rows = await state.graph.pool.fetch(
            """
            SELECT id, created_at, source, action_type, status, goal_id,
                   predicted_outcome, actual_outcome, outcome_status, block_kind,
                   error_text, attempted_strategy
            FROM symbol_episodes
            WHERE owner_agent = $1
            ORDER BY created_at DESC
            LIMIT $2
            """,
            owner, limit,
        )
    except Exception as e:
        log.exception("memory_episodes failed")
        return _dumps({"episodes": [], "error": str(e)})
    return _dumps({"episodes": [dict(r) for r in rows]})


def _flatten_numeric(d: Any, _prefix: str = "", _depth: int = 0) -> dict:
    """Flatten a snapshot_data dict to its numeric leaves (bool excluded), up to 2 levels deep, keyed
    dotted (e.g. 'domain_accuracy.code'). Bounded + shape-agnostic so the evolution diff works across
    whatever metric shape a snapshot carries without hard-coding field names."""
    out: dict = {}
    if not isinstance(d, dict) or _depth > 2:
        return out
    for k, v in d.items():
        key = f"{_prefix}{k}"
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            out[key] = float(v)
        elif isinstance(v, dict):
            out.update(_flatten_numeric(v, key + ".", _depth + 1))
    return out


def _snapshot_numeric_diff(prev: dict, cur: dict, *, cap: int = 40) -> dict:
    """What changed between two snapshots' numeric metrics: {key: {before, after, delta}} for metrics
    that moved, appeared (before=None), or disappeared (after=None). Capped to `cap` keys so the read
    is bounded."""
    pf, cf = _flatten_numeric(prev), _flatten_numeric(cur)
    changed: dict = {}
    rank: dict = {}   # key -> UNROUNDED |delta| for capping; appeared/removed rank highest (inf)
    for k, cv in cf.items():
        pv = pf.get(k)
        if pv is None:
            changed[k] = {"before": None, "after": round(cv, 6), "delta": None}
            rank[k] = float("inf")
        elif abs(cv - pv) > 1e-9:
            # Round display to 6 places (not 4) so a small-but-real move keeps its direction rather
            # than collapsing to before==after/delta=0; rank on the UNROUNDED delta so the cap keeps
            # the genuinely largest moves.
            changed[k] = {"before": round(pv, 6), "after": round(cv, 6), "delta": round(cv - pv, 6)}
            rank[k] = abs(cv - pv)
    for k, pv in pf.items():
        if k not in cf:
            changed[k] = {"before": round(pv, 6), "after": None, "delta": None}
            rank[k] = float("inf")
    if len(changed) > cap:
        ordered = sorted(changed.items(), key=lambda kv: rank[kv[0]], reverse=True)
        changed = dict(ordered[:cap])
    return changed


async def _memory_self_model_evolution(state: Any, limit: int = 5) -> str:
    """Read-only: HOW the agent's self-model has changed over its recent snapshots — the explicit
    historical-comparison view (self-model *current* state is already surfaced elsewhere; this is the
    missing 'how it evolved'). Returns the last `limit` of the agent's OWN snapshots (newest first) and
    a numeric diff of the latest vs the previous one (which self-metrics strengthened / weakened /
    appeared / disappeared).

    Owner-scoped EXACTLY (``owner_agent = <me>``) and FAIL-CLOSED, like memory_episodes: a NULL-owner
    snapshot is never returned and an unresolved owner returns nothing — so on a shared graph this can
    never disclose a peer's self-model. Snapshots are owner-labelled from this change onward; pre-change
    legacy rows (owner NULL) are invisible here until re-labelled (safe). With exactly ONE owned snapshot
    it returns that snapshot and an empty diff; Empty + reason when unwired, owner unresolvable, NO owned
    snapshots yet, or on error."""
    if not state or not state.enabled or state.graph is None:
        return _dumps({"snapshots": [], "reason": "nmem-sym not wired"})
    limit = 5 if limit is None else int(limit)   # default only on None, THEN clamp (0 → floor 2, not 5)
    limit = max(2, min(limit, 20))               # >= 2 so a diff is possible
    owner = ""
    try:
        owner = state.bridge.effective_owner() if state.bridge is not None else ""
    except Exception:  # noqa: BLE001
        owner = ""
    if not owner:
        return _dumps({"snapshots": [], "reason": "owner unresolved — cannot owner-scope"})
    try:
        rows = await state.graph.pool.fetch(
            """
            SELECT id, created_at, snapshot_data
            FROM self_model_snapshots
            WHERE owner_agent = $1
            ORDER BY created_at DESC
            LIMIT $2
            """,
            owner, limit,
        )
    except Exception as e:
        log.exception("memory_self_model_evolution failed")
        return _dumps({"snapshots": [], "error": str(e)})
    if not rows:
        return _dumps({"snapshots": [], "reason": "no owner-labelled snapshots yet"})

    def _data(r: Any) -> dict:
        d = r["snapshot_data"]
        if isinstance(d, dict):
            return d
        try:
            return json.loads(d)
        except Exception:  # noqa: BLE001
            return {}

    snapshots = [{"id": r["id"], "created_at": r["created_at"]} for r in rows]
    latest_vs_previous = (_snapshot_numeric_diff(_data(rows[1]), _data(rows[0]))
                          if len(rows) >= 2 else {})
    return _dumps({"owner": owner, "snapshots": snapshots,
                   "latest_vs_previous": latest_vs_previous})


async def _memory_symbol_stats(state: Any) -> str:
    """Graph shape health snapshot — nodes, edges, edge-type
    distribution, proposals count."""
    if not state or not state.enabled or state.graph is None:
        return _dumps({"reason": "nmem-sym not wired"})
    try:
        pool = state.graph.pool
        node_count = await pool.fetchval(
            "SELECT COUNT(*) FROM symbol_nodes WHERE NOT archived"
        )
        archived_count = await pool.fetchval(
            "SELECT COUNT(*) FROM symbol_nodes WHERE archived"
        )
        edge_count = await pool.fetchval("SELECT COUNT(*) FROM symbol_edges")
        edge_types_raw = await pool.fetch(
            """
            SELECT edge_type, COUNT(*) AS cnt
            FROM symbol_edges
            GROUP BY edge_type
            ORDER BY cnt DESC
            LIMIT 50
            """
        )
        edge_types = {r["edge_type"]: r["cnt"] for r in edge_types_raw}
        # Proposals table may not exist on older schemas — best effort
        try:
            proposals = await pool.fetchval(
                "SELECT COUNT(*) FROM symbol_edge_type_proposals"
            ) or 0
        except Exception:
            proposals = 0
    except Exception as e:
        log.exception("memory_symbol_stats failed")
        return _dumps({"error": str(e)})
    return _dumps({
        "nodes": node_count or 0,
        "nodes_archived": archived_count or 0,
        "edges": edge_count or 0,
        "edge_types": edge_types,
        "proposals": proposals,
    })


async def _memory_source_check(state: Any, text_span: str) -> str:
    """S2b: DETERMINISTIC recorded-text attestation. Answers only whether YOUR OWN recorded assistant
    message contains the exact character sequence ``text_span`` — recorded WORDS, occurrence NOT assessed.
    Owner-scoped, fail-closed, gated by ``mode_attest()``; no model. Returns the attestation dict as JSON.

    EXTERNAL MCP surface: this transport carries no authenticated interlocutor (no in-band ``principal``),
    so the requester-scoped oracle (confidentiality gate v3) fails CLOSED here — it is routed through the
    core with ``requester=None`` and yields a plain ``no_match`` without owner binding or any pool touch.
    The agent's OWN cognition reaches the oracle through ``source_check_tools`` (which supplies the live
    ``principal``), not this server. An external MCP binding needs an authenticated principal to become
    useful (deferred)."""
    try:
        from nmem_sym import source_monitor_attest as A
    except Exception:  # noqa: BLE001
        return _dumps({"render": "Source-check could not be completed.", "status": "unavailable",
                       "reason": "internal_error", "attestation_kind": "recorded_text_span",
                       "occurrence": "not_assessed"})
    try:
        if not state or not state.enabled or state.graph is None:
            return _dumps(A._neg(A.UNAVAILABLE, A.R_NOT_WIRED))
        if A.mode_attest() != "on":                       # execution-inert when off (no owner/pool touch)
            return _dumps(A._neg(A.UNAVAILABLE, A.R_DISABLED))
        # No authenticated interlocutor on this transport → fail closed via the core (requester=None
        # short-circuits to no_match BEFORE owner binding / source access), so the single source of truth
        # for the negative stays in attest_claim and no pool is touched.
        result = await A.attest_claim(owner="", text_span=text_span, source=None, requester=None)
        return _dumps(result)
    except Exception:  # noqa: BLE001
        log.exception("memory_source_check failed")
        return _dumps(A._neg(A.UNAVAILABLE, A.R_INTERNAL))


# ──────────────────────────────────────────────────────────────
# FastMCP registration
# ──────────────────────────────────────────────────────────────


def register(mcp_server: Any, state: Any) -> list[str]:
    """Register the seven nmem-sym MCP tools on a FastMCP instance.

    Returns the list of tool names that were registered so the caller
    (wire_into_mcp) can log the count and add it to WiredState.

    Each tool is registered as a closure over `state` so it has the
    same WiredState the wiring created. The MCP framework's Context
    argument would normally provide the memory system, but nmem-sym
    tools need the graph/bridge which lives in the sibling `sym`
    lifespan context — the closure closure is cleaner than reaching
    through the FastMCP context.
    """
    registered: list[str] = []

    @mcp_server.tool()
    async def memory_augment(query: str) -> str:
        """Activate the symbol graph and return typed connections + relevant
        grounded hypotheses. Use to enrich search or reasoning context beyond
        what memory_search returns from LTM alone.

        Args:
            query: The reasoning target — a concept, question, or observation
                whose activated subgraph the LLM wants to see.

        Returns:
            JSON: {context: str, query: str} where context is a formatted
            multi-line summary of activated nodes and relevant hypotheses.
        """
        return await _memory_augment(state, query)
    registered.append("memory_augment")

    @mcp_server.tool()
    async def memory_hypothesize(
        question: str,
        shapes: list[str] | None = None,
        max_per_shape: int = 3,
        store: bool = True,
    ) -> str:
        """Generate hypotheses targeted to answer a specific question.

        Runs the closed-loop hypothesis cascade (0.6.0) seeded on the
        question. Default shapes are path_bridge + abductive; other
        available: mechanistic, counterfactual, exception, analogical_completion.

        Args:
            question: Natural-language question to seed generation.
            shapes: List of hypothesis types. Default ['path_bridge', 'abductive'].
            max_per_shape: Cap per shape (default 3).
            store: If True (default), persist to symbol_hypotheses; if False,
                one-shot reasoning that doesn't pollute the table.

        Returns:
            JSON: {candidates: [...], question: str}. Each candidate has
            hypothesis_type, description, mechanism, test, plausibility,
            confidence, surprise_level, path_labels.
        """
        return await _memory_hypothesize(
            state, question, shapes=shapes,
            max_per_shape=max_per_shape, store=store,
        )
    registered.append("memory_hypothesize")

    @mcp_server.tool()
    async def memory_hypothesis_stats() -> str:
        """Belief health snapshot.

        Returns:
            JSON with: total, by_status, by_type, gradable, hit_rate,
            average_evidence_score (belief strength of speculative
            hypotheses), competition_count.

            hit_rate_v06 (grounded / (grounded + disputed)) is NULLABLE.
            It is null unless the loop has produced at least
            hypothesis_min_resolved_sample terminal verdicts AND at least one
            of them was a refutation; hit_rate_v06_reason then says which
            guard fired ('insufficient_sample' | 'no_refutation_observed' |
            'uncomputable'). A revision rate with no revision in it cannot
            distinguish "always right" from "cannot detect wrong", and it
            reported a flawless 1.000 on exactly that basis before 0.9.x.
            Use refutation_rate (never suppressed) and the retention-neutral
            ledger_* fields for belief-revision health.
        """
        return await _memory_hypothesis_stats(state)
    registered.append("memory_hypothesis_stats")

    @mcp_server.tool()
    async def memory_hypothesis_list(
        status: str | None = None,
        hypothesis_type: str | None = None,
        limit: int = 10,
    ) -> str:
        """Retrieve hypotheses ordered by created_at DESC.

        Args:
            status: Filter by status: 'speculative' | 'grounded' | 'disputed'
                | 'superseded' | 'unfalsified' | 'archived'.
            hypothesis_type: Filter by shape: 'path_bridge' | 'abductive' |
                'mechanistic' | 'counterfactual' | 'exception' |
                'analogical_completion'.
            limit: Max rows (default 10, capped at 100).

        Returns:
            JSON: {hypotheses: [...]} — each row includes id, type,
            description, status, scores, evidence counts, seed_query,
            timestamps.
        """
        return await _memory_hypothesis_list(
            state, status=status,
            hypothesis_type=hypothesis_type, limit=limit,
        )
    registered.append("memory_hypothesis_list")

    @mcp_server.tool()
    async def memory_hypothesis_explain(hypothesis_id: int) -> str:
        """Lineage view for a specific hypothesis.

        Args:
            hypothesis_id: The hypothesis id from memory_hypothesis_list.

        Returns:
            JSON: {hypothesis: {...}} with path_nodes, path_edges,
            test_predicate, evidence trail (confirming/refuting counts
            + ids), competitors, superseded_by, surprise_source,
            seed_query, journal tier, timestamps.
        """
        return await _memory_hypothesis_explain(state, hypothesis_id)
    registered.append("memory_hypothesis_explain")

    @mcp_server.tool()
    async def memory_hypothesis_evaluate(
        hypothesis_id: int,
        verdict: str,
        notes: str = "",
    ) -> str:
        """Explicit human/agent verdict on a hypothesis.

        Args:
            hypothesis_id: The hypothesis to evaluate.
            verdict: One of:
                'confirms'          — one supporting observation toward N=3
                'refutes'           — one refuting observation toward N=3
                'decisive_confirm'  — directly transition to grounded
                'decisive_refute'   — directly transition to disputed
            notes: Optional notes captured in the audit trail.

        Returns:
            JSON: {outcome: 'recorded' | 'transitioned' | 'invalid_verdict'
            | 'skipped', ...} with verdict-specific fields.

        Use 'confirms' / 'refutes' when your confidence is one vote in
        the accumulator (the closed-loop watcher will decide when to
        transition). Use the decisive variants only for high-confidence
        verdicts that should skip accumulation.
        """
        return await _memory_hypothesis_evaluate(
            state, hypothesis_id, verdict, notes,
        )
    registered.append("memory_hypothesis_evaluate")

    @mcp_server.tool()
    async def memory_symbol_stats() -> str:
        """Graph shape health snapshot.

        Returns:
            JSON: {nodes, nodes_archived, edges, edge_types: {type: count},
            proposals}. Useful for spotting degeneracies like a hub
            node accumulating too many edges, or an edge type
            dominating the graph.
        """
        return await _memory_symbol_stats(state)
    registered.append("memory_symbol_stats")

    @mcp_server.tool()
    async def memory_drive_state() -> str:
        """Read-only snapshot of the drive / attention landscape (A3).

        Surfaces what the system is currently 'motivated' to do — the drive
        pressures that would otherwise only be visible as viz telemetry.

        Returns:
            JSON: {drives: {name: {pressure, threshold, ready, times_triggered,
            ...}}, dominant: {drive, pressure} | null, ready: {drive, pressure} |
            null}. `dominant` is the highest-pressure drive; `ready` is the one
            that would fire next (over threshold, off cooldown). Returns
            {drives: {}, reason: 'drives disabled'} when NMEM_SYM_DRIVES_ENABLED=0.
        """
        return await _memory_drive_state(state)
    registered.append("memory_drive_state")

    @mcp_server.tool()
    async def memory_episodes(limit: int = 10) -> str:
        """Read-only: YOUR recent action→outcome episodes, newest first — your causal trajectory
        ('what have I been doing lately, and how did it go'). The record only post-mortem/plasticity
        read before; this lets you introspect it directly.

        Args:
            limit: max episodes to return (1–50, default 10).

        Returns:
            JSON {episodes: [{id, created_at, source (the drive/goal that triggered the action),
            action_type, status (success|failure|blocked|error), goal_id, predicted_outcome,
            actual_outcome, outcome_status, block_kind, error_text, attempted_strategy}]}, newest
            first and scoped to you. {episodes: [], reason: 'nmem-sym not wired'} when unavailable.
        """
        return await _memory_episodes(state, limit)
    registered.append("memory_episodes")

    @mcp_server.tool()
    async def memory_self_model_evolution(limit: int = 5) -> str:
        """Read-only: HOW your self-model has changed lately — the explicit historical comparison across
        your recent self-model snapshots (your *current* self-model is surfaced elsewhere; this is the
        'how it evolved' view you otherwise can't see).

        Args:
            limit: how many recent snapshots to list (2–20, default 5).

        Returns:
            JSON {owner, snapshots: [{id, created_at}] newest-first, latest_vs_previous: {metric:
            {before, after, delta}}} — which self-metrics strengthened (delta>0), weakened (delta<0),
            appeared (before=null), or disappeared (after=null) between your two most recent snapshots.
            Owner-scoped to you; {snapshots: [], reason: ...} when unavailable or fewer than 2 yet.
        """
        return await _memory_self_model_evolution(state, limit)
    registered.append("memory_self_model_evolution")

    @mcp_server.tool()
    async def memory_source_check(text_span: str) -> str:
        """Recorded-text match only — attests that YOUR OWN recorded message contains an exact character
        sequence. It does NOT establish that the statement is true, that you performed any action, that
        anything was delivered, or to whom; it is NEVER proof that you did something. The sequence may
        appear inside a denial, quotation, hypothetical, or question — so read the full recorded message.
        Use it to check 'did I actually write these exact words?', not 'did this happen?'. Scope: your own
        authored (assistant) messages only; agent-scoped (assumes one human per agent).

        Args:
            text_span: the exact character sequence to look for in your own recorded messages.

        Returns:
            JSON. On a hit: {status: 'attested_text', occurrence: 'not_assessed', message_id,
            recorded_date, content_hash, match_offsets, recorded_message (the full stored text),
            render (the ceiling-first narration)}. Otherwise {status: 'candidate_only' | 'no_match' |
            'unavailable', reason, render}. `attested_text` attests recorded WORDS only — never occurrence.
        """
        return await _memory_source_check(state, text_span)
    registered.append("memory_source_check")

    return registered
