"""
LTP/LTD Feedback Loops — Graph Plasticity

Edges strengthen when their activation results are used (LTP),
weaken when traversed but unused (LTD), and get myelinated when
LTP exceeds a threshold. Nodes that consistently co-activate
can form Hebbian shortcut edges.

All functions are fire-and-forget safe — they catch exceptions
internally so callers never fail due to plasticity bookkeeping.
"""
import itertools
import logging

import asyncpg

from nmem_sym import config
from nmem_sym.viz_events import viz_emit
from nmem_sym.drive_events import drive_emit

log = logging.getLogger(__name__)


async def record_traversal(pool: asyncpg.Pool, edge_ids: list[int], node_ids: list[int]):
    """Update traversal counts and timestamps on edges and nodes.

    Called automatically after every activation when RECORD_TRAVERSALS is True.
    """
    if not config.RECORD_TRAVERSALS:
        return
    try:
        if edge_ids:
            await pool.execute(
                """
                UPDATE symbol_edges
                SET traversal_count = traversal_count + 1,
                    last_traversed = NOW()
                WHERE id = ANY($1)
                """,
                edge_ids,
            )
        if node_ids:
            await pool.execute(
                """
                UPDATE symbol_nodes
                SET activation_count = activation_count + 1,
                    last_activated = NOW()
                WHERE id = ANY($1)
                """,
                node_ids,
            )
        log.info(f"Traversal recorded: {len(edge_ids)} edges, {len(node_ids)} nodes")
    except Exception as e:
        log.warning(f"Failed to record traversal: {e}")


async def apply_ltp(pool: asyncpg.Pool, edge_ids: list[int], strength: float | None = None,
                    *, raise_on_error: bool = False, emit: bool = True):
    """Strengthen edges — caller reports these results were useful.

    Increases ltp_score, decreases ltd_score (recovery).
    If ltp_score exceeds MYELINATION_THRESHOLD, sets myelinated=TRUE.

    ``pool`` may be a Pool OR a transaction Connection. ``raise_on_error`` (default False, keeping
    the fail-open contract for existing callers) re-raises the DB error so a caller running this
    inside a transaction can roll back atomically instead of silently committing a partial credit.
    ``emit`` (default True) gates the viz/drive events — an atomic caller sets it False so a
    later rollback doesn't leave `plasticity.ltp` events (which move drive coherence pressure)
    published for changes that never committed; it re-emits after commit.
    """
    if not edge_ids:
        return
    incr = strength or config.LTP_INCREMENT
    try:
        await pool.execute(
            """
            UPDATE symbol_edges
            SET ltp_score = LEAST(ltp_score + $2, 1.0),
                ltd_score = GREATEST(ltd_score - $2 * 0.5, 0.0),
                weight = LEAST(weight + $2 * 0.5, 1.0),
                updated_at = NOW()
            WHERE id = ANY($1)
            """,
            edge_ids,
            incr,
        )
        # Myelinate edges that crossed the threshold
        myelinated = await pool.fetch(
            """
            UPDATE symbol_edges
            SET myelinated = TRUE, updated_at = NOW()
            WHERE id = ANY($1) AND ltp_score >= $2 AND NOT myelinated
            RETURNING id, source_id, target_id, edge_type, ltp_score
            """,
            edge_ids,
            config.MYELINATION_THRESHOLD,
        )
        for m in myelinated:
            log.info(
                f"Edge #{m['id']} myelinated: {m['source_id']} --{m['edge_type']}--> "
                f"{m['target_id']} (ltp={m['ltp_score']:.2f})"
            )
        log.info(f"LTP applied: {len(edge_ids)} edges (+{incr}), {len(myelinated)} newly myelinated")
        if emit:
            await viz_emit('plasticity.ltp', {
                'edge_ids': edge_ids, 'strength': incr,
                'newly_myelinated': [{'id': m['id'], 'source_id': m['source_id'],
                    'target_id': m['target_id']} for m in myelinated],
            })
            await drive_emit('plasticity.ltp', {
                'count': len(edge_ids),
                'newly_myelinated': len(myelinated),
            })
    except Exception as e:
        if raise_on_error:
            raise
        log.warning(f"Failed to apply LTP: {e}")


async def apply_ltd(pool: asyncpg.Pool, edge_ids: list[int], strength: float | None = None,
                    *, cause: str = "disuse", raise_on_error: bool = False, emit: bool = True):
    """Weaken edges. ``cause`` records WHY (T120): 'disuse' (traversed-unused — the default),
    'contradiction' (a hypothesis/prediction on this path was refuted → the edge was FALSIFIED), or
    'capability' (a self-capability edge weakened by poor accuracy). Recovery (revalidate_suppressed_edges)
    only ever re-opens edges whose last depression was a 'contradiction' — a disuse- or capability-quieted
    edge must NOT be resurrected by confirming memory (disuse recovers naturally via apply_ltp on re-use;
    a capability edge recovers when accuracy improves). This is the disuse-vs-falsity distinction that
    stops recovery re-fuelling a true-but-unproductive failure reflex ('consensus of the exhausted').

    Increases ltd_score. Reduces weight but never below LTD_WEIGHT_FLOOR. Stamps last_ltd_cause — but a
    diffuse 'disuse' write must NOT overwrite a prior 'contradiction' (a specific falsification record):
    'disuse' LTD (e.g. the per-cycle credit_surfacing negative-outcome weaken) runs continuously and would
    otherwise silently downgrade a genuinely-falsified edge to disuse, permanently barring it from the
    recovery re-entry path. Any EXPLICIT cause ('contradiction'/'capability') still writes; only the default
    'disuse' is prevented from erasing an existing 'contradiction'.

    ``pool`` may be a Pool OR a transaction Connection. ``raise_on_error`` (default False) re-raises
    for atomic callers; ``emit`` (default True) gates viz/drive events (see apply_ltp).
    """
    if not edge_ids:
        return
    incr = strength or config.LTD_INCREMENT
    # Curated-plasticity guardrail (docs/integrated-agency-plasticity-design.md): never WEAKEN an edge
    # touching a FOUNDATIONAL node (identity / self-model / pinned). One choke-point exempts ALL weakening
    # causes (disuse/contradiction/capability/deliberate); apply_ltp is untouched so strengthening still
    # works. Filter foundational edges OUT here. FAIL-OPEN: if the foundational infra isn't present (a
    # minimal test schema — never production, where symbol_nodes always exists), skip the filter and
    # weaken normally. Inert until foundational.recompute_foundational marks nodes → byte-identical off.
    try:
        rows = await pool.fetch(
            """
            SELECT e.id FROM symbol_edges e
             WHERE e.id = ANY($1)
               AND NOT EXISTS (SELECT 1 FROM symbol_nodes n
                                WHERE n.id IN (e.source_id, e.target_id) AND n.is_foundational)
            """,
            edge_ids,
        )
        edge_ids = [int(r["id"]) for r in rows]
    except Exception:  # noqa: BLE001 — foundational columns/table absent (minimal schema) → guard inert
        pass
    if not edge_ids:
        return
    try:
        await pool.execute(
            """
            UPDATE symbol_edges
            SET ltd_score = LEAST(ltd_score + $2, 1.0),
                weight = GREATEST(weight - $2 * 0.3, $3),
                last_ltd_cause = CASE
                    WHEN $4 = 'disuse' AND last_ltd_cause = 'contradiction' THEN 'contradiction'
                    ELSE $4 END,
                updated_at = NOW()
            WHERE id = ANY($1)
            """,
            edge_ids,
            incr,
            config.LTD_WEIGHT_FLOOR,
            cause,
        )
        log.info(f"LTD applied: {len(edge_ids)} edges (+{incr})")
        if emit:
            await viz_emit('plasticity.ltd', {'edge_ids': edge_ids, 'strength': incr})
            await drive_emit('plasticity.ltd', {'count': len(edge_ids)})
    except Exception as e:
        if raise_on_error:
            raise
        log.warning(f"Failed to apply LTD: {e}")


async def _edges_for_hypotheses(pool: asyncpg.Pool, hyp_ids: list[int]) -> list[int]:
    """Resolve a set of hypothesis ids to the concrete edges on their paths.

    Used by the surfacing credit step to aim reinforcement at the edges of the
    hypotheses the answer actually used (echo-back), rather than the whole surfaced
    union. Reads live path_edges; best-effort ([] on error)."""
    import json
    if not hyp_ids:
        return []
    try:
        rows = await pool.fetch(
            "SELECT path_edges FROM symbol_hypotheses WHERE id = ANY($1)", hyp_ids)
    except Exception:
        return []
    edges: list[int] = []
    for r in rows:
        raw = r["path_edges"]
        if not raw:
            continue
        seq = raw if isinstance(raw, list) else json.loads(raw)
        for v in seq:
            try:
                edges.append(int(v))
            except (TypeError, ValueError):
                continue
    return sorted(set(edges))


async def credit_surfacing(pool: asyncpg.Pool, *, max_rows: int = 500) -> dict:
    """Phase 1 credit assignment: reinforce/depress the edges that were SURFACED on a
    turn by the turn's resolved outcome, reusing LTP/LTD + the somatic-marker EWMA.

    Offline (dreamstate) counterpart of the per-turn participation ledger. For each
    uncredited ledger row with a resolved outcome, the credited edge set is the
    echo-back subset (``used_ids`` hypotheses → their path_edges) when present, else the
    full surfaced ``edge_ids``; surfaced-but-unused edges get a light refresh. Positive
    outcomes LTP, negative LTD; the somatic marker records the outcome sign.

    Anti-collapse (M5): per-edge total change this cycle is capped at
    ``surfacing_credit_max_delta``. Returns counts for DreamstateStats. Caller gates on
    ``surfacing_credit_enabled``; fully fail-open (per-row + overall)."""
    import json
    from collections import defaultdict

    stats = {"rows": 0, "edges_ltp": 0, "edges_ltd": 0, "skipped": 0, "diversity": 1.0}

    def _as_int_list(raw) -> list[int]:
        if not raw:
            return []
        seq = raw if isinstance(raw, list) else json.loads(raw)
        out: list[int] = []
        for v in seq:
            try:
                out.append(int(v))
            except (TypeError, ValueError):
                continue
        return out

    unused_factor = float(config.settings.surfacing_unused_refresh_factor)
    echo_enabled = bool(config.settings.surfacing_echo_enabled)
    grace_h = float(config.settings.surfacing_attribution_grace_hours)
    som_pos: set[int] = set()
    som_neg: set[int] = set()
    ltp_n = ltd_n = credited_n = 0   # committed-work counters — folded into stats ONLY after commit

    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                # T049: CLAIM the batch (FOR UPDATE SKIP LOCKED) so a concurrent dreamstate pass
                # can't select and double-apply the same rows, and run the edge writes + the
                # credited_at stamp in ONE transaction — a failed edge write (apply_ltp/ltd raise
                # here) rolls the whole thing back rather than leaving a row stamped-but-uncredited.
                # HOLD OUT rows still (recently) awaiting echo-back attribution — has hypotheses, an
                # answer, unattributed, AND surfaced within the grace window — so credit lands on
                # what the answer actually used, and those pending rows can't monopolise the
                # oldest-first batch and starve creditable ones (codex). PAST the grace (echo
                # disabled / no vLLM backend / persistent judge failure) the row is NOT held: it
                # falls through to full-set credit below, so learning never stalls permanently.
                if echo_enabled:
                    # secs (double precision), NOT hours — make_interval(hours => …) is integer and
                    # would truncate a fractional grace (0.5h → 0) to instant fall-through (codex).
                    pending_excl = (
                        "AND NOT (attributed_at IS NULL AND hypothesis_ids <> '[]'::jsonb "
                        "AND produced_answer <> '' "
                        "AND surfaced_at > NOW() - make_interval(secs => $2))")
                    fetch_params = (max_rows, grace_h * 3600.0)
                else:
                    pending_excl = ""
                    fetch_params = (max_rows,)
                rows = await conn.fetch(
                    f"""
                    SELECT id, hypothesis_ids, edge_ids, used_ids, outcome,
                           attributed_at, produced_answer
                    FROM symbol_surfacing_ledger
                    WHERE outcome IS NOT NULL AND credited_at IS NULL
                    {pending_excl}
                    ORDER BY surfaced_at
                    LIMIT $1
                    FOR UPDATE SKIP LOCKED
                    """,
                    *fetch_params,
                )
                if not rows:
                    return stats

                pos: dict[int, float] = defaultdict(float)   # edge -> accumulated LTP strength
                neg: dict[int, float] = defaultdict(float)   # edge -> accumulated LTD strength
                credited_ids: list[int] = []
                total_slots = 0   # credited-edge occurrences across rows (for the diversity guard)

                for r in rows:
                    try:
                        outcome = float(r["outcome"])
                        edge_ids = _as_int_list(r["edge_ids"])
                        # `used_ids` is a subset of `hypothesis_ids` ONLY on hypothesis rows (the
                        # echo pass writes it that way). T068 reuses `used_ids` on 'analogy' rows to
                        # hold analogy ids — a DIFFERENT id space — so interpreting it as hypotheses
                        # here would resolve unrelated hypothesis edges and mis-credit them. Gate on
                        # hypothesis_ids: no hypotheses on this row → nothing to resolve from used_ids.
                        used_hyps = _as_int_list(r["used_ids"]) if _as_int_list(r["hypothesis_ids"]) else []
                        attributed = r["attributed_at"] is not None
                        if used_hyps:
                            # echo-back attributed a non-empty subset → strong credit on the USED
                            # edges, light refresh on the surfaced-but-unused ones.
                            used_edges = await _edges_for_hypotheses(conn, used_hyps)
                            used_set = set(used_edges)
                            unused_edges = [e for e in edge_ids if e not in used_set]
                            targets = [(used_edges, 1.0), (unused_edges, unused_factor)]
                        elif attributed:
                            # T048: echo-back RAN and found nothing was used — the surface didn't
                            # contribute, so only a LIGHT refresh (never full credit on every edge,
                            # which is what the old empty-used_ids branch did — indistinguishable
                            # from a not-yet-attributed row).
                            targets = [(edge_ids, unused_factor)]
                        else:
                            # Not attributed and NOT held out by the query (an activation-only surface
                            # with no hypotheses, or the grace window elapsed with no attribution) →
                            # legacy best-effort full-set credit, so learning never stalls.
                            targets = [(edge_ids, 1.0)]
                        base = (config.LTP_INCREMENT if outcome >= 0 else config.LTD_INCREMENT) * min(abs(outcome), 1.0)
                        for edges, wfactor in targets:
                            incr = base * wfactor
                            if incr <= 0:
                                continue
                            for e in edges:
                                total_slots += 1
                                if outcome >= 0:
                                    pos[e] += incr
                                    som_pos.add(e)
                                else:
                                    neg[e] += incr
                                    som_neg.add(e)
                        credited_ids.append(r["id"])
                    except Exception:
                        stats["skipped"] += 1
                        log.warning("credit_surfacing: row %s failed", r.get("id"), exc_info=True)

                cap = float(config.settings.surfacing_credit_max_delta)

                # Anti-collapse diversity guard (M5): if the credit cycle is pounding the same few
                # edges over and over (distinct-edge diversity below the floor) with enough volume to
                # be meaningful, the loop is starting to collapse into confirmation bias — alarm and
                # halve the effective per-edge cap so a correlated burst can't lurch the graph.
                distinct_edges = len(set(pos) | set(neg))
                diversity = (distinct_edges / total_slots) if total_slots else 1.0
                stats["diversity"] = round(diversity, 4)
                floor = float(config.settings.surfacing_diversity_floor)
                if total_slots >= 10 and diversity < floor:
                    log.warning("credit_surfacing: LOW surfaced-edge diversity %.3f < floor %.3f "
                                "(%d distinct / %d slots) — backing off credit rate",
                                diversity, floor, distinct_edges, total_slots)
                    cap *= 0.5

                async def _apply(bucket: dict[int, float], fn) -> int:
                    # Bucket edges by capped strength so a burst of correlated outcomes can't lurch
                    # any single edge, and keep the query count small. raise_on_error=True aborts the
                    # transaction on a write failure (no stamped-but-uncredited row); emit=False so
                    # the plasticity events (which move drive coherence pressure) fire only AFTER
                    # commit, never for a write that then rolls back.
                    by_strength: dict[float, list[int]] = defaultdict(list)
                    for e, s in bucket.items():
                        by_strength[round(min(s, cap), 4)].append(e)
                    n = 0
                    for s, es in by_strength.items():
                        if s > 0 and es:
                            await fn(conn, es, strength=s, raise_on_error=True, emit=False)
                            n += len(es)
                    return n

                ltp_n = await _apply(pos, apply_ltp)
                ltd_n = await _apply(neg, apply_ltd)

                if credited_ids:
                    await conn.execute(
                        "UPDATE symbol_surfacing_ledger SET credited_at = NOW() WHERE id = ANY($1)",
                        credited_ids,
                    )
                    credited_n = len(credited_ids)
            # transaction COMMITTED — only now publish the committed work: the counters the
            # dreamstate scheduler copies (a rollback above leaves them 0), the plasticity events
            # (unemitted on rollback so a failed attempt never moves drive coherence pressure), and
            # the secondary somatic-marker EWMA.
            stats["edges_ltp"], stats["edges_ltd"], stats["rows"] = ltp_n, ltd_n, credited_n
            if ltp_n:
                await viz_emit('plasticity.ltp', {'edge_ids': sorted(pos)})
                await drive_emit('plasticity.ltp', {'count': ltp_n})
            if ltd_n:
                await viz_emit('plasticity.ltd', {'edge_ids': sorted(neg)})
                await drive_emit('plasticity.ltd', {'count': ltd_n})
            try:
                from nmem_sym.prediction import _update_somatic_markers
                if som_pos:
                    await _update_somatic_markers(conn, list(som_pos), 1.0)
                if som_neg:
                    await _update_somatic_markers(conn, list(som_neg), -1.0)
            except Exception:
                log.warning("credit_surfacing: somatic-marker update failed", exc_info=True)
    except Exception:
        log.warning("credit_surfacing: failed (rolled back, no partial credit)", exc_info=True)
        return stats

    if stats["rows"]:
        log.info("credit_surfacing: %d rows, +%d LTP / -%d LTD edges (%d skipped)",
                 stats["rows"], stats["edges_ltp"], stats["edges_ltd"], stats["skipped"])
    return stats


async def record_coactivations(pool: asyncpg.Pool, node_ids: list[int]):
    """Record co-activation for all pairs of activated nodes.

    Used for Hebbian shortcut detection. Only records pairs where
    node_a < node_b to avoid duplicates.
    """
    if len(node_ids) < 2:
        return
    # Limit to avoid quadratic explosion on large activations
    ids = sorted(set(node_ids))[:20]
    pairs = [(a, b) for a, b in itertools.combinations(ids, 2)]
    if not pairs:
        return
    try:
        await pool.executemany(
            """
            INSERT INTO symbol_coactivations (node_a, node_b, count, last_seen)
            VALUES ($1, $2, 1, NOW())
            ON CONFLICT (node_a, node_b)
            DO UPDATE SET count = symbol_coactivations.count + 1, last_seen = NOW()
            """,
            pairs,
        )
    except Exception as e:
        log.warning(f"Failed to record coactivations: {e}")


async def detect_hebbian_candidates(
    pool: asyncpg.Pool,
    min_coactivations: int | None = None,
) -> list[dict]:
    """Find node pairs that consistently co-activate but lack a direct edge.

    Returns candidates for shortcut creation.
    """
    threshold = min_coactivations or config.HEBBIAN_MIN_COACTIVATIONS
    rows = await pool.fetch(
        """
        SELECT c.node_a, c.node_b, c.count,
               a.label AS label_a, b.label AS label_b
        FROM symbol_coactivations c
        JOIN symbol_nodes a ON a.id = c.node_a
        JOIN symbol_nodes b ON b.id = c.node_b
        WHERE c.count >= $1
          AND NOT EXISTS (
              SELECT 1 FROM symbol_edges e
              WHERE (e.source_id = c.node_a AND e.target_id = c.node_b)
                 OR (e.source_id = c.node_b AND e.target_id = c.node_a)
          )
        ORDER BY c.count DESC
        LIMIT 50
        """,
        threshold,
    )
    return [dict(r) for r in rows]


async def create_hebbian_shortcut(
    pool: asyncpg.Pool,
    node_a: int,
    node_b: int,
) -> int | None:
    """Create a direct 'co_activates' edge between two frequently co-activated nodes."""
    try:
        row = await pool.fetchrow(
            """
            INSERT INTO symbol_edges (source_id, target_id, edge_type, weight, confidence, groundedness,
                                      source_ids, metadata)
            VALUES ($1, $2, 'co_activates', 0.5, 0.5, 1, '[]'::jsonb,
                    '{"provenance": "hebbian"}'::jsonb)
            ON CONFLICT (source_id, target_id, edge_type) DO NOTHING
            RETURNING id
            """,
            node_a, node_b,
        )
        if row:
            log.info(f"Hebbian shortcut created: {node_a} --co_activates--> {node_b}")
            await viz_emit('plasticity.hebbian', {
                'edge_id': row['id'], 'node_a': node_a, 'node_b': node_b,
            })
            return row["id"]
        return None
    except Exception as e:
        log.warning(f"Failed to create Hebbian shortcut: {e}")
        return None


async def run_hebbian_pass(pool: asyncpg.Pool) -> int:
    """Detect and create all pending Hebbian shortcuts. Returns count created."""
    candidates = await detect_hebbian_candidates(pool)
    created = 0
    for c in candidates:
        result = await create_hebbian_shortcut(pool, c["node_a"], c["node_b"])
        if result:
            created += 1
    if created:
        log.info(f"Hebbian pass: {created} shortcuts created from {len(candidates)} candidates")
    return created


async def plasticity_stats(pool: asyncpg.Pool) -> dict:
    """Return plasticity metrics."""
    myelinated = await pool.fetchval(
        "SELECT COUNT(*) FROM symbol_edges WHERE myelinated"
    )
    avg_ltp = await pool.fetchval(
        "SELECT COALESCE(AVG(ltp_score), 0) FROM symbol_edges WHERE ltp_score > 0"
    )
    avg_ltd = await pool.fetchval(
        "SELECT COALESCE(AVG(ltd_score), 0) FROM symbol_edges WHERE ltd_score > 0"
    )
    hebbian = await pool.fetchval(
        "SELECT COUNT(*) FROM symbol_edges WHERE edge_type = 'co_activates'"
    )
    coactivation_pairs = await pool.fetchval(
        "SELECT COUNT(*) FROM symbol_coactivations"
    )
    return {
        "myelinated_edges": myelinated,
        "avg_ltp_score": round(float(avg_ltp), 3),
        "avg_ltd_score": round(float(avg_ltd), 3),
        "hebbian_shortcuts": hebbian,
        "coactivation_pairs": coactivation_pairs,
    }


# ── Edge circuit breaker (Michelle's ask): active re-evaluation of HELD beliefs ────────────────────
#
# T064 stopped re-extraction from erasing LTD-learned edge weakness. Michelle's response: "you need
# the valve" — use-based recovery (apply_ltp on the next traversal) is "a slow leak / high
# hysteresis"; the agent can keep "correctly holding a belief that is objectively falsified" until it
# happens to traverse the contradiction. This is the ACTIVE trigger: a proactive sweep re-checks HELD
# edges for a high-similarity SEMANTIC contradiction in fresh LTM, and NEUTRALISES an edge a confident
# contradiction hits — clearing its earned "held" state so it must re-earn its strength (re-test, not
# permanent weakening). Distinct from `reconcile`, which weakens on a clean opposite-TYPE edge AT
# extraction. See _design/edge-circuit-breaker.md.

def _cb_naive(dt):
    """Strip tz for comparison against nmem_long_term_memory.created_at (naive TIMESTAMP)."""
    return dt.replace(tzinfo=None) if (dt is not None and getattr(dt, "tzinfo", None) is not None) else dt


# The judge is parametrized by MODE so the two symmetric sweeps share it:
#   'contradicts' — T119 circuit breaker (a HELD edge is falsified → neutralise)
#   'confirms'    — T120 recovery       (a SUPPRESSED edge is re-supported → recover)
_EDGE_JUDGE_MODES = {
    "contradicts": {
        "key": "contradicts", "region_tag": "circuit_breaker",
        # intro/belief_label kept EXACTLY as T119's deployed prompt (don't drift the live path).
        "intro": "a belief the agent currently HOLDS",
        "belief_label": "a relationship the agent treats as established",
        "verb": ("CONTRADICTS the belief — i.e. it is evidence the relationship is FALSE, no longer "
                 "holds, or the OPPOSITE is true"),
        "guard": "contradiction; say a memory contradicts ONLY when it clearly opposes the belief"},
    "confirms": {
        "key": "confirms", "region_tag": "edge_recovery",
        "intro": "a belief the agent's memory graph has SUPPRESSED",
        "belief_label": "a relationship whose edge was weakened by past negative outcomes",
        "verb": ("CONFIRMS the belief — i.e. it is fresh evidence the relationship holds / is true "
                 "AGAIN after a change"),
        "guard": "confirmation; say a memory confirms ONLY when it clearly supports the belief"},
}

_EDGE_JUDGE_PROMPT = """\
You are re-evaluating {intro}, using recent memory.

BELIEF ({belief_label}):
  {relationship}

CANDIDATE MEMORY ENTRIES (most similar first):
{evidence}

For EACH numbered memory, decide whether it {verb}. Mere topical similarity is NOT a \
{guard}.

Respond with ONLY JSON: {{"{key}": [<1-based memory number>, ...]}}"""


async def _judge_edge_relation(backends, model, relationship, candidates, *, mode: str) -> list[int] | None:
    """LLM judge: which candidate memories CONTRADICT (mode='contradicts') or CONFIRM
    (mode='confirms') the edge relationship. Returns matching candidate ids, or None on failure
    (caller then leaves the edge untouched). Shared by the circuit breaker (T119) + recovery (T120)."""
    if not backends or not candidates:
        return None
    spec = _EDGE_JUDGE_MODES[mode]
    import json as _json
    import httpx
    from nmem_sym.viz_events import viz_llm, viz_record_usage, REGION_PARIETAL
    evidence = "\n".join(f"{i}. {str(c.get('content', ''))[:300]}" for i, c in enumerate(candidates, 1))
    prompt = _EDGE_JUDGE_PROMPT.format(
        relationship=relationship, evidence=evidence, intro=spec["intro"],
        belief_label=spec["belief_label"], verb=spec["verb"], guard=spec["guard"], key=spec["key"])
    schema = {"type": "object",
              "properties": {spec["key"]: {"type": "array", "items": {"type": "integer"}}},
              "required": [spec["key"]]}
    try:
        async with httpx.AsyncClient() as client:
            async with viz_llm(spec["region_tag"], REGION_PARIETAL, model=model):
                resp = await client.post(
                    f"{backends[0]}/chat/completions",
                    json={"model": model,
                          "messages": [{"role": "user", "content": prompt}],
                          "temperature": 0.1, "max_tokens": 128,
                          "chat_template_kwargs": {"enable_thinking": False},
                          "response_format": {"type": "json_schema", "json_schema": {
                              "name": f"edge_{spec['key']}", "schema": schema}}},
                    timeout=60.0)
                resp.raise_for_status()
                await viz_record_usage(resp.json().get("usage"), model=model)
        content = resp.json()["choices"][0]["message"].get("content", "").strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:]
        idxs = _json.loads(content).get(spec["key"]) or []
    except Exception as e:  # noqa: BLE001
        log.debug("  edge %s judge failed: %s", mode, e)
        return None
    by_index = {i: c for i, c in enumerate(candidates, 1)}
    out: list[int] = []
    seen: set = set()
    for j in idxs:
        try:
            k = int(j)
        except (TypeError, ValueError):
            continue
        c = by_index.get(k)
        if c is not None and c["id"] not in seen:
            seen.add(c["id"])
            out.append(c["id"])
    return out


async def _judge_edge_contradictions(backends, model, relationship, candidates) -> list[int] | None:
    """T119 circuit-breaker judge (thin wrapper over the shared parametrized judge)."""
    return await _judge_edge_relation(backends, model, relationship, candidates, mode="contradicts")


def _parse_vec(v) -> list[float] | None:
    """Parse a stored pgvector into a float list. asyncpg returns it as a '[..]' string (no vector codec
    registered); already-list is passed through. Returns None if unusable (that candidate then doesn't
    count toward the distinct-claim bar — conservative: a missing embedding can't help trigger recovery)."""
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return [float(x) for x in v]
    try:
        import json as _json
        out = _json.loads(v)
        return [float(x) for x in out] if isinstance(out, list) else None
    except Exception:  # noqa: BLE001
        return None


def _distinct_claim_count(vectors: list, threshold: float) -> int:
    """Count DISTINCT claims among candidate embeddings by SINGLE-LINKAGE clustering: two memories are the
    same claim when cosine >= threshold, and sameness is TRANSITIVE (A~B and B~C ⇒ {A,B,C} is one claim).
    Returns the number of connected components of the >=threshold similarity graph. Used by recovery to
    collapse near-identical restatements of one fact so they can't fake a multi-source consensus ('the
    consensus of the exhausted'). Single-linkage (vs greedy rep-only comparison) is what makes this robust
    to embedding NON-transitivity — three paraphrases with cos(A,B)=cos(B,C)=0.95 but cos(A,C)=0.86 collapse
    to ONE claim, not two. It deliberately errs toward FEWER distinct claims (the safe direction: harder to
    trigger recovery). Unparseable/empty/zero-norm vectors are skipped (don't inflate the count)."""
    import math
    normed: list[list[float]] = []
    for v in vectors:
        if not v:
            continue
        norm = math.sqrt(sum(x * x for x in v))
        if norm == 0.0:
            continue
        normed.append([x / norm for x in v])
    n = len(normed)
    if n <= 1:
        return n
    parent = list(range(n))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]   # path compression
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if sum(a * b for a, b in zip(normed[i], normed[j])) >= threshold:
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[ri] = rj
    return len({_find(i) for i in range(n)})


async def _reset_edge_to_baseline(pool, edge_id: int) -> None:
    """Reset an edge to its extraction baseline for RE-TEST — clear the earned plasticity state
    (myelination + LTP + LTD suppression) and return weight to `confidence`. Shared by the circuit
    breaker (clearing an over-HELD belief) and recovery (clearing an over-SUPPRESSED one): both say
    'this edge's current weight is stale; make it re-earn from fresh evidence' rather than asserting
    a new value. Also stamps last_reeval_at (rotation)."""
    await pool.execute(
        """
        UPDATE symbol_edges
        SET myelinated = FALSE, ltp_score = 0.0, ltd_score = 0.0,
            weight = confidence, last_ltd_cause = NULL, last_reeval_at = NOW(), updated_at = NOW()
        WHERE id = $1
        """, edge_id)


async def revalidate_held_edges(pool, embedder, *, vllm_backends=None, vllm_model=None) -> dict:
    """Proactively re-evaluate HELD edges against fresh, high-similarity CONTRADICTING memory and
    NEUTRALISE (re-test) a held edge a confident contradiction hits (Michelle's circuit breaker).

    HELD = myelinated OR weight >= edge_held_weight_threshold, currently valid (valid_until IS NULL).
    Fair-rotation ordered (last_reeval_at); per-cycle capped; the LLM judge is separately budgeted.
    NEUTRALISE clears the earned state (myelinated=FALSE, ltp_score=0, ltd_score=0, weight=confidence)
    so the edge must re-earn its strength — it neither asserts the contradiction nor keeps the stale
    belief. No-op without a vLLM backend (the breaker must not fire without a confident judgment).
    Fail-open per edge; keeper-gated by the dreamstate caller."""
    stats = {"checked": 0, "neutralized": 0}
    if not config.settings.edge_circuit_breaker_enabled:
        return stats
    backends = list(vllm_backends or config.settings.vllm_backends or [])
    model = vllm_model or config.settings.vllm_model
    if not (backends and model):
        return stats
    thr = float(config.settings.edge_held_weight_threshold)
    limit = int(config.settings.edge_circuit_breaker_max_per_cycle)
    min_contra = int(config.settings.edge_circuit_breaker_min_contradictions)
    judge_budget = int(config.settings.hypothesis_grounding_llm_max_per_cycle)

    try:
        held = await pool.fetch(
            """
            SELECT e.id, e.confidence, e.created_at,
                   s.label AS src_label, t.label AS tgt_label, e.edge_type
            FROM symbol_edges e
            JOIN symbol_nodes s ON s.id = e.source_id AND NOT s.archived
            JOIN symbol_nodes t ON t.id = e.target_id AND NOT t.archived
            WHERE (e.myelinated OR e.weight >= $1)
              AND e.valid_until IS NULL
            ORDER BY e.last_reeval_at ASC NULLS FIRST, e.updated_at ASC
            LIMIT $2
            """, thr, limit)
    except Exception as e:  # noqa: BLE001 — a sweep must not break the cycle
        log.debug("circuit breaker: held-edge fetch failed: %s", e)
        return stats
    if not held:
        return stats

    import json as _json
    rotate_ids: list[int] = []
    for row in held:
        try:
            src = row["src_label"]
            tgt = row["tgt_label"]
            if not src or not tgt or judge_budget <= 0:
                rotate_ids.append(row["id"])
                continue
            relationship = f"{src} {str(row['edge_type']).replace('_', ' ')} {tgt}"
            emb = embedder.embed(relationship)
            # STABLE evidence floor = the edge's OWN created_at (mirrors the grounding pass's
            # `created_at > row["created_at"]`), NOT last_reeval_at. last_reeval_at is rotation-only;
            # using it as the floor would (a) permanently exclude pre-existing contradictions after a
            # transient judge failure and (b) stop contradictions accumulating across re-checks. With
            # a stable floor, every contradiction since the edge formed stays in scope until the bar
            # is met. (A persistently-contradicted high-confidence edge is re-neutralised each rotation
            # — idempotent, and correct: it stays de-myelinated while the contradiction stands.)
            cands = await pool.fetch(
                "SELECT id, content FROM nmem_long_term_memory "
                "WHERE embedding IS NOT NULL "
                "AND 1 - (embedding <=> $1::vector) > $2 "
                "AND created_at > $3 "
                "ORDER BY 1 - (embedding <=> $1::vector) DESC LIMIT 6",
                _json.dumps(emb), config.EDGE_CIRCUIT_BREAKER_LTM_SIMILARITY,
                _cb_naive(row["created_at"]))
            if not cands:
                rotate_ids.append(row["id"])
                continue
            stats["checked"] += 1
            judge_budget -= 1
            contra = await _judge_edge_contradictions(
                backends, model, relationship, [dict(c) for c in cands])
            if contra is None:
                # Judge FAILED (LLM error) — leave the edge untouched (do NOT stamp last_reeval_at):
                # it stays at the front of the rotation and is retried next cycle. Stamping here would
                # count a failure as a completed check.
                continue
            if len(contra) >= min_contra:
                # NEUTRALISE — clear the earned held state; the edge must re-earn its strength.
                await _reset_edge_to_baseline(pool, row["id"])
                stats["neutralized"] += 1
                await viz_emit("plasticity.circuit_breaker",
                               {"edge_id": row["id"], "relationship": relationship[:120],
                                "contradictions": len(contra)})
                log.info("  circuit breaker: neutralised held edge #%s (%s) — %d contradictions "
                         "→ re-test", row["id"], relationship[:80], len(contra))
            else:
                rotate_ids.append(row["id"])   # ran, below the bar → stamp for fair rotation
        except Exception as e:  # noqa: BLE001
            log.warning("circuit breaker: edge %s failed: %s",
                        row.get("id") if hasattr(row, "get") else row["id"], e)
            continue

    if rotate_ids:
        try:
            await pool.execute(
                "UPDATE symbol_edges SET last_reeval_at = NOW() WHERE id = ANY($1)", rotate_ids)
        except Exception as e:  # noqa: BLE001
            log.debug("circuit breaker rotation stamp failed: %s", e)
    return stats


async def revalidate_suppressed_edges(pool, embedder, *, vllm_backends=None, vllm_model=None) -> dict:
    """T120 (Michelle's "accelerator", the mirror of the circuit breaker): proactively re-evaluate
    SUPPRESSED edges against fresh, high-similarity CONFIRMING memory and RECOVER (re-test) a
    suppressed edge that new evidence re-supports — the "re-entry path" for a wrongly-held-down belief
    after a regime change, so it doesn't stay dead until it happens to be traversed.

    SUPPRESSED = (ltd_score >= edge_suppressed_ltd_threshold OR weight <= edge_suppressed_weight_threshold)
    AND last_ltd_cause = 'contradiction' — recovery re-opens ONLY edges FALSIFIED by a refuted
    hypothesis/prediction (recovery-eligible after a regime change), never edges quieted by DISUSE (a
    traversed-unused reflex — those recover naturally via apply_ltp on re-use) or by a CAPABILITY drop.
    That disuse-vs-falsity gate is what stops recovery re-fuelling a true-but-unproductive failure reflex.
    NULL cause (suppressed before cause-tracking) is excluded by design. Currently valid (valid_until NULL).
    On >= edge_recovery_min_confirmations DISTINCT confirming claims (confirming memories are semantic-
    cluster deduped by edge_recovery_dedup_similarity first, so near-identical restatements of one fact
    can't fake a consensus — the 'consensus of the exhausted' that misfired the first build) the edge is
    reset to its extraction baseline (same _reset_edge_to_baseline as the breaker) so it re-earns its
    strength — it does NOT assert the belief is strong, only lifts the stale suppression.
    Fair-rotation ordered (last_reeval_at, shared with the breaker — recovery excludes HELD edges so the
    two sweeps' edge sets are disjoint by construction); per-cycle capped; LLM judge separately budgeted; stable created_at evidence floor; no-op
    without a vLLM backend. DEFAULT-OFF (edge_recovery_enabled) — armed only once the T119 falsification
    loop is confirmed stable (Michelle's sequencing). Fail-open per edge; keeper-gated by the caller."""
    stats = {"checked": 0, "recovered": 0}
    if not config.settings.edge_recovery_enabled:
        return stats
    backends = list(vllm_backends or config.settings.vllm_backends or [])
    model = vllm_model or config.settings.vllm_model
    if not (backends and model):
        return stats
    ltd_thr = float(config.settings.edge_suppressed_ltd_threshold)
    wt_thr = float(config.settings.edge_suppressed_weight_threshold)
    held_thr = float(config.settings.edge_held_weight_threshold)
    limit = int(config.settings.edge_circuit_breaker_max_per_cycle)
    min_conf = int(config.settings.edge_recovery_min_confirmations)
    judge_budget = int(config.settings.hypothesis_grounding_llm_max_per_cycle)
    # Exclude self-authored LTM (the agent's own restated beliefs): recovery searches for CONFIRMING
    # evidence, so without this an edge's own echo would count as confirmation and resurrect a rightly
    # -suppressed edge (the breaker needs no such guard — an echo isn't a contradiction). Shares the
    # T009 flag/clause with the hypothesis grounding judge.
    from nmem_sym.hypothesis import _self_authored_clause
    excl = _self_authored_clause()

    try:
        # EXCLUDE HELD edges (the breaker's domain) so the held/suppressed sets are TRULY DISJOINT —
        # an edge that is myelinated (or high-weight) yet also LTD'd (ltd_score >= threshold) belongs
        # to the breaker, not recovery. Disjointness by construction, not by 8.4c-before-8.4d ordering.
        suppressed = await pool.fetch(
            """
            SELECT e.id, e.confidence, e.created_at,
                   s.label AS src_label, t.label AS tgt_label, e.edge_type
            FROM symbol_edges e
            JOIN symbol_nodes s ON s.id = e.source_id AND NOT s.archived
            JOIN symbol_nodes t ON t.id = e.target_id AND NOT t.archived
            WHERE (e.ltd_score >= $1 OR e.weight <= $2)
              AND NOT (e.myelinated OR e.weight >= $4)
              AND e.last_ltd_cause = 'contradiction'
              AND e.valid_until IS NULL
            ORDER BY e.last_reeval_at ASC NULLS FIRST, e.updated_at ASC
            LIMIT $3
            """, ltd_thr, wt_thr, limit, held_thr)
    except Exception as e:  # noqa: BLE001 — a sweep must not break the cycle
        log.debug("edge recovery: suppressed-edge fetch failed: %s", e)
        return stats
    if not suppressed:
        return stats

    import json as _json
    rotate_ids: list[int] = []
    for row in suppressed:
        try:
            src = row["src_label"]
            tgt = row["tgt_label"]
            if not src or not tgt or judge_budget <= 0:
                rotate_ids.append(row["id"])
                continue
            relationship = f"{src} {str(row['edge_type']).replace('_', ' ')} {tgt}"
            emb = embedder.embed(relationship)
            cands = await pool.fetch(
                "SELECT id, content, embedding FROM nmem_long_term_memory "
                "WHERE embedding IS NOT NULL "
                "AND 1 - (embedding <=> $1::vector) > $2 "
                "AND created_at > $3"
                + excl +
                " ORDER BY 1 - (embedding <=> $1::vector) DESC LIMIT 6",
                _json.dumps(emb), config.EDGE_CIRCUIT_BREAKER_LTM_SIMILARITY,
                _cb_naive(row["created_at"]))
            if not cands:
                rotate_ids.append(row["id"])
                continue
            stats["checked"] += 1
            judge_budget -= 1
            confirms = await _judge_edge_relation(
                backends, model, relationship, [dict(c) for c in cands], mode="confirms")
            if confirms is None:
                # Judge failed — leave untouched (don't stamp), retry next cycle.
                continue
            # DE-DUPLICATE the confirming memories by semantic cluster before counting: N near-identical
            # RESTATEMENTS of one fact must not fake a consensus ("consensus of the exhausted" — the failure
            # that misfired the first build, where a saturated cluster of restated failure-memories trivially
            # produced 4-6 "confirmations"). Count DISTINCT claims (embedding-clustered), require min_conf of
            # them — so it takes min_conf independent memories, not min_conf paraphrases.
            confirm_ids = set(confirms)
            confirm_vecs = [_parse_vec(c["embedding"]) for c in cands if c["id"] in confirm_ids]
            distinct = _distinct_claim_count(
                confirm_vecs, float(config.settings.edge_recovery_dedup_similarity))
            if distinct >= min_conf:
                # RECOVER — lift the stale suppression; the edge must re-earn its strength.
                await _reset_edge_to_baseline(pool, row["id"])
                stats["recovered"] += 1
                await viz_emit("plasticity.edge_recovery",
                               {"edge_id": row["id"], "relationship": relationship[:120],
                                "confirmations": len(confirms), "distinct_claims": distinct})
                log.info("  edge recovery: re-opened suppressed edge #%s (%s) — %d distinct claim(s) "
                         "(%d raw confirmations) → re-test", row["id"], relationship[:80],
                         distinct, len(confirms))
            else:
                rotate_ids.append(row["id"])
        except Exception as e:  # noqa: BLE001
            log.warning("edge recovery: edge %s failed: %s",
                        row.get("id") if hasattr(row, "get") else row["id"], e)
            continue

    if rotate_ids:
        try:
            await pool.execute(
                "UPDATE symbol_edges SET last_reeval_at = NOW() WHERE id = ANY($1)", rotate_ids)
        except Exception as e:  # noqa: BLE001
            log.debug("edge recovery rotation stamp failed: %s", e)
    return stats
