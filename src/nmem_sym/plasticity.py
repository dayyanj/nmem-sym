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
                    *, raise_on_error: bool = False, emit: bool = True):
    """Weaken edges — caller reports these results were traversed but unused.

    Increases ltd_score. Reduces weight but never below LTD_WEIGHT_FLOOR.

    ``pool`` may be a Pool OR a transaction Connection. ``raise_on_error`` (default False) re-raises
    for atomic callers; ``emit`` (default True) gates viz/drive events (see apply_ltp).
    """
    if not edge_ids:
        return
    incr = strength or config.LTD_INCREMENT
    try:
        await pool.execute(
            """
            UPDATE symbol_edges
            SET ltd_score = LEAST(ltd_score + $2, 1.0),
                weight = GREATEST(weight - $2 * 0.3, $3),
                updated_at = NOW()
            WHERE id = ANY($1)
            """,
            edge_ids,
            incr,
            config.LTD_WEIGHT_FLOOR,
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
