"""
CLI for managing edge-type proposals captured during extraction.

When the LLM proposes an edge label outside the configured canonical set,
extract.py records the full triple into symbol_edge_type_proposals instead
of dropping it. This module lets operators inspect those proposals and
promote recurring ones into a per-domain canonical taxonomy.

Usage:
    python -m nmem_sym.proposals list [--domain X] [--min-count N] [--since DAYS] [--promoted|--unpromoted]
    python -m nmem_sym.proposals promote LABEL [LABEL ...] [--domain X] [--as CANONICAL] [--re-extract]
    python -m nmem_sym.proposals demote LABEL --domain X

See .dev-notes/triple-extractor-findings.md for motivation. See migration 006 for
schema. Promotion default is REPLAY (deterministic, no LLM call); --re-extract
triggers a fresh LLM pass over the source LTM entries instead.
"""
import argparse
import asyncio
import json
import logging
import sys

import asyncpg
from sentence_transformers import SentenceTransformer

from nmem_sym import config
from nmem_sym.graph import upsert_edge, upsert_node

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


# ── list ─────────────────────────────────────────────────────────────────────

async def cmd_list(
    db_dsn: str | None,
    domain: str | None,
    min_count: int,
    since_days: int | None,
    show_promoted: bool | None,
) -> None:
    dsn = db_dsn or config.settings.db_dsn
    if not dsn:
        raise SystemExit("db_dsn required — set NMEM_SYM_DB_DSN or pass --db-dsn")

    where = ["1=1"]
    params: list = []
    if domain is not None:
        params.append(domain)
        where.append(f"domain = ${len(params)}")
    if since_days is not None:
        params.append(since_days)
        where.append(f"created_at >= NOW() - (${len(params)} || ' days')::interval")
    if show_promoted is True:
        where.append("promoted_to IS NOT NULL")
    elif show_promoted is False:
        where.append("promoted_to IS NULL")

    sql = f"""
        SELECT
            proposed_label,
            domain,
            COUNT(*) AS count,
            COUNT(DISTINCT source_ltm_id) AS distinct_ltm,
            AVG((triple_data->>'confidence')::float) AS avg_confidence,
            MAX(promoted_to) AS promoted_to,
            (ARRAY_AGG(triple_data->'subject'->>'label' ORDER BY id))[1] AS sample_subject,
            (ARRAY_AGG(triple_data->'object'->>'label' ORDER BY id))[1] AS sample_object,
            MIN(created_at) AS first_seen,
            MAX(created_at) AS last_seen
        FROM symbol_edge_type_proposals
        WHERE {' AND '.join(where)}
        GROUP BY proposed_label, domain
        HAVING COUNT(*) >= ${len(params) + 1}
        ORDER BY count DESC, proposed_label ASC
    """
    params.append(min_count)

    pool = await asyncpg.create_pool(dsn)
    try:
        rows = await pool.fetch(sql, *params)
    finally:
        await pool.close()

    if not rows:
        print("(no proposals match)")
        return

    print(f"{'label':<28} {'domain':<22} {'count':>6} {'ltms':>6} {'avg_conf':>9}  status     sample")
    print("-" * 120)
    for r in rows:
        promoted = r["promoted_to"]
        status = f"→ {promoted}" if promoted else "pending"
        avg_c = r["avg_confidence"] or 0.0
        sample = f"[{r['sample_subject']}] -> [{r['sample_object']}]"
        print(
            f"{r['proposed_label']:<28} {r['domain'] or '':<22} "
            f"{r['count']:>6} {r['distinct_ltm']:>6} {avg_c:>9.2f}  {status:<10} {sample}"
        )


# ── promote ──────────────────────────────────────────────────────────────────

async def cmd_promote(
    db_dsn: str | None,
    labels: list[str],
    domain: str | None,
    promote_as: str | None,
    re_extract: bool,
) -> None:
    dsn = db_dsn or config.settings.db_dsn
    if not dsn:
        raise SystemExit("db_dsn required — set NMEM_SYM_DB_DSN or pass --db-dsn")

    if promote_as and len(labels) != 1:
        raise SystemExit("--as can only be used when promoting a single label")

    domain_key = domain or ""

    pool = await asyncpg.create_pool(dsn)
    try:
        embedder: SentenceTransformer | None = None  # lazy — only loaded for replay path

        for label in labels:
            canonical = promote_as or label

            # 1. Register canonical row (idempotent).
            await pool.execute(
                """
                INSERT INTO symbol_canonical_edge_types (domain, label, promoted_from)
                VALUES ($1, $2, $3)
                ON CONFLICT (domain, label) DO NOTHING
                """,
                domain_key,
                canonical,
                label if label != canonical else None,
            )

            # 2. Pull every pending proposal that matches.
            proposals = await pool.fetch(
                """
                SELECT id, source_ltm_id, triple_data
                FROM symbol_edge_type_proposals
                WHERE domain = $1 AND proposed_label = $2 AND promoted_to IS NULL
                ORDER BY id
                """,
                domain_key,
                label,
            )

            if not proposals:
                log.info(f"  {label}: no pending proposals — canonical row registered, nothing to replay")
                continue

            if re_extract:
                # Defer to existing extract() path: a fresh LLM pass for the source entries.
                # This is the doc's proposal D. The canonical row registered above
                # means SymbolGraph.connect() will pick up `canonical` via
                # _load_canonical_edge_types so the fresh extraction accepts the triple.
                from nmem_sym.api import SymbolGraph
                entry_ids = sorted({int(p["source_ltm_id"]) for p in proposals if p["source_ltm_id"] is not None})
                log.info(f"  {label}: re-extracting {len(entry_ids)} LTM entries via LLM")
                if entry_ids:
                    async with SymbolGraph(db_dsn=dsn, domain=domain) as g:
                        await g.extract(entry_ids=entry_ids)
                status = await pool.execute(
                    """
                    UPDATE symbol_edge_type_proposals
                    SET promoted_to = $1, promoted_at = NOW()
                    WHERE domain = $2 AND proposed_label = $3 AND promoted_to IS NULL
                    """,
                    canonical,
                    domain_key,
                    label,
                )
                # asyncpg returns "UPDATE <n>" as the status string
                marked = status.split()[-1] if status else "?"
                log.info(f"  {label}: marked {marked} proposals as promoted → {canonical}")
                continue

            # Replay path (default): deterministic, no LLM round-trip.
            if embedder is None:
                embedder = SentenceTransformer(config.settings.embed_model, device="cpu")

            replayed = 0
            for p in proposals:
                td = p["triple_data"]
                if isinstance(td, str):
                    td = json.loads(td)
                try:
                    subj = td["subject"]
                    obj = td["object"]
                    conf = float(td.get("confidence", 0.5))
                    ltm_id = p["source_ltm_id"] or 0
                except (KeyError, TypeError) as e:
                    log.warning(f"  proposal {p['id']}: malformed triple_data — skipping ({e})")
                    continue

                src_emb = embedder.encode(subj["label"]).tolist()
                tgt_emb = embedder.encode(obj["label"]).tolist()
                src_node = await upsert_node(pool, subj["label"], subj.get("type", "entity"), src_emb, ltm_id)
                tgt_node = await upsert_node(pool, obj["label"], obj.get("type", "concept"), tgt_emb, ltm_id)

                meta = None
                if td.get("conditions") or td.get("mechanism") or td.get("causal_strength"):
                    meta = {
                        k: td[k] for k in ("conditions", "mechanism", "causal_strength") if td.get(k)
                    }

                await upsert_edge(pool, src_node, tgt_node, canonical, conf, ltm_id, metadata=meta)

                await pool.execute(
                    """
                    UPDATE symbol_edge_type_proposals
                    SET promoted_to = $1, promoted_at = NOW()
                    WHERE id = $2
                    """,
                    canonical,
                    p["id"],
                )
                replayed += 1

            log.info(f"  {label}: replayed {replayed} triples as '{canonical}'")
    finally:
        await pool.close()


# ── autonomous promotion (sweep C.a / BL-1) ───────────────────────────────────

async def promote_replay(pool, embedder, domain: str, label: str, canonical: str | None = None) -> int:
    """Promote ONE proposed edge-type by the deterministic replay path (no LLM): register
    the canonical row (so the extractor accepts it forward via _load_canonical_edge_types),
    replay every held triple into real edges, and mark those proposals promoted_to. Returns
    #triples replayed. This is the reusable core the manual CLI does inline; auto_promote_edge_
    types drives it on recurrence. Best-effort per row; never raises out."""
    canonical = canonical or label
    await pool.execute(
        "INSERT INTO symbol_canonical_edge_types (domain, label, promoted_from) "
        "VALUES ($1, $2, $3) ON CONFLICT (domain, label) DO NOTHING",
        domain, canonical, label if label != canonical else None)
    proposals = await pool.fetch(
        "SELECT id, source_ltm_id, triple_data FROM symbol_edge_type_proposals "
        "WHERE domain = $1 AND proposed_label = $2 AND promoted_to IS NULL ORDER BY id",
        domain, label)
    replayed = 0
    for p in proposals:
        td = p["triple_data"]
        if isinstance(td, str):
            td = json.loads(td)
        try:
            subj, obj = td["subject"], td["object"]
            conf = float(td.get("confidence", 0.5))
            ltm_id = p["source_ltm_id"] or 0
        except (KeyError, TypeError) as e:  # noqa: BLE001
            log.warning("  proposal %s: malformed triple_data — skipping (%s)", p["id"], e)
            continue
        try:
            src = await upsert_node(pool, subj["label"], subj.get("type", "entity"),
                                    embedder.encode(subj["label"]).tolist(), ltm_id)
            tgt = await upsert_node(pool, obj["label"], obj.get("type", "concept"),
                                    embedder.encode(obj["label"]).tolist(), ltm_id)
            meta = {k: td[k] for k in ("conditions", "mechanism", "causal_strength") if td.get(k)} or None
            await upsert_edge(pool, src, tgt, canonical, conf, ltm_id, metadata=meta)
            await pool.execute(
                "UPDATE symbol_edge_type_proposals SET promoted_to = $1, promoted_at = NOW() "
                "WHERE id = $2", canonical, p["id"])
            replayed += 1
        except Exception as e:  # noqa: BLE001
            log.warning("  replay of proposal %s failed: %s", p["id"], e)
    if replayed:
        log.info("  auto-promoted '%s' → replayed %d triples as edges", label, replayed)
    return replayed


async def auto_promote_edge_types(pool, embedder, *, min_sources: int = 3) -> int:
    """Autonomously promote proposed edge-types that have RECURRED across >= min_sources
    distinct source entries (unproven one-offs never promote). Data-driven — the agent learns
    its own domain vocabulary. Returns #labels promoted. Flag-gated at the call site
    (NMEM_SYM_EXTRACT_AUTOPROMOTE_EDGE_TYPES_ENABLED); best-effort, never raises."""
    try:
        rows = await pool.fetch(
            "SELECT domain, proposed_label FROM symbol_edge_type_proposals "
            "WHERE promoted_to IS NULL "
            "GROUP BY domain, proposed_label "
            "HAVING count(DISTINCT source_ltm_id) >= $1", min_sources)
    except Exception as e:  # noqa: BLE001
        log.warning("auto_promote_edge_types: scan failed: %s", e)
        return 0
    promoted = 0
    for r in rows:
        try:
            if await promote_replay(pool, embedder, r["domain"] or "", r["proposed_label"]):
                promoted += 1
        except Exception as e:  # noqa: BLE001
            log.warning("auto_promote_edge_types: promote '%s' failed: %s", r["proposed_label"], e)
    if promoted:
        log.info("auto_promote_edge_types: promoted %d recurring edge-type(s) (min_sources=%d)",
                 promoted, min_sources)
    return promoted


# ── demote ───────────────────────────────────────────────────────────────────

async def cmd_demote(db_dsn: str | None, label: str, domain: str | None) -> None:
    """Remove a canonical edge type. Edges already in the graph are left intact."""
    dsn = db_dsn or config.settings.db_dsn
    if not dsn:
        raise SystemExit("db_dsn required — set NMEM_SYM_DB_DSN or pass --db-dsn")
    domain_key = domain or ""

    pool = await asyncpg.create_pool(dsn)
    try:
        result = await pool.execute(
            "DELETE FROM symbol_canonical_edge_types WHERE domain = $1 AND label = $2",
            domain_key,
            label,
        )
        log.info(f"  {label} (domain='{domain_key}'): {result}")
        log.info("  (existing edges of this type left intact — query symbol_edges if cleanup is needed)")
    finally:
        await pool.close()


# ── argparse wiring ──────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Manage edge-type proposals captured during extraction.",
    )
    parser.add_argument("--db-dsn", type=str, help="Database DSN (overrides NMEM_SYM_DB_DSN)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="Show proposed edge labels")
    p_list.add_argument("--domain", type=str, default=None)
    p_list.add_argument("--min-count", type=int, default=1, help="Only show labels proposed at least N times")
    p_list.add_argument("--since", type=int, default=None, metavar="DAYS", help="Only count proposals within the last N days")
    grp = p_list.add_mutually_exclusive_group()
    grp.add_argument("--promoted", dest="show_promoted", action="store_true", help="Only already-promoted")
    grp.add_argument("--unpromoted", dest="show_unpromoted", action="store_true", help="Only pending")

    p_prom = sub.add_parser("promote", help="Promote labels to per-domain canonical set + replay edges")
    p_prom.add_argument("labels", nargs="+")
    p_prom.add_argument("--domain", type=str, default=None)
    p_prom.add_argument("--as", dest="promote_as", type=str, default=None, help="Promote under a different canonical name (single label only)")
    p_prom.add_argument("--re-extract", action="store_true", help="Fresh LLM pass over source entries instead of replaying stored triples")

    p_demote = sub.add_parser("demote", help="Remove a label from the per-domain canonical set")
    p_demote.add_argument("label")
    p_demote.add_argument("--domain", type=str, default=None)

    args = parser.parse_args()

    if args.cmd == "list":
        show_promoted: bool | None = None
        if args.show_promoted:
            show_promoted = True
        elif args.show_unpromoted:
            show_promoted = False
        asyncio.run(cmd_list(args.db_dsn, args.domain, args.min_count, args.since, show_promoted))
    elif args.cmd == "promote":
        asyncio.run(cmd_promote(args.db_dsn, args.labels, args.domain, args.promote_as, args.re_extract))
    elif args.cmd == "demote":
        asyncio.run(cmd_demote(args.db_dsn, args.label, args.domain))
    else:
        parser.print_help()
        sys.exit(2)


if __name__ == "__main__":
    main()
