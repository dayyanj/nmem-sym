"""Read-only diagnostic: measure embedding cosine for near-duplicate node pairs.

Investigation: docs/investigation-dedup-analogy-waste.md (step 1).

Purpose
-------
The dedup/analogy-waste chain has one undetermined variable: *at what cosine do
morphological variants (`Pipeline failures` vs `Pipeline failure`, snake_case vs
spaced vs concatenated) actually embed under the live model?* That single number
decides which lever matters:

  - mass in [MERGE_THRESHOLD, 1.0]  -> clustering *should* already merge them;
        the bug is the incremental `since` window or the type guard, not the
        threshold.  (Investigate why they persist as separate nodes.)
  - mass in [ALIAS_THRESHOLD, MERGE_THRESHOLD)  -> they are being *aliased*, not
        merged; lowering MERGE_THRESHOLD (hypothesis D) or inline semantic
        resolution at ingest (upstream fix) collapses them.
  - mass in [0, ALIAS_THRESHOLD)  -> embeddings cannot see the similarity;
        ONLY lexical normalization at ingest (hypothesis A) catches them.
        Semantic resolution would NOT help these.

This script APPLIES NOTHING. It only runs SELECTs and prints a histogram plus
the worst offenders with their real cosines. Uses the embeddings already stored
in symbol_nodes, so it measures exactly what clustering/analogy see.

Usage
-----
    NMEM_SYM_DB_DSN=postgres://... python -m scripts.measure_variant_cosines
    python scripts/measure_variant_cosines.py --dsn postgres://... --limit-nodes 30000
"""
from __future__ import annotations

import argparse
import asyncio
import os
import re
from collections import defaultdict

import asyncpg

# Kept in sync with config.py defaults so the buckets line up with what the
# live system uses. Overridable via flags for what-if runs.
DEFAULT_MERGE_THRESHOLD = 0.90
DEFAULT_ALIAS_THRESHOLD = 0.80


def normalize_key(label: str) -> str:
    """Crude aggressive normalization to *group candidate* variants.

    Deliberately more aggressive than graph.normalize_label — this is a
    candidate-grouping heuristic for measurement, NOT a proposed production
    normalizer. Lowercase, strip all non-alphanumerics (unifies snake_case /
    spaced / concatenated / punctuated forms), then singularize each residual
    token crudely (drop trailing 'es'/'s'). "Pipeline failures", "Pipeline
    failure", "pipeline_failure" and "pipelinefailure" all collapse to the same
    key so their pairwise cosine can be measured.
    """
    s = label.strip().lower()
    # split on any non-alphanumeric so snake_case and spaces tokenize alike
    tokens = [t for t in re.split(r"[^a-z0-9]+", s) if t]
    singular = []
    for t in tokens:
        # Strip a single trailing plural 's' only. An 'es'-stripping rule is
        # tempting but wrong for the common case here: "failures" is
        # "failure"+"s" (-> "failure"), not "failur"+"es". "ss" (process,
        # progress) is never a plural marker, so leave it. This misses
        # sibilant plurals (boxes/box) but those are rare in this vocab, and a
        # missed group just goes unmeasured — it never causes a false merge.
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        singular.append(t)
    return "".join(singular)


def parse_embedding(raw) -> list[float] | None:
    """pgvector comes back from asyncpg as a text like '[0.1,0.2,...]'."""
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        return list(raw)
    s = str(raw).strip().lstrip("[").rstrip("]")
    if not s:
        return None
    try:
        return [float(x) for x in s.split(",")]
    except ValueError:
        return None


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dsn", default=os.environ.get("NMEM_SYM_DB_DSN"))
    ap.add_argument("--limit-nodes", type=int, default=0,
                    help="0 = all active nodes; else sample the N most-grounded")
    ap.add_argument("--merge-threshold", type=float, default=DEFAULT_MERGE_THRESHOLD)
    ap.add_argument("--alias-threshold", type=float, default=DEFAULT_ALIAS_THRESHOLD)
    ap.add_argument("--top", type=int, default=25, help="worst offenders to print")
    ap.add_argument("--same-type-only", action="store_true", default=True,
                    help="only pair variants of identical node_type (merge requires it)")
    ap.add_argument("--cross-type", dest="same_type_only", action="store_false",
                    help="also measure cross-type variant pairs (diagnostic)")
    args = ap.parse_args()

    if not args.dsn:
        ap.error("no DSN: set NMEM_SYM_DB_DSN or pass --dsn")

    # Deployments often store a SQLAlchemy-style DSN ("postgresql+asyncpg://").
    # asyncpg's raw driver only accepts "postgres(ql)://" — strip the +driver.
    dsn = re.sub(r"^postgres(ql)?\+\w+://", "postgresql://", args.dsn)

    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    try:
        # Step 1: cheap pull of id/label/type to find candidate variant groups.
        if args.limit_nodes and args.limit_nodes > 0:
            rows = await pool.fetch(
                "SELECT id, label, node_type FROM symbol_nodes "
                "WHERE NOT archived ORDER BY groundedness DESC LIMIT $1",
                args.limit_nodes,
            )
        else:
            rows = await pool.fetch(
                "SELECT id, label, node_type FROM symbol_nodes WHERE NOT archived"
            )
        print(f"Active nodes examined: {len(rows)}")

        # Group by (normalized_key [, node_type]).
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for r in rows:
            key = normalize_key(r["label"])
            if not key:
                continue
            gk = (key, r["node_type"]) if args.same_type_only else (key,)
            groups[gk].append({"id": r["id"], "label": r["label"], "type": r["node_type"]})

        variant_groups = {k: v for k, v in groups.items() if len(v) > 1}
        collapsible = sum(len(v) - 1 for v in variant_groups.values())
        print(f"Near-duplicate groups (>1 member): {len(variant_groups)}")
        print(f"Collapsible nodes (members - 1 per group): {collapsible}")
        if not variant_groups:
            return

        # Step 2: fetch stored embeddings only for the node ids in those groups.
        ids = [n["id"] for v in variant_groups.values() for n in v]
        emb_rows = await pool.fetch(
            "SELECT id, embedding::text AS embedding FROM symbol_nodes WHERE id = ANY($1)",
            ids,
        )
        emb: dict[int, list[float]] = {}
        for er in emb_rows:
            e = parse_embedding(er["embedding"])
            if e is not None:
                emb[er["id"]] = e

        # Step 3: pairwise cosines within each group; bucket + collect offenders.
        buckets = {"ge_merge": 0, "alias_to_merge": 0, "below_alias": 0, "no_embedding": 0}
        offenders = []  # (min_cosine, key, members, pair_cosines)
        # Merge-eligible pairs (>= merge_threshold, same type) that SHOULD have
        # been collapsed by clustering. Recorded so we can diagnose why they
        # weren't: node_type (event/temporal are barred by SKIP_MERGE_TYPES)
        # and whether any edge already links them (an alias edge => clustering
        # saw them but the type guard blocked the merge; NO edge => clustering
        # never compared them, i.e. the incremental `since` window).
        merge_eligible = []  # (id_a, id_b, node_type)
        for gk, members in variant_groups.items():
            pair_cos = []
            missing = False
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    a = emb.get(members[i]["id"])
                    b = emb.get(members[j]["id"])
                    if a is None or b is None:
                        missing = True
                        continue
                    c = cosine(a, b)
                    pair_cos.append(c)
                    if c >= args.merge_threshold:
                        buckets["ge_merge"] += 1
                        merge_eligible.append(
                            (members[i]["id"], members[j]["id"], members[i]["type"])
                        )
                    elif c >= args.alias_threshold:
                        buckets["alias_to_merge"] += 1
                    else:
                        buckets["below_alias"] += 1
            if missing:
                buckets["no_embedding"] += 1
            if pair_cos:
                offenders.append((min(pair_cos), gk, members, pair_cos))

        total_pairs = buckets["ge_merge"] + buckets["alias_to_merge"] + buckets["below_alias"]
        print("\n=== Pairwise cosine distribution over variant pairs ===")
        print(f"  total measured pairs: {total_pairs}")

        def pct(n):
            return f"{100.0 * n / total_pairs:.1f}%" if total_pairs else "n/a"

        print(f"  >= merge  ({args.merge_threshold:.2f})              : "
              f"{buckets['ge_merge']:>6}  ({pct(buckets['ge_merge'])})  "
              f"-> clustering SHOULD already merge; suspect since-window/type-guard")
        print(f"  [alias,{args.alias_threshold:.2f}..{args.merge_threshold:.2f})  aliased : "
              f"{buckets['alias_to_merge']:>6}  ({pct(buckets['alias_to_merge'])})  "
              f"-> lower MERGE_THRESHOLD (D) or inline semantic resolution catches these")
        print(f"  <  alias  ({args.alias_threshold:.2f})              : "
              f"{buckets['below_alias']:>6}  ({pct(buckets['below_alias'])})  "
              f"-> ONLY lexical normalization at ingest (A) catches these")
        print(f"  groups with a missing embedding             : {buckets['no_embedding']}")

        # Worst offenders = lowest intra-group cosine (variants the embedding
        # sees as *least* alike despite lexically near-identical labels).
        offenders.sort(key=lambda x: x[0])
        print(f"\n=== {args.top} lexically-identical groups with the LOWEST cosine ===")
        print("(these are the ones normalization must catch — embeddings can't)")
        for min_c, gk, members, pair_cos in offenders[: args.top]:
            labels = " | ".join(f"{m['label']}({m['type']})" for m in members)
            print(f"  min_cos={min_c:.3f}  key={gk[0]!r}")
            print(f"      {labels}")

        # Step 4: WHY didn't the >= merge_threshold same-type pairs merge?
        if merge_eligible:
            by_type: dict[str, int] = defaultdict(int)
            for _, _, t in merge_eligible:
                by_type[t] += 1
            SKIP_MERGE_TYPES = {"temporal", "event"}
            barred = sum(n for t, n in by_type.items() if t in SKIP_MERGE_TYPES)

            # Is there ANY edge between the pair? related_to => clustering saw
            # them and aliased (type/threshold guard). No edge => never compared
            # (incremental since-window) OR clustering not run.
            pair_ids = [(a, b) for a, b, _ in merge_eligible]
            edge_rows = await pool.fetch(
                """
                SELECT source_id, target_id, edge_type FROM symbol_edges
                WHERE (source_id = ANY($1) AND target_id = ANY($2))
                   OR (source_id = ANY($2) AND target_id = ANY($1))
                """,
                [a for a, b in pair_ids], [b for a, b in pair_ids],
            )
            edge_map: dict[frozenset, set] = defaultdict(set)
            for er in edge_rows:
                edge_map[frozenset((er["source_id"], er["target_id"]))].add(er["edge_type"])

            no_edge = related_only = other_edge = 0
            for a, b, _ in merge_eligible:
                types = edge_map.get(frozenset((a, b)))
                if not types:
                    no_edge += 1
                elif types == {"related_to"}:
                    related_only += 1
                else:
                    other_edge += 1

            n = len(merge_eligible)
            print(f"\n=== WHY {n} merge-eligible (>= {args.merge_threshold:.2f}, "
                  f"same-type) pairs were NOT merged ===")
            print("  by node_type:")
            for t, cnt in sorted(by_type.items(), key=lambda kv: -kv[1]):
                flag = "  <- SKIP_MERGE_TYPES (never merges)" if t in SKIP_MERGE_TYPES else ""
                print(f"      {t:12} {cnt:>5} ({100.0*cnt/n:.1f}%){flag}")
            print(f"  barred by SKIP_MERGE_TYPES (event/temporal): "
                  f"{barred} ({100.0*barred/n:.1f}%)")
            print("  edge between the pair (clustering's footprint):")
            print(f"      no edge at all     : {no_edge:>5} ({100.0*no_edge/n:.1f}%)  "
                  f"-> never compared (incremental since-window) or clustering not run")
            print(f"      related_to only    : {related_only:>5} ({100.0*related_only/n:.1f}%)  "
                  f"-> clustering saw them, aliased instead of merged (type/threshold guard)")
            print(f"      other edge type    : {other_edge:>5} ({100.0*other_edge/n:.1f}%)")
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
