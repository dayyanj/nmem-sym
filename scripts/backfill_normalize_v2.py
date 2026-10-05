"""Backfill: recompute normalized_label under v2 and merge lexical collisions.

Investigation: docs/investigation-dedup-analogy-waste.md (Fix A backfill).

WHY
---
normalize_label v2 changes the dedup key (case / separators / whitespace
unified, digits+signs preserved). Existing rows store the v1 key, so until
their normalized_label is recomputed, enabling v2 makes re-mentions of existing
nodes insert DUPLICATES (ON CONFLICT no longer matches). This backfill:

  1. recomputes v2 normalize_label for every ACTIVE node,
  2. merges nodes that now share a (v2_normalized_label, node_type) key
     (keeper = highest groundedness, then shortest label), and
  3. rewrites each surviving node's stored normalized_label to its v2 key,

so that afterwards NMEM_SYM_NORMALIZE_V2=1 can be enabled safely.

SAFETY
------
- --dry-run (DEFAULT) writes NOTHING: it reports the merge list + relabel count
  for review. Use the RO DSN.
- --apply requires the PARTIAL unique index on (normalized_label, node_type)
  WHERE NOT archived (migration) — otherwise archived losers' stale keys can
  block a keeper's relabel. It refuses to run without it. Needs a write DSN and
  a quiescent DB (all agent processes stopped). Runs in ONE transaction.
- merge_nodes ARCHIVES losers (recoverable); edges are rewired/deleted.

Only case/separator/whitespace variants can share a v2 key (v2 preserves digits
and signs), so every merged group is a true lexical variant — review confirms.

Usage:
    NMEM_SYM_DB_DSN=... python scripts/backfill_normalize_v2.py            # dry-run
    NMEM_SYM_DB_DSN=<write> python scripts/backfill_normalize_v2.py --apply
"""
from __future__ import annotations

import argparse
import asyncio
import os
import re
from collections import defaultdict

import asyncpg

from nmem_sym import cluster, config
from nmem_sym.graph import normalize_label

PARTIAL_INDEX_NAME = "idx_symbol_nodes_unique_active"


def _norm_dsn(dsn: str) -> str:
    return re.sub(r"^postgres(ql)?\+\w+://", "postgresql://", dsn)


def _v2(label: str) -> str:
    # Force v2 regardless of the ambient flag — this script IS the v2 migration.
    orig = config.settings.normalize_v2
    config.settings.normalize_v2 = True
    try:
        return normalize_label(label)
    finally:
        config.settings.normalize_v2 = orig


async def _partial_index_exists(pool) -> bool:
    row = await pool.fetchrow(
        """
        SELECT 1 FROM pg_indexes
        WHERE tablename = 'symbol_nodes'
          AND indexdef ILIKE '%UNIQUE%'
          AND indexdef ILIKE '%normalized_label%'
          AND indexdef ILIKE '%NOT archived%'
        LIMIT 1
        """
    )
    return row is not None


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dsn", default=os.environ.get("NMEM_SYM_DB_DSN"))
    ap.add_argument("--apply", action="store_true",
                    help="apply merges + relabel (default: dry-run, writes nothing)")
    ap.add_argument("--show", type=int, default=40, help="merge groups to print")
    args = ap.parse_args()
    if not args.dsn:
        ap.error("no DSN: set NMEM_SYM_DB_DSN or pass --dsn")
    dry_run = not args.apply

    pool = await asyncpg.create_pool(_norm_dsn(args.dsn), min_size=1, max_size=3)
    try:
        rows = await pool.fetch(
            "SELECT id, label, node_type, groundedness "
            "FROM symbol_nodes WHERE NOT archived"
        )
        print(f"Active nodes: {len(rows)}")

        # Group by (v2 key, type).
        groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
        relabel = 0  # nodes whose stored normalized_label would change
        for r in rows:
            v2 = _v2(r["label"])
            groups[(v2, r["node_type"])].append(
                {"id": r["id"], "label": r["label"], "type": r["node_type"],
                 "ground": r["groundedness"], "v2": v2}
            )

        collision_groups = {k: v for k, v in groups.items() if len(v) > 1}
        merges: list[tuple[dict, dict]] = []  # (keeper, loser)
        for members in collision_groups.values():
            members.sort(key=lambda m: (-m["ground"], len(m["label"])))
            keeper = members[0]
            for loser in members[1:]:
                merges.append((keeper, loser))

        print(f"Collision groups (>1 member sharing a v2 key): {len(collision_groups)}")
        print(f"Nodes merged away (archived): {len(merges)}")

        print(f"\n=== {min(args.show, len(collision_groups))} of {len(collision_groups)} "
              f"merge groups (review: all should be pure case/sep/whitespace variants) ===")
        for members in list(collision_groups.values())[: args.show]:
            keeper = members[0]
            others = " | ".join(f"{m['label']!r}(g={m['ground']})" for m in members[1:])
            print(f"  keep {keeper['label']!r}(g={keeper['ground']},{keeper['type']}) "
                  f"<- {others}   [key={keeper['v2']!r}]")

        # Preflight: would relabeling any survivor to its v2 key collide with
        # an ARCHIVED row that still holds that (normalized_label, node_type)
        # under the current non-partial unique index? Survivors have unique v2
        # keys among themselves, so active-vs-active can't collide; only stale
        # archived keys can. If this count is >0 we need the partial index
        # (+ ON CONFLICT WHERE NOT archived) before apply; if 0, the current
        # index is safe for this backfill.
        arch = await pool.fetch(
            "SELECT normalized_label, node_type FROM symbol_nodes WHERE archived"
        )
        archived_keys = {(r["normalized_label"], r["node_type"]) for r in arch}
        survivor_keys = set(groups.keys())  # (v2, type) — one survivor each
        colliding = sorted(survivor_keys & archived_keys)
        print(f"\nArchived rows: {len(arch)}")
        print(f"Survivor v2 keys that collide with an archived key: {len(colliding)}")
        for k in colliding[:20]:
            print(f"    {k!r}")

        if dry_run:
            print("\n[DRY RUN] no changes applied. Re-run with --apply (write DSN, "
                  "quiescent DB, partial index present) to execute.")
            return

        # ---- APPLY ----
        if not await _partial_index_exists(pool):
            raise SystemExit(
                "REFUSING to apply: the partial unique index on "
                "(normalized_label, node_type) WHERE NOT archived is missing. "
                "Run the migration first (see docs/investigation-dedup-analogy-waste.md)."
            )
        # Survivor (keeper) id -> final v2 key, one per (v2, type) group.
        survivors = []  # (id, v2_key)
        for (v2, ntype), members in groups.items():
            keeper = min(members, key=lambda m: (-m["ground"], len(m["label"]))) \
                if len(members) > 1 else members[0]
            survivors.append((keeper["id"], v2))

        async with pool.acquire() as conn:
            async with conn.transaction():
                for keeper, loser in merges:
                    await cluster.merge_nodes(conn, keeper["id"], loser["id"], dry_run=False)

                # Relabel survivors to their v2 key in TWO passes via a temp
                # table. A single-pass, group-by-group relabel transiently
                # violates the unique index: v1->v2 is a permutation, so a node
                # not yet relabeled can still hold a key another group is about
                # to claim (e.g. "linkedin post" while "LinkedIn post" -> "linked
                # in post" hasn't moved yet). Pass 1 parks every survivor at a
                # guaranteed-unique temp key ('v2tmp:'||id); pass 2 then assigns
                # final keys with no live key to collide against.
                await conn.execute(
                    "CREATE TEMP TABLE _relabel (id BIGINT PRIMARY KEY, nl TEXT NOT NULL) "
                    "ON COMMIT DROP"
                )
                await conn.copy_records_to_table("_relabel", records=survivors)
                await conn.execute(
                    "UPDATE symbol_nodes s SET normalized_label = 'v2tmp:' || s.id "
                    "FROM _relabel r WHERE s.id = r.id AND s.normalized_label IS DISTINCT FROM r.nl"
                )
                await conn.execute(
                    "UPDATE symbol_nodes s SET normalized_label = r.nl, updated_at = NOW() "
                    "FROM _relabel r WHERE s.id = r.id AND s.normalized_label IS DISTINCT FROM r.nl"
                )
        print(f"\nAPPLIED: merged {len(merges)} nodes, relabeled survivors to v2.")
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
