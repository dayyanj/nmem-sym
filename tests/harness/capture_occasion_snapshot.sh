#!/usr/bin/env bash
# Capture a CONSISTENT, FROZEN snapshot of ONE agent's occasion stores for S1 source-monitoring replay.
#
# Source-monitoring S1 replays the evidence collector against an IMMUTABLE copy of an agent's occasion
# tables — NOT the live DB (a live read is not reproducible, and `created_at <= T` does not reconstruct
# historical state). This script pg_dumps the three occasion tables from a source agent DB into a fresh
# ISOLATED target DB and writes a manifest. pg_dump is read-only on the source.
#
# For a single-tenant agent DB the whole tables are that one owner's data; the collector still
# owner-scopes at query time, so the snapshot may safely carry everything in those tables.
#
# Usage:
#   capture_occasion_snapshot.sh <SRC_DSN> <DST_DSN> <OWNER> [CUTOFF_ISO] [EMBEDDING_VERSION]
#
# SRC_DSN  read-only source (the agent's live Postgres)         e.g. postgresql://user@host:5432/nmem
# DST_DSN  an EMPTY, ISOLATED target DB (created by you)        e.g. postgresql://nmem:throwaway@127.0.0.1:55433/snap
# OWNER    the agent's effective owner id (for the manifest)    e.g. michelle
# CUTOFF   ISO timestamp the snapshot represents (default: now in UTC, recorded, not enforced)
#
# Emits the manifest JSON on stdout. Refuses to run if SRC == DST.
set -euo pipefail

SRC="${1:?source DSN required}"
DST="${2:?target (isolated) DSN required}"
OWNER="${3:?owner id required}"
CUTOFF="${4:-$(date -u +%Y-%m-%dT%H:%M:%SZ)}"
EMBED_VER="${5:-unknown}"

if [ "$SRC" = "$DST" ]; then
  echo "refusing: SRC and DST are identical — DST must be a fresh, isolated database" >&2
  exit 2
fi

TABLES=(chat_messages symbol_episodes symbol_interaction_events)

# Preflight SRC: every required table must exist (so we never emit a success-looking manifest for a
# partial capture). to_regclass returns NULL for a missing table.
for t in "${TABLES[@]}"; do
  present=$(psql -tAX -v ON_ERROR_STOP=1 "$SRC" -c "SELECT to_regclass('public.$t') IS NOT NULL")
  if [ "$present" != "t" ]; then
    echo "refusing: source is missing required table public.$t" >&2
    exit 3
  fi
done

# Preflight DST emptiness: refuse if the destination ALREADY has any of the occasion tables — that is
# the strongest cheap guard against restoring over a live/populated database (a live DB has these).
for t in "${TABLES[@]}"; do
  exists=$(psql -tAX -v ON_ERROR_STOP=1 "$DST" -c "SELECT to_regclass('public.$t') IS NOT NULL")
  if [ "$exists" = "t" ]; then
    echo "refusing: destination already contains public.$t — DST must be an EMPTY isolated database" >&2
    exit 4
  fi
done

DUMP_ARGS=(--no-owner --no-privileges --no-comments --strict-names)
for t in "${TABLES[@]}"; do DUMP_ARGS+=(-t "public.$t"); done

echo "capturing ${TABLES[*]} from source → target (read-only dump)…" >&2
# --strict-names makes pg_dump fail if any -t pattern matches nothing; ON_ERROR_STOP aborts a partial
# restore; set -o pipefail (set -e above covers it) means a dump failure fails the whole pipe.
pg_dump "${DUMP_ARGS[@]}" "$SRC" | psql -X -v ON_ERROR_STOP=1 "$DST" >/dev/null

# row counts for the manifest (from the TARGET — proves what was captured). A count failure is fatal:
# a missing table here means the restore did not land what we claim.
declare -A COUNTS
for t in "${TABLES[@]}"; do
  COUNTS[$t]=$(psql -tAX -v ON_ERROR_STOP=1 "$DST" -c "SELECT count(*) FROM public.$t")
done

SNAPSHOT_REF="occasion-$(date -u +%Y%m%dT%H%M%SZ)"
cat <<EOF
{
  "owner": "$OWNER",
  "cutoff": "$CUTOFF",
  "snapshot_ref": "$SNAPSHOT_REF",
  "embedding_version": "$EMBED_VER",
  "tables": {
    "chat_messages": ${COUNTS[chat_messages]},
    "symbol_episodes": ${COUNTS[symbol_episodes]},
    "symbol_interaction_events": ${COUNTS[symbol_interaction_events]}
  }
}
EOF

echo "done. Feed the manifest fields into source_monitor_replay.Manifest and call run_s1(DST_DSN, manifest)." >&2
