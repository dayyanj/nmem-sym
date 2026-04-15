"""
Triple extraction from memory entries via LLM.

Domain-agnostic: the caller supplies edge types and an optional domain hint.
Supports round-robin across multiple vLLM backends.

Usage:
    python -m nmem_sym.extract --domain "healthcare" --all
"""
import argparse
import asyncio
import itertools
import json
import logging
import time
from dataclasses import dataclass

import asyncpg
import httpx
from sentence_transformers import SentenceTransformer

from nmem_sym import config
from nmem_sym.graph import normalize_label, upsert_edge, upsert_node, update_firing_thresholds, graph_stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

EXTRACTION_PROMPT = """\
You are a knowledge graph triple extractor.{domain_line}

Given a memory entry, extract structured triples: (subject, edge_type, object).

Rules:
1. Each triple must be factual — only extract what the text states or directly implies.
2. Use canonical entity names (e.g., prefer short, standard names over verbose descriptions).
3. Assign a node_type to each entity: entity | concept | event | property | agent | temporal
4. Assign a confidence score (0.0-1.0) to each triple.
5. Use ONLY these edge types: {edge_types}

Return a JSON object with this exact structure:
{{
  "triples": [
    {{
      "subject": {{"label": "...", "type": "entity"}},
      "edge_type": "causes",
      "object": {{"label": "...", "type": "concept"}},
      "confidence": 0.9
    }}
  ]
}}

If the text contains no extractable triples, return {{"triples": []}}.

Memory entry:
---
{content}
---

Extract all triples from this entry. Return ONLY valid JSON, no other text."""


@dataclass
class Triple:
    subject_label: str
    subject_type: str
    edge_type: str
    object_label: str
    object_type: str
    confidence: float
    source_ltm_id: int


async def extract_triples_llm(
    client: httpx.AsyncClient,
    content: str,
    ltm_id: int,
    backend_url: str,
    *,
    edge_types: set[str] | None = None,
    domain: str | None = None,
    model: str | None = None,
) -> list[Triple]:
    """Call LLM to extract triples from a memory entry.

    Args:
        edge_types: Allowed edge types. Defaults to config.DEFAULT_EDGE_TYPES.
        domain: Optional domain hint injected into the prompt (e.g., "healthcare", "e-commerce").
        model: Model name for the vLLM backend.
    """
    types = edge_types or config.DEFAULT_EDGE_TYPES
    domain_line = f"\nDomain context: {domain}" if domain else ""
    prompt = EXTRACTION_PROMPT.format(
        edge_types=", ".join(sorted(types)),
        content=content,
        domain_line=domain_line,
    )

    t0 = time.monotonic()
    try:
        resp = await client.post(
            f"{backend_url}/chat/completions",
            json={
                "model": model or config.VLLM_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "max_tokens": 2048,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=120.0,
        )
        resp.raise_for_status()
    except Exception as e:
        log.error(f"  LLM call failed for entry {ltm_id}: {e}")
        return []

    elapsed = time.monotonic() - t0
    msg = resp.json()["choices"][0]["message"]
    raw = msg.get("content") or ""
    log.info(f"  LLM response for entry {ltm_id} in {elapsed:.1f}s ({len(raw)} chars)")

    # Parse JSON (handle markdown code blocks)
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        log.error(f"  JSON parse failed for entry {ltm_id}: {e}")
        log.error(f"  Raw response: {raw[:500]}")
        return []

    triples = []
    for t in data.get("triples", []):
        try:
            edge_type = t["edge_type"]
            if edge_type not in types:
                log.warning(f"  Invalid edge_type '{edge_type}' — skipping")
                continue
            triples.append(Triple(
                subject_label=t["subject"]["label"],
                subject_type=t["subject"].get("type", "entity"),
                edge_type=edge_type,
                object_label=t["object"]["label"],
                object_type=t["object"].get("type", "concept"),
                confidence=float(t.get("confidence", 0.5)),
                source_ltm_id=ltm_id,
            ))
        except (KeyError, TypeError) as e:
            log.warning(f"  Malformed triple in entry {ltm_id}: {e}")
            continue

    return triples


async def run_extraction(
    db_dsn: str | None = None,
    limit: int = 10,
    entry_ids: list[int] | None = None,
    edge_types: set[str] | None = None,
    domain: str | None = None,
    backends: list[str] | None = None,
    model: str | None = None,
    source_table: str = "nmem_long_term_memory",
):
    """Extract triples from memory entries with round-robin backends."""
    dsn = db_dsn or config.DB_DSN
    if not dsn:
        raise ValueError("db_dsn required — set NMEM_SYM_DB_DSN or pass explicitly")

    pool = await asyncpg.create_pool(dsn)
    embedder = SentenceTransformer(config.EMBED_MODEL, device="cpu")
    backend_list = backends or config.VLLM_BACKENDS
    types = (edge_types or set()) | config.DEFAULT_EDGE_TYPES

    if not backend_list:
        raise ValueError("No vLLM backends configured — set NMEM_SYM_VLLM_0 or pass backends")

    # Fetch entries
    if entry_ids:
        rows = await pool.fetch(
            f"SELECT id, agent_id, category, key, content, importance, record_type, grounding "
            f"FROM {source_table} WHERE id = ANY($1) ORDER BY id",
            entry_ids,
        )
    else:
        rows = await pool.fetch(
            f"SELECT id, agent_id, category, key, content, importance, record_type, grounding "
            f"FROM {source_table} ORDER BY id LIMIT $1",
            limit,
        )
    entries = [dict(r) for r in rows]
    log.info(f"Entries: {len(entries)}, Backends: {len(backend_list)} (round-robin)")
    log.info(f"Edge types: {len(types)} ({len(types - config.DEFAULT_EDGE_TYPES)} domain-specific)")

    # Pre-load node cache
    node_cache: dict[str, int] = {}
    existing = await pool.fetch("SELECT id, normalized_label, node_type FROM symbol_nodes")
    for row in existing:
        node_cache[f"{row['normalized_label']}:{row['node_type']}"] = row["id"]

    total_triples = 0
    total_nodes = 0
    total_edges = 0
    t_start = time.monotonic()

    backend_cycle = itertools.cycle(backend_list)
    async with httpx.AsyncClient() as client:
        for batch_start in range(0, len(entries), len(backend_list)):
            batch = entries[batch_start:batch_start + len(backend_list)]
            tasks = []
            for entry in batch:
                backend = next(backend_cycle)
                tasks.append(_extract_one(
                    client, entry, backend, batch_start + len(tasks) + 1, len(entries),
                    edge_types=types, domain=domain, model=model,
                ))

            results = await asyncio.gather(*tasks, return_exceptions=True)

            for entry, result in zip(batch, results):
                if isinstance(result, Exception):
                    log.error(f"  Failed for entry {entry['id']}: {result}")
                    continue

                agent = entry.get("agent_id")
                for t in result:
                    cache_key_s = f"{normalize_label(t.subject_label)}:{t.subject_type}"
                    cache_key_o = f"{normalize_label(t.object_label)}:{t.object_type}"

                    if cache_key_s not in node_cache:
                        emb = embedder.encode(t.subject_label).tolist()
                        nid = await upsert_node(pool, t.subject_label, t.subject_type, emb, entry["id"], agent)
                        node_cache[cache_key_s] = nid
                        total_nodes += 1

                    if cache_key_o not in node_cache:
                        emb = embedder.encode(t.object_label).tolist()
                        nid = await upsert_node(pool, t.object_label, t.object_type, emb, entry["id"], agent)
                        node_cache[cache_key_o] = nid
                        total_nodes += 1

                    await upsert_edge(pool, node_cache[cache_key_s], node_cache[cache_key_o],
                                      t.edge_type, t.confidence, entry["id"], agent)
                    total_edges += 1
                total_triples += len(result)

    await update_firing_thresholds(pool)
    elapsed = time.monotonic() - t_start
    stats = await graph_stats(pool)

    log.info(f"\n=== Extraction Complete ({elapsed:.1f}s) ===")
    log.info(f"  Triples: {total_triples}, New nodes: {total_nodes}, New edges: {total_edges}")
    log.info(f"  Graph: {stats['nodes']} nodes, {stats['edges']} edges ({stats['archived']} archived)")

    await pool.close()


async def _extract_one(client, entry, backend_url, index, total, *, edge_types, domain, model):
    """Extract triples from one entry."""
    host = backend_url.split("//")[1].split("/")[0]
    log.info(f"\n--- Entry {index}/{total}: #{entry['id']} ({entry.get('agent_id', '?')}) → {host} ---")
    log.info(f"  Key: {entry.get('key', '?')}")

    triples = await extract_triples_llm(
        client, entry["content"], entry["id"], backend_url,
        edge_types=edge_types, domain=domain, model=model,
    )
    log.info(f"  Extracted {len(triples)} triples")
    for t in triples:
        log.info(f"    [{t.subject_label}] --{t.edge_type}--> [{t.object_label}] (conf={t.confidence:.2f})")
    return triples


def main():
    parser = argparse.ArgumentParser(description="Extract triples from memory entries")
    parser.add_argument("--limit", type=int, default=10, help="Number of entries")
    parser.add_argument("--all", action="store_true", help="Process all entries")
    parser.add_argument("--ids", type=str, help="Comma-separated entry IDs")
    parser.add_argument("--domain", type=str, help="Domain hint for extraction prompt")
    parser.add_argument("--db-dsn", type=str, help="Database DSN")
    args = parser.parse_args()

    entry_ids = [int(x) for x in args.ids.split(",")] if args.ids else None
    limit = 10000 if args.all else args.limit
    asyncio.run(run_extraction(
        db_dsn=args.db_dsn,
        limit=limit,
        entry_ids=entry_ids,
        domain=args.domain,
    ))


if __name__ == "__main__":
    main()
