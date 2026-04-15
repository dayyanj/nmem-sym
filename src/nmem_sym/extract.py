"""
Triple extraction from nmem LTM entries via vLLM.

Supports round-robin across multiple backends for parallel throughput.

Usage:
    python -m nmem_sym.extract [--limit N] [--all]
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
You are a knowledge graph triple extractor for a healthcare domain.

Given a clinical memory entry, extract structured triples: (subject, edge_type, object).

Rules:
1. Each triple must be factual — only extract what the text states or directly implies.
2. Use canonical entity names (e.g., "Metformin" not "metformin HCl 500mg").
3. Assign a node_type to each entity: entity | concept | event | property | agent | temporal
4. Assign a confidence score (0.0-1.0) to each triple.
5. Use ONLY these edge types: {edge_types}

Return a JSON object with this exact structure:
{{
  "triples": [
    {{
      "subject": {{"label": "...", "type": "entity"}},
      "edge_type": "treats",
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
) -> list[Triple]:
    """Call vLLM to extract triples from a memory entry."""
    prompt = EXTRACTION_PROMPT.format(
        edge_types=", ".join(sorted(config.VALID_EDGE_TYPES)),
        content=content,
    )

    t0 = time.monotonic()
    try:
        resp = await client.post(
            f"{backend_url}/chat/completions",
            json={
                "model": config.VLLM_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "max_tokens": 2048,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=120.0,
        )
        resp.raise_for_status()
    except Exception as e:
        log.error(f"  LLM call failed for LTM {ltm_id}: {e}")
        return []

    elapsed = time.monotonic() - t0
    msg = resp.json()["choices"][0]["message"]
    raw = msg.get("content") or ""
    log.info(f"  LLM response for LTM {ltm_id} in {elapsed:.1f}s ({len(raw)} chars)")

    # Parse JSON from response (handle markdown code blocks)
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        log.error(f"  JSON parse failed for LTM {ltm_id}: {e}")
        log.error(f"  Raw response: {raw[:500]}")
        return []

    triples = []
    for t in data.get("triples", []):
        try:
            edge_type = t["edge_type"]
            if edge_type not in config.VALID_EDGE_TYPES:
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
            log.warning(f"  Malformed triple in LTM {ltm_id}: {e}")
            continue

    return triples


async def run_extraction(limit: int = 10, entry_ids: list[int] | None = None):
    """Extract triples from LTM entries with round-robin backends."""
    pool = await asyncpg.create_pool(config.DB_DSN)
    embedder = SentenceTransformer(config.EMBED_MODEL, device="cpu")

    # Fetch entries
    if entry_ids:
        rows = await pool.fetch(
            "SELECT id, agent_id, category, key, content, importance, record_type, grounding "
            "FROM nmem_long_term_memory WHERE id = ANY($1) ORDER BY id",
            entry_ids,
        )
    else:
        rows = await pool.fetch(
            "SELECT id, agent_id, category, key, content, importance, record_type, grounding "
            "FROM nmem_long_term_memory ORDER BY id LIMIT $1",
            limit,
        )
    entries = [dict(r) for r in rows]
    backends = [b for b in config.VLLM_BACKENDS]
    log.info(f"Entries: {len(entries)}, Backends: {len(backends)} (round-robin)")

    # Pre-load node cache
    node_cache: dict[str, int] = {}
    existing = await pool.fetch("SELECT id, normalized_label, node_type FROM symbol_nodes")
    for row in existing:
        node_cache[f"{row['normalized_label']}:{row['node_type']}"] = row["id"]

    total_triples = 0
    total_nodes = 0
    total_edges = 0
    t_start = time.monotonic()

    backend_cycle = itertools.cycle(backends)
    async with httpx.AsyncClient() as client:
        for batch_start in range(0, len(entries), len(backends)):
            batch = entries[batch_start:batch_start + len(backends)]
            tasks = []
            for entry in batch:
                backend = next(backend_cycle)
                tasks.append(_extract_one(client, entry, backend, batch_start + len(tasks) + 1, len(entries)))

            results = await asyncio.gather(*tasks, return_exceptions=True)

            for entry, result in zip(batch, results):
                if isinstance(result, Exception):
                    log.error(f"  Failed for LTM {entry['id']}: {result}")
                    continue

                agent = entry["agent_id"]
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


async def _extract_one(client, entry, backend_url, index, total):
    """Extract triples from one entry."""
    host = backend_url.split("//")[1].split("/")[0]
    log.info(f"\n--- Entry {index}/{total}: LTM {entry['id']} ({entry['agent_id']}) → {host} ---")
    log.info(f"  Key: {entry['key']}")

    triples = await extract_triples_llm(client, entry["content"], entry["id"], backend_url)
    log.info(f"  Extracted {len(triples)} triples")
    for t in triples:
        log.info(f"    [{t.subject_label}] --{t.edge_type}--> [{t.object_label}] (conf={t.confidence:.2f})")
    return triples


def main():
    parser = argparse.ArgumentParser(description="Extract triples from nmem LTM entries")
    parser.add_argument("--limit", type=int, default=10, help="Number of LTM entries")
    parser.add_argument("--all", action="store_true", help="Process all entries")
    parser.add_argument("--ids", type=str, help="Comma-separated LTM IDs to process")
    args = parser.parse_args()

    entry_ids = [int(x) for x in args.ids.split(",")] if args.ids else None
    limit = 1000 if args.all else args.limit
    asyncio.run(run_extraction(limit=limit, entry_ids=entry_ids))


if __name__ == "__main__":
    main()
