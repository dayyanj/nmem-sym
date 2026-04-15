"""
Integration benchmark: compare LLM answers with and without symbol augmentation.

Tests 5 temporal reasoning + 5 cross-agent synthesis questions.

Usage:
    CUDA_VISIBLE_DEVICES="" python -m nmem_sym.bench
"""
import asyncio
import json
import logging

import asyncpg
import httpx
from sentence_transformers import SentenceTransformer

from nmem_sym import config
from nmem_sym.activation import spread_activation, format_symbol_context
from nmem_sym.graph import graph_stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

TEST_QUESTIONS = [
    # Temporal reasoning
    {"id": "T1", "category": "temporal",
     "question": "How has the hypertension treatment threshold changed over time?",
     "expected_keywords": ["140/90", "130/80", "ACC/AHA", "lowered"]},
    {"id": "T2", "category": "temporal",
     "question": "What was the sequence of events regarding metformin prescribing changes?",
     "expected_keywords": ["recall", "NDMA", "extended-release", "immediate-release"]},
    {"id": "T3", "category": "temporal",
     "question": "How have opioid prescribing guidelines changed?",
     "expected_keywords": ["7 days", "3 days", "DEA", "PDMP"]},
    {"id": "T4", "category": "temporal",
     "question": "Track the evolution of diabetes second-line therapy recommendations.",
     "expected_keywords": ["sulfonylureas", "GLP-1", "semaglutide", "liraglutide"]},
    {"id": "T5", "category": "temporal",
     "question": "What changes occurred in drug interaction severity classifications?",
     "expected_keywords": ["lisinopril", "potassium", "MODERATE", "SEVERE", "hyperkalemia"]},
    # Cross-agent synthesis
    {"id": "C1", "category": "cross-agent",
     "question": "What do we know about the Friday discharge readmission pattern? Which departments have observed it?",
     "expected_keywords": ["Friday", "readmission", "weekend", "pharmacy", "follow-up"]},
    {"id": "C2", "category": "cross-agent",
     "question": "Describe the Bactrim allergy incident - what did treatment prescribe and what did pharmacy flag?",
     "expected_keywords": ["Bactrim", "sulfa", "allergy", "nitrofurantoin", "blocked"]},
    {"id": "C3", "category": "cross-agent",
     "question": "What was the response to the metformin recall across different teams?",
     "expected_keywords": ["recall", "NDMA", "pharmacy", "treatment", "switch"]},
    {"id": "C4", "category": "cross-agent",
     "question": "How was the diabetic readmission case handled across departments?",
     "expected_keywords": ["readmission", "DKA", "insulin", "pharmacy", "discharge", "social work"]},
    {"id": "C5", "category": "cross-agent",
     "question": "What safety systems and cross-department protocols are in place for medication conflicts?",
     "expected_keywords": ["allergy", "interaction", "pharmacy", "blocked", "safety"]},
]


async def nmem_search(pool: asyncpg.Pool, query_embedding: list[float], top_k: int = 5) -> list[dict]:
    """Simulate nmem search via vector similarity on LTM."""
    rows = await pool.fetch(
        """
        SELECT id, content, agent_id, key,
               1 - (embedding <=> $1::vector) AS score
        FROM nmem_long_term_memory
        ORDER BY embedding <=> $1::vector
        LIMIT $2
        """,
        json.dumps(query_embedding),
        top_k,
    )
    return [dict(r) for r in rows]


def format_nmem_context(results: list[dict]) -> str:
    parts = []
    for i, r in enumerate(results):
        parts.append(f"[Memory {i+1} from {r['agent_id']}]\n{r['content']}")
    return "\n\n".join(parts)


async def ask_llm(client: httpx.AsyncClient, question: str, context: str) -> str:
    prompt = f"""You are a healthcare AI assistant with access to clinical memory.
Answer the question based on the context provided. Be specific and factual.

Context:
{context}

Question: {question}

Answer:"""
    try:
        resp = await client.post(
            f"{config.VLLM_BACKENDS[0]}/chat/completions",
            json={
                "model": config.VLLM_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 512,
                "chat_template_kwargs": {"enable_thinking": True},
            },
            timeout=120.0,
        )
        resp.raise_for_status()
        msg = resp.json()["choices"][0]["message"]
        return msg.get("content") or ""
    except Exception as e:
        log.error(f"LLM call failed: {e}")
        return f"[ERROR: {e}]"


def score_answer(answer: str, expected: list[str]) -> tuple[float, list[str], list[str]]:
    answer_lower = answer.lower()
    found = [kw for kw in expected if kw.lower() in answer_lower]
    missed = [kw for kw in expected if kw.lower() not in answer_lower]
    return len(found) / len(expected) if expected else 0, found, missed


async def run_bench():
    pool = await asyncpg.create_pool(config.DB_DSN)
    embedder = SentenceTransformer(config.EMBED_MODEL, device="cpu")

    stats = await graph_stats(pool)
    log.info(f"Graph: {stats['nodes']} nodes, {stats['edges']} edges ({stats['archived']} archived)")

    results_without = []
    results_with = []

    async with httpx.AsyncClient() as client:
        for q in TEST_QUESTIONS:
            log.info(f"\n{'='*60}")
            log.info(f"[{q['id']}] ({q['category']}) {q['question']}")

            emb = embedder.encode(q["question"]).tolist()

            # nmem search
            nmem_results = await nmem_search(pool, emb, top_k=5)
            nmem_context = format_nmem_context(nmem_results)

            # Symbol activation (with relevance filtering)
            activation = await spread_activation(pool, emb, q["question"])
            symbol_context = format_symbol_context(activation, min_activation=0.10, max_symbols=8)
            log.info(f"  nmem: {len(nmem_results)} results, symbols: {activation.total_nodes} nodes ({activation.elapsed_ms:.1f}ms)")

            if symbol_context:
                sym_lines = symbol_context.count("\n")
                log.info(f"  Symbol context: {sym_lines} items (filtered from {activation.total_nodes} activated)")

            # WITHOUT symbols
            answer_without = await ask_llm(client, q["question"], nmem_context)
            score_w, found_w, missed_w = score_answer(answer_without, q["expected_keywords"])

            # WITH symbols
            combined = nmem_context + ("\n\n" + symbol_context if symbol_context else "")
            answer_with = await ask_llm(client, q["question"], combined)
            score_s, found_s, missed_s = score_answer(answer_with, q["expected_keywords"])

            log.info(f"  WITHOUT: {score_w:.0%} (found={found_w}, missed={missed_w})")
            log.info(f"  WITH:    {score_s:.0%} (found={found_s}, missed={missed_s})")

            results_without.append({"id": q["id"], "category": q["category"], "score": score_w})
            results_with.append({"id": q["id"], "category": q["category"], "score": score_s})

    # Summary
    log.info(f"\n\n{'='*60}")
    log.info(f"BENCHMARK RESULTS")
    log.info(f"{'='*60}")
    log.info(f"Graph: {stats['nodes']} nodes, {stats['edges']} edges")

    for cat in ["temporal", "cross-agent"]:
        wo = [r for r in results_without if r["category"] == cat]
        wi = [r for r in results_with if r["category"] == cat]
        avg_wo = sum(r["score"] for r in wo) / len(wo)
        avg_wi = sum(r["score"] for r in wi) / len(wi)
        log.info(f"\n  {cat}:")
        log.info(f"    Without: {avg_wo:.0%}")
        log.info(f"    With:    {avg_wi:.0%}")
        log.info(f"    Delta:   {avg_wi - avg_wo:+.0%}")

    all_wo = sum(r["score"] for r in results_without) / len(results_without)
    all_wi = sum(r["score"] for r in results_with) / len(results_with)
    log.info(f"\n  Overall:")
    log.info(f"    Without: {all_wo:.0%}")
    log.info(f"    With:    {all_wi:.0%}")
    log.info(f"    Delta:   {all_wi - all_wo:+.0%}")

    # Per-question detail
    log.info(f"\n  Per-question:")
    for wo, wi in zip(results_without, results_with):
        delta = wi["score"] - wo["score"]
        marker = "+" if delta > 0 else ("-" if delta < 0 else "=")
        log.info(f"    {wo['id']}: {wo['score']:.0%} → {wi['score']:.0%} ({marker})")

    await pool.close()


if __name__ == "__main__":
    asyncio.run(run_bench())
