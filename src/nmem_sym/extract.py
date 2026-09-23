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
import weakref

from nmem_sym.viz_events import viz_emit, viz_llm, viz_record_usage, REGION_TEMPORAL
from nmem_sym.drive_events import drive_emit
from dataclasses import dataclass

import asyncpg
import httpx

from nmem_sym import config
from nmem_sym.graph import normalize_label, upsert_edge, upsert_node, add_node_source, update_firing_thresholds, graph_stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


# Per-event-loop semaphores guarding LLM concurrency across all
# extract_triples_llm callers. Lazy-init because asyncio.Semaphore is bound
# to the loop it's first awaited under — a single module-level semaphore
# breaks when called from multiple loops in the same process (test runners
# that create fresh loops per case, repeated asyncio.run() jobs, daemons
# that restart their loop). WeakKeyDictionary lets the entry drop when the
# loop is garbage-collected. Caught by codex peer review.
#
# When EXTRACT_MAX_PARALLEL <= 0 the guard is skipped entirely. Added 0.5.0.1
# to address production reports of "All connection attempts failed" under
# bursty parallel extraction.
_extract_semaphores: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = (
    weakref.WeakKeyDictionary()
)


def _get_extract_semaphore() -> asyncio.Semaphore | None:
    if config.settings.extract_max_parallel <= 0:
        return None
    loop = asyncio.get_running_loop()
    sem = _extract_semaphores.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(config.settings.extract_max_parallel)
        _extract_semaphores[loop] = sem
    return sem

# 0.7.0 Stage B — Paragraph-boundary chunking for multi-turn extraction.
#
# When content is too large for a single LLM call to extract without
# truncating the JSON response mid-triple, we chunk on paragraph
# boundaries (double-newline) and extract per chunk. Paragraph
# boundaries preserve semantic coherence — the LLM sees complete
# thoughts rather than half-sentences.
#
# The dedup contract is offloaded to upsert_edge's ON CONFLICT logic:
# if two adjacent chunks both mention the same (A, causes, B), the
# second write increments groundedness, which is *good* signal.

import re as _re

# The agent's OWN self-references are NOT domain knowledge and must not become graph nodes — they
# drive self-referential curiosity echoes. Two families:
#   1. goal/pursuit refs ("goal #171", "pursued goal #208", "pursuit of goal #17") — near-identical
#      reference nodes whose ~0.9 mutual similarity spawns more same-topic goals.
#   2. the self-model's own assessment STATEMENTS ("I have sparse coverage of X", "I'm good at
#      predicting Y", "I struggle with Z") — the self-model owns these; re-extracting journaled
#      copies duplicates them and feeds the coverage-of-coverage regress.
# Family 2 is matched by the self-model's ACTUAL templates (not a blanket "I " prefix, which would
# eat real entities like "I Ching" / "I Am Legend" / "I Have a Dream") — see self_model.py.
_SELF_REF_RE = _re.compile(
    r"^\s*(?:pursued\s+)?goal\s*#\s*\d+\s*$"           # "goal #171", "pursued goal #208"
    r"|^\s*pursuit(?:\s+of\s+goal\s*#\s*\d+)?\s*$"      # "pursuit", "pursuit of goal #17"
    # The EXACT self-model label templates (self_model.py) — matched precisely so contracted
    # titles like "I'm Not There" / "I've Got You Under My Skin" are NOT mistaken for self-refs.
    r"|^\s*I\s+have\s+(?:dense\s+knowledge|sparse\s+coverage|very\s+few\s+nodes)\b"  # coverage
    r"|^\s*I['’]m\s+(?:good\s+at\s+predicting|fixated\s+on|neglecting)\b"            # capability/attention
    r"|^\s*I\s+struggle\s+with\b",                                                    # limitation
    _re.IGNORECASE,
)


def _is_self_reference(label) -> bool:
    """True if a node label is the agent's own goal/pursuit reference (not domain knowledge).
    Non-string labels (malformed LLM output, e.g. an int) are NOT self-references — return False
    rather than let re.match raise and abort the whole extraction run at the filter step."""
    return isinstance(label, str) and bool(_SELF_REF_RE.match(label))


def _triple_is_self_ref(t) -> bool:
    """A Triple (accepted) with a goal/pursuit self-reference at either endpoint."""
    return _is_self_reference(getattr(t, "subject_label", "")) or _is_self_reference(getattr(t, "object_label", ""))


def _proposal_is_self_ref(r: dict) -> bool:
    """A rejected edge-type proposal (dict) with a self-reference at either endpoint — filtered too,
    so auto-promotion (dreamstate) can't replay the pollution back into the graph."""
    td = r.get("triple_data") or {}
    return (_is_self_reference((td.get("subject") or {}).get("label"))
            or _is_self_reference((td.get("object") or {}).get("label")))


def _split_paragraphs(content: str) -> list[str]:
    """Split content into paragraphs on blank-line boundaries.

    Preserves paragraph internal structure (single newlines stay).
    Filters empty paragraphs from the result.
    """
    parts = _re.split(r"\n\s*\n", content.strip())
    return [p.strip() for p in parts if p.strip()]


def _split_sentences(paragraph: str) -> list[str]:
    """Last-resort splitter for oversized single paragraphs.

    Splits on `.`, `!`, `?` followed by whitespace + capital letter.
    Not perfect (misses "e.g." style abbreviations, dialog quotes)
    but the common case is prose where naive splitting suffices.
    """
    sentences = _re.split(r"(?<=[.!?])\s+(?=[A-Z])", paragraph.strip())
    return [s.strip() for s in sentences if s.strip()]


def chunk_by_paragraphs(
    content: str,
    max_chars: int | None = None,
) -> list[str]:
    """Chunk content on paragraph boundaries, capping per-chunk size.

    Greedy accumulation: add paragraphs to the current chunk until
    the next paragraph would push the chunk past max_chars, then
    start a new chunk. Pathological single paragraphs above max_chars
    get sentence-split as a fallback.

    Args:
        content: Source text.
        max_chars: Target maximum chars per chunk. Falls back to
            config.settings.extract_chunk_max_chars when None.

    Returns:
        List of chunk strings. Empty input → empty list. All chunks
        preserve paragraph internal structure (no fragmentation).
    """
    from nmem_sym import config as _cfg
    cap = max_chars if max_chars is not None else _cfg.settings.extract_chunk_max_chars
    if not content or not content.strip():
        return []

    paragraphs = _split_paragraphs(content)
    if not paragraphs:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for para in paragraphs:
        para_len = len(para)

        # Fallback path: paragraph too large for a single chunk on its own.
        # Flush anything in the current chunk, then split the paragraph
        # by sentences and greedily fill chunks from those.
        if para_len > cap:
            if current:
                chunks.append("\n\n".join(current))
                current = []
                current_len = 0
            sentences = _split_sentences(para)
            # If the "sentences" collapse into one big blob still above
            # cap (no punctuation found), fall through to hard-split.
            # This is the absolute last resort — one ugly chunk is
            # better than losing content entirely.
            if not sentences or (
                len(sentences) == 1 and len(sentences[0]) > cap
            ):
                for i in range(0, para_len, cap):
                    chunks.append(para[i : i + cap])
                continue
            sent_current: list[str] = []
            sent_len = 0
            for sent in sentences:
                sl = len(sent)
                # An individual sentence still above cap → hard-split
                # it and flush.
                if sl > cap:
                    if sent_current:
                        chunks.append(" ".join(sent_current))
                        sent_current = []
                        sent_len = 0
                    for i in range(0, sl, cap):
                        chunks.append(sent[i : i + cap])
                    continue
                if sent_current and sent_len + sl + 1 > cap:
                    chunks.append(" ".join(sent_current))
                    sent_current = [sent]
                    sent_len = sl
                else:
                    sent_current.append(sent)
                    sent_len += sl + 1
            if sent_current:
                chunks.append(" ".join(sent_current))
            continue

        # Normal path: fits in a chunk.
        # +2 accounts for the "\n\n" joiner between paragraphs.
        if current and current_len + para_len + 2 > cap:
            chunks.append("\n\n".join(current))
            current = [para]
            current_len = para_len
        else:
            current.append(para)
            current_len += para_len + 2

    if current:
        chunks.append("\n\n".join(current))

    return chunks


EXTRACTION_PROMPT = """\
You are a knowledge graph triple extractor.{domain_line}

Given a memory entry, extract structured triples: (subject, edge_type, object).

Rules:
1. Each triple must be factual — only extract what the text states or directly implies.
2. Use canonical entity names (e.g., prefer short, standard names over verbose descriptions).
3. Assign a node_type to each entity. The SAME label must always receive
   the SAME type — graph deduplication and groundedness accumulation
   depend on (label, type) being stable across extractions. Definitions:

   - entity:   concrete nameable things, including specific instances
               (e.g. "Skyrme field", "Hubble telescope", "exp_abc123",
               the general noun "experiment", "patient", "transaction")
   - concept:  abstract ideas, theoretical constructs, properties of
               nature (e.g. "gravity", "phase symmetry", "renormalisation",
               "stability", "diabetes")
   - event:    a happening at a specific time
               (e.g. "the 2017 LIGO detection", "the merger event")
   - property: a measurable attribute or numeric parameter
               (e.g. "mass = 1.04", "omega_fraction", "fitness score",
               "blood pressure")
   - agent:    humans, organisations, AI systems
               (e.g. "Einstein", "phase8-orchestrator", "FDA")
   - temporal: dates, time intervals, ordered sequences
               (e.g. "2026-06-03", "phase 5", "Q1 2024")

   When a label could fit several types, pick the one it most naturally
   IS as a standalone noun. General nouns ("experiment", "particle") are
   entity, not event/concept. Numeric facts ("m=1.04") are property,
   not concept.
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

# 0.5.0 substrate fix: causal-biased prompt. Used in place of EXTRACTION_PROMPT
# when config.settings.extraction_bias_causal is true (default). The structural rules
# match the base prompt verbatim; only the edge-type guidance differs.
#
# Rationale (.dev-notes/0.5.0-implementation-plan.md): the flat list in the base
# prompt biases the LLM toward `related_to` as the safe default, producing
# graphs that are >98% topological. Both hypothesis generation and prediction
# consume that starved substrate. This prompt makes the preference order
# explicit and demotes `related_to` to last-resort.
EXTRACTION_PROMPT_CAUSAL_BIAS = """\
You are a knowledge graph triple extractor.{domain_line}

Given a memory entry, extract structured triples: (subject, edge_type, object).

Rules:
1. Each triple must be factual — only extract what the text states or directly implies.
2. Use canonical entity names (e.g., prefer short, standard names over verbose descriptions).
3. Assign a node_type to each entity. The SAME label must always receive
   the SAME type — graph deduplication and groundedness accumulation
   depend on (label, type) being stable across extractions. Definitions:

   - entity:   concrete nameable things, including specific instances
               (e.g. "Skyrme field", "Hubble telescope", "exp_abc123",
               the general noun "experiment", "patient", "transaction")
   - concept:  abstract ideas, theoretical constructs, properties of
               nature (e.g. "gravity", "phase symmetry", "renormalisation",
               "stability", "diabetes")
   - event:    a happening at a specific time
               (e.g. "the 2017 LIGO detection", "the merger event")
   - property: a measurable attribute or numeric parameter
               (e.g. "mass = 1.04", "omega_fraction", "fitness score",
               "blood pressure")
   - agent:    humans, organisations, AI systems
               (e.g. "Einstein", "phase8-orchestrator", "FDA")
   - temporal: dates, time intervals, ordered sequences
               (e.g. "2026-06-03", "phase 5", "Q1 2024")

   When a label could fit several types, pick the one it most naturally
   IS as a standalone noun. General nouns ("experiment", "particle") are
   entity, not event/concept. Numeric facts ("m=1.04") are property,
   not concept.
4. Assign a confidence score (0.0-1.0) to each triple.

5. Edge type selection (in order of preference). When a triple could fit
   multiple categories, prefer the HIGHER category. "A causes B (because
   mechanism)" beats "A is related_to B".

   (1) CAUSAL edges — use when the text states or directly implies a
       mechanism, causal influence, or condition-dependent outcome:
         {causal_types}
       You MUST supply a "mechanism" field for any causal edge — see the
       causal addendum below. If you cannot supply a mechanism drawn from
       the text, do NOT use a causal edge type; fall back to
       "correlates_with" instead.

   (2) MECHANISM / THEORETICAL edges — use when the text describes
       structural correlation, theoretical relationship, or evidential
       contradiction:
         {mechanism_types}

   (3) STRUCTURAL edges — use for taxonomic, compositional, or
       observational facts the text explicitly states:
         {structural_types}
       Special case for observation/event records: when the text says
       "outcome X happened in run/experiment/event Y", use observed_by
       with X as subject and Y as object — meaning "X was observed by Y".
       This is preferred over correlates_with when one side is the
       observer/recording context rather than a parallel outcome.
       Examples:
         - "qm_exp_42 produced fitness=0.99" →
              (fitness=0.99, observed_by, qm_exp_42)
         - "patient improved on metformin" →
              (improvement, observed_by, patient_case)
       Reserve correlates_with for the case where two outcomes are
       being compared, neither of which is the observer.

   (4) TEMPORAL edges — use only when the text provides temporal ordering:
         {temporal_types}

   (5) ASSOCIATIVE edges — LAST RESORT. Use ONLY when none of the above
       fit and the text genuinely supports nothing more specific:
         {associative_types}
       If you find yourself using `related_to` for more than a small
       minority of triples, re-read the text and look for the underlying
       mechanism or specific relationship.

   Other edges (self-model, procedural) are available but normally only
   apply when the text is itself about reasoning or planning.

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

# CAUSAL_EDGE_TYPES moved to config.py in 0.5.0 so all subsystems share one
# source of truth (hypothesis path-sampler edge weighting in 0.5.1, drives
# pressure map, healthcheck warnings). Re-exported here for backwards
# compatibility — any consumer importing this from extract.py still works.
from nmem_sym.config import CAUSAL_EDGE_TYPES  # noqa: E402

CAUSAL_EXTRACTION_ADDENDUM = """

IMPORTANT — For CAUSAL edge types ({causal_types}), you MUST include these
fields on every triple:
- "mechanism": REQUIRED. Brief description of HOW the cause produces the
  effect, drawn from or paraphrasing the source text. If the text does NOT
  support a mechanism, you cannot use a causal edge type — fall back to
  "correlates_with" or another mechanism/structural edge type.
- "conditions": list of circumstances under which this causal relationship
  holds (empty list [] if always true)
- "causal_strength": "strong" if well-established, "moderate" if likely,
  "weak" if speculative

Example causal triple (notice the mechanism is grounded in observable text):
{{
  "subject": {{"label": "Metformin", "type": "entity"}},
  "edge_type": "causes",
  "object": {{"label": "Lactic acidosis", "type": "concept"}},
  "confidence": 0.7,
  "conditions": ["renal impairment", "high dose"],
  "mechanism": "accumulation due to reduced renal clearance",
  "causal_strength": "moderate"
}}
"""


@dataclass
class Triple:
    subject_label: str
    subject_type: str
    edge_type: str
    object_label: str
    object_type: str
    confidence: float
    source_ltm_id: int
    # Causal metadata (optional — populated for causal edge types)
    conditions: list[str] | None = None       # when does this causal link hold?
    mechanism: str | None = None              # how does the cause produce the effect?
    causal_strength: str | None = None        # "strong" | "moderate" | "weak"


# 0.5.3: pass-2 enrichment prompt for related_to upgrades. The primary
# extraction prompt asks the LLM to propose all triples in one shot;
# many `related_to` triples are produced when the LLM can't commit to
# a stronger relationship in the context of dozens of competing triples.
# Pass-2 revisits each related_to with a focused single-triple prompt
# that lets the LLM concentrate. Gated by EXTRACTION_PASS2_ENRICH (env
# var, default off because it doubles per-entry LLM cost on heavy
# related_to corpora).
PASS2_ENRICH_PROMPT = """\
You previously proposed this triple from the source text:

  ({subject}) --related_to--> ({object})

Source text:
---
{content}
---

Re-read the text. Does it explicitly support a MORE SPECIFIC
relationship between ({subject}) and ({object})? Allowed upgrade
targets, in order of preference:

  CAUSAL    — {causal_types}
              (you MUST supply mechanism drawn from the text)
  MECHANISM — {mechanism_types}
  STRUCTURAL — {structural_types}

If the text supports a CAUSAL upgrade but you cannot quote or
paraphrase a mechanism from the source, do NOT upgrade to causal —
fall back to MECHANISM or keep `related_to`.

Respond with strict JSON (no other text):
{{
  "upgrade": "yes" | "no",
  "new_edge_type": "..." | null,
  "mechanism": "..." | null,
  "explanation": "one sentence"
}}

When in doubt, prefer "no" — `related_to` is correct when the text
genuinely supports nothing more specific."""


def _build_extraction_prompt(
    chunk_content: str,
    types: set[str],
    domain: str | None,
) -> str:
    """Build the LLM prompt for a single chunk of content.

    Extracted for 0.7.0 Stage B — multi-turn extraction chunks the
    input and calls this per chunk, but the prompt structure is
    identical to the pre-Stage-B single-shot path.
    """
    domain_line = f"\nDomain context: {domain}" if domain else ""

    # 0.5.0: when EXTRACTION_BIAS_CAUSAL is set (default), use the
    # category-aware prompt that puts causal/mechanism types ahead of
    # `related_to`. Falls back to the flat-list prompt when set to 0 for
    # benchmark reproducibility.
    if config.settings.extraction_bias_causal:
        prompt = EXTRACTION_PROMPT_CAUSAL_BIAS.format(
            domain_line=domain_line,
            content=chunk_content,
            causal_types=", ".join(sorted(types & config.CAUSAL_EDGE_TYPES)) or "(none active)",
            mechanism_types=", ".join(sorted(types & config.MECHANISM_EDGE_TYPES)) or "(none active)",
            structural_types=", ".join(sorted(types & config.STRUCTURAL_EDGE_TYPES)) or "(none active)",
            temporal_types=", ".join(sorted(types & config.TEMPORAL_EDGE_TYPES)) or "(none active)",
            associative_types=", ".join(sorted(types & config.ASSOCIATIVE_EDGE_TYPES)) or "(none active)",
        )
    else:
        prompt = EXTRACTION_PROMPT.format(
            edge_types=", ".join(sorted(types)),
            content=chunk_content,
            domain_line=domain_line,
        )

    # Append causal metadata instructions when causal edge types are present
    if types & CAUSAL_EDGE_TYPES:
        active_causal = sorted(types & CAUSAL_EDGE_TYPES)
        prompt += CAUSAL_EXTRACTION_ADDENDUM.format(
            causal_types=", ".join(active_causal),
        )

    return prompt


async def extract_triples_llm(
    client: httpx.AsyncClient,
    content: str,
    ltm_id: int,
    backend_url: str,
    *,
    edge_types: set[str] | None = None,
    domain: str | None = None,
    model: str | None = None,
) -> tuple[list[Triple], list[dict], bool]:
    """Call LLM to extract triples from a memory entry.

    Args:
        edge_types: Allowed edge types. Defaults to config.DEFAULT_EDGE_TYPES.
        domain: Optional domain hint injected into the prompt (e.g., "healthcare", "e-commerce").
        model: Model name for the vLLM backend.

    Returns:
        (accepted_triples, rejected_proposals, ok). Rejected proposals are raw dicts
        carrying the full triple payload so the caller can persist them for later
        promotion without losing the subject/object/confidence context. `ok` is False
        when ANY chunk hard-failed (T020) — the run loop then leaves the source memory
        un-logged so it's re-attempted, instead of permanently skipping it on a transient outage.

    0.7.0 Stage B: when EXTRACT_MULTI_TURN_ENABLED is set AND content
    exceeds EXTRACT_CHUNK_THRESHOLD_CHARS, the content is chunked on
    paragraph boundaries and the LLM is called once per chunk. Per-
    chunk failures degrade gracefully — one failed chunk doesn't lose
    triples from the others. The (triples, rejected) return shape is
    unchanged. Dedup responsibility stays with upsert_edge's ON CONFLICT
    logic; overlapping chunks that produce the same triple twice cause
    groundedness to increment.
    """
    types = edge_types or config.DEFAULT_EDGE_TYPES

    # 0.7.0 Stage B: decide single-shot vs multi-turn.
    should_chunk = (
        config.settings.extract_multi_turn_enabled
        and len(content) > config.settings.extract_chunk_threshold_chars
    )

    if should_chunk:
        chunks = chunk_by_paragraphs(content, config.settings.extract_chunk_max_chars)
        log.info(
            "  Multi-turn extraction for entry %d: %d chunks (content=%d chars, threshold=%d)",
            ltm_id, len(chunks), len(content), config.settings.extract_chunk_threshold_chars,
        )
        all_triples: list[Triple] = []
        all_rejected: list[dict] = []
        # T020: track whether EVERY chunk succeeded. A single hard-failed (or unhandled-exception)
        # chunk makes the whole entry's extraction incomplete → don't mark it extracted → retry.
        all_ok = True
        for i, chunk in enumerate(chunks):
            # Belt-and-suspenders around the codex P2 fix in
            # _extract_from_prompt: even if a future edit to
            # _extract_from_prompt introduces a new raise path, the
            # multi-turn dispatch's advertised per-chunk isolation
            # holds. Any per-chunk exception logs and drops that
            # chunk's triples but keeps the loop moving.
            try:
                prompt = _build_extraction_prompt(chunk, types, domain)
                chunk_triples, chunk_rejected, chunk_ok = await _extract_from_prompt(
                    client, prompt, ltm_id, backend_url, model, types,
                    chunk_index=i, chunk_count=len(chunks),
                )
                all_triples.extend(chunk_triples)
                all_rejected.extend(chunk_rejected)
                if not chunk_ok:
                    all_ok = False
            except Exception:
                log.warning(
                    "  Unhandled failure in chunk %d/%d for entry %d — "
                    "chunk dropped, continuing with remaining chunks",
                    i + 1, len(chunks), ltm_id, exc_info=True,
                )
                all_ok = False
                continue
        log.info(
            "  Multi-turn extraction complete for entry %d: %d triples, %d rejected across %d chunks (ok=%s)",
            ltm_id, len(all_triples), len(all_rejected), len(chunks), all_ok,
        )
        return all_triples, all_rejected, all_ok

    # Single-shot path (unchanged behaviour; _extract_from_prompt now carries the ok flag).
    prompt = _build_extraction_prompt(content, types, domain)
    return await _extract_from_prompt(
        client, prompt, ltm_id, backend_url, model, types,
        chunk_index=0, chunk_count=1,
    )


async def _extract_from_prompt(
    client: httpx.AsyncClient,
    prompt: str,
    ltm_id: int,
    backend_url: str,
    model: str | None,
    types: set[str],
    *,
    chunk_index: int = 0,
    chunk_count: int = 1,
) -> tuple[list[Triple], list[dict], bool]:
    """Fire the LLM, parse the JSON response, validate triples.

    Extracted from extract_triples_llm for 0.7.0 Stage B so multi-turn
    can invoke it per chunk. Failures return ([], [], ok=False) so callers
    (the multi-turn dispatch above) can degrade one chunk without
    losing the whole extraction.

    Returns (triples, rejected, ok). `ok` is False ONLY on a hard failure (LLM call raised, JSON
    parse failed, or valid-JSON-of-wrong-shape) — the T020 signal that lets the run loop tell a
    transient failure (retry the source memory) from a genuine empty (mark it extracted, ok=True).

    The chunk_index / chunk_count parameters are logged for
    traceability on multi-turn extractions; on single-shot they
    default to (0, 1) and only slightly change the log output.
    """
    chunk_label = (
        f"entry {ltm_id}" if chunk_count == 1
        else f"entry {ltm_id} chunk {chunk_index + 1}/{chunk_count}"
    )

    t0 = time.monotonic()
    semaphore = _get_extract_semaphore()
    try:
        # The semaphore bounds simultaneous in-flight LLM calls across all
        # callers (drive intent, ltm.saved handler, manual triggers). Without
        # it, a bursty workload at 25+ concurrent posts to a single vLLM
        # endpoint reliably returns "All connection attempts failed".
        if semaphore is not None:
            async with semaphore:
                async with viz_llm("extraction", REGION_TEMPORAL, model=model):
                    resp = await client.post(
                        f"{backend_url}/chat/completions",
                        json={
                            "model": model or config.settings.vllm_model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.3,
                            "max_tokens": config.settings.extract_max_tokens,
                            "chat_template_kwargs": {"enable_thinking": False},
                        },
                        timeout=120.0,
                    )
                    resp.raise_for_status()
                    await viz_record_usage(resp.json().get("usage"), model=model)
        else:
            async with viz_llm("extraction", REGION_TEMPORAL, model=model):
                resp = await client.post(
                    f"{backend_url}/chat/completions",
                    json={
                        "model": model or config.settings.vllm_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.3,
                        "max_tokens": config.settings.extract_max_tokens,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                    timeout=120.0,
                )
                resp.raise_for_status()
                await viz_record_usage(resp.json().get("usage"), model=model)
    except Exception as e:
        log.error(f"  LLM call failed for {chunk_label}: {e}")
        # Bug fix (caught during 0.5.0 work): the function signature is
        # tuple[list, list] but this return path returned a bare list,
        # causing tuple-unpacking errors in _extract_one on any LLM failure.
        # 0.7.0 Stage B: per-chunk failure isolation — returning empty
        # here means the multi-turn caller loses this chunk's triples
        # but keeps everything else.
        # T020: ok=False — this is a TRANSIENT failure (LLM outage/timeout), NOT a genuine empty.
        # The caller must NOT mark the source memory extracted, so it's re-attempted next sweep.
        return [], [], False

    elapsed = time.monotonic() - t0
    msg = resp.json()["choices"][0]["message"]
    raw = msg.get("content") or ""
    log.info(f"  LLM response for {chunk_label} in {elapsed:.1f}s ({len(raw)} chars)")

    # Parse JSON (handle markdown code blocks)
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        log.error(f"  JSON parse failed for {chunk_label}: {e}")
        log.error(f"  Raw response: {raw[:500]}")
        # T020: ok=False — a malformed/truncated response is a failure, not a genuine empty. Retry.
        return [], [], False

    # Codex P2 (0.7.0 Stage B): validate the top-level shape. A
    # truncated/buggy model can produce valid JSON that isn't the dict
    # this code expects (e.g. `[]`, `null`, a raw list of triples).
    # Without this guard, data.get() raises AttributeError and — in
    # multi-turn mode — aborts the entire extraction loop, defeating
    # the per-chunk failure isolation the loop was supposed to provide.
    if not isinstance(data, dict):
        log.error(
            "  Unexpected top-level JSON shape for %s: expected object, "
            "got %s. Raw response: %s",
            chunk_label, type(data).__name__, raw[:500],
        )
        # T020: ok=False — valid JSON of the wrong shape is a failure, not a genuine empty. Retry.
        return [], [], False

    triples = []
    rejected: list[dict] = []
    for t in data.get("triples", []):
        try:
            edge_type = t["edge_type"]
            if edge_type not in types:
                log.warning(f"  Invalid edge_type '{edge_type}' — recording proposal")
                # Hold onto the whole triple so promotion can replay it later
                # without re-running the LLM. extract.py guarantees subject/object/
                # confidence shape above; we only pass what we've validated reads.
                try:
                    rejected.append({
                        "proposed_label": edge_type,
                        "triple_data": {
                            "subject": {
                                "label": t["subject"]["label"],
                                "type": t["subject"].get("type", "entity"),
                            },
                            "object": {
                                "label": t["object"]["label"],
                                "type": t["object"].get("type", "concept"),
                            },
                            "confidence": float(t.get("confidence", 0.5)),
                            "conditions": t.get("conditions"),
                            "mechanism": t.get("mechanism"),
                            "causal_strength": t.get("causal_strength"),
                        },
                    })
                except (KeyError, TypeError) as inner:
                    log.warning(f"  Rejected triple was malformed in {chunk_label}: {inner}")
                continue
            # 0.5.0 substrate fix: a causal edge type without a mechanism
            # contradicts the prompt's contract — the LLM was told it MUST
            # supply mechanism from the source text for any causal triple.
            # When EXTRACTION_REQUIRE_MECHANISM is set (default), downgrade
            # such triples to `correlates_with` rather than reject outright,
            # so the relationship still appears in the graph but doesn't
            # masquerade as a grounded causal claim.
            mechanism = t.get("mechanism")
            if (
                config.settings.extraction_require_mechanism
                and edge_type in config.CAUSAL_EDGE_TYPES
                and (not mechanism or not str(mechanism).strip())
            ):
                log.info(
                    "  Downgrading causal triple %s --%s--> %s — no mechanism supplied",
                    t["subject"].get("label"), edge_type, t["object"].get("label"),
                )
                edge_type = "correlates_with"
                # Don't store causal_strength / conditions on the downgraded
                # triple — they belong to the (now removed) causal claim.
                t["conditions"] = None
                t["causal_strength"] = None
            triples.append(Triple(
                subject_label=t["subject"]["label"],
                subject_type=t["subject"].get("type", "entity"),
                edge_type=edge_type,
                object_label=t["object"]["label"],
                object_type=t["object"].get("type", "concept"),
                confidence=float(t.get("confidence", 0.5)),
                source_ltm_id=ltm_id,
                conditions=t.get("conditions"),
                mechanism=mechanism,
                causal_strength=t.get("causal_strength"),
            ))
        except (KeyError, TypeError) as e:
            log.warning(f"  Malformed triple in {chunk_label}: {e}")
            continue

    # T020: ok=True — the LLM answered and parsed. An empty `triples` here is a GENUINE empty
    # (the memory had nothing extractable), so the caller SHOULD mark it extracted (not retry).
    return triples, rejected, True


async def pass2_enrich_triples(
    client: httpx.AsyncClient,
    content: str,
    ltm_id: int,
    triples: list[Triple],
    backend_url: str,
    *,
    domain: str | None = None,
    model: str | None = None,
) -> list[Triple]:
    """Pass-2 enrichment: revisit each `related_to` triple with a focused
    LLM call and upgrade it to a more specific causal/mechanism/
    structural type when the text supports it.

    0.5.3 substrate fix per .dev-notes/0.5.3-implementation-plan.md.
    Non-related_to triples pass through untouched. If `triples` contains
    no related_to entries, returns immediately without making any LLM
    call. Failures (network, bad JSON, unknown edge type) keep the
    original triple — pass-2 is purely additive, never lossy.
    """
    related_indices = [i for i, t in enumerate(triples) if t.edge_type == "related_to"]
    if not related_indices:
        return triples

    causal_types = ", ".join(sorted(config.CAUSAL_EDGE_TYPES))
    mechanism_types = ", ".join(sorted(config.MECHANISM_EDGE_TYPES))
    structural_types = ", ".join(sorted(config.STRUCTURAL_EDGE_TYPES))

    upgraded = list(triples)  # shallow copy — we replace whole Triples
    upgrade_count = 0
    semaphore = _get_extract_semaphore()

    for idx in related_indices:
        t = upgraded[idx]
        prompt = PASS2_ENRICH_PROMPT.format(
            subject=t.subject_label,
            object=t.object_label,
            content=content,
            causal_types=causal_types,
            mechanism_types=mechanism_types,
            structural_types=structural_types,
        )

        try:
            if semaphore is not None:
                async with semaphore:
                    async with viz_llm("pass2_enrich", REGION_TEMPORAL, model=model):
                        resp = await client.post(
                            f"{backend_url}/chat/completions",
                            json={
                                "model": model or config.settings.vllm_model,
                                "messages": [{"role": "user", "content": prompt}],
                                "temperature": 0.2,
                                "max_tokens": config.settings.extract_enrich_max_tokens,
                                "chat_template_kwargs": {"enable_thinking": False},
                            },
                            timeout=60.0,
                        )
                        resp.raise_for_status()
                        await viz_record_usage(resp.json().get("usage"), model=model)
            else:
                async with viz_llm("pass2_enrich", REGION_TEMPORAL, model=model):
                    resp = await client.post(
                        f"{backend_url}/chat/completions",
                        json={
                            "model": model or config.settings.vllm_model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.2,
                            "max_tokens": config.settings.extract_enrich_max_tokens,
                            "chat_template_kwargs": {"enable_thinking": False},
                        },
                        timeout=60.0,
                    )
                    resp.raise_for_status()
                    await viz_record_usage(resp.json().get("usage"), model=model)
        except Exception as e:
            log.warning(f"  pass-2 enrichment LLM call failed for entry {ltm_id}: {e}")
            continue

        raw = resp.json()["choices"][0]["message"].get("content", "")
        text = raw.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            log.warning(f"  pass-2 JSON parse failed for entry {ltm_id}: {e}")
            continue

        if (data.get("upgrade") or "").lower() != "yes":
            continue

        new_edge_type = (data.get("new_edge_type") or "").strip()
        new_mechanism = (data.get("mechanism") or "").strip() or None

        # Reject upgrades to anything outside the allowed taxonomy. We
        # accept upgrades to any DEFAULT_EDGE_TYPE here rather than
        # restricting to the caller's `edge_types` because the caller
        # may have a custom subset and we don't want to silently drop
        # otherwise-valid upgrades. If the new type isn't in the
        # taxonomy at all, keep the original related_to.
        if not new_edge_type or new_edge_type not in config.DEFAULT_EDGE_TYPES:
            continue

        # Same parse-side enforcement as the primary pass — causal
        # upgrades without a mechanism are downgraded to correlates_with.
        if new_edge_type in config.CAUSAL_EDGE_TYPES:
            if not new_mechanism:
                if config.settings.extraction_require_mechanism:
                    new_edge_type = "correlates_with"
                else:
                    new_mechanism = None

        upgraded[idx] = Triple(
            subject_label=t.subject_label,
            subject_type=t.subject_type,
            edge_type=new_edge_type,
            object_label=t.object_label,
            object_type=t.object_type,
            confidence=t.confidence,
            source_ltm_id=t.source_ltm_id,
            conditions=t.conditions,
            mechanism=new_mechanism if new_edge_type in config.CAUSAL_EDGE_TYPES else t.mechanism,
            causal_strength=t.causal_strength,
        )
        upgrade_count += 1
        log.info(
            "  pass-2 upgrade in entry %d: (%s) related_to (%s) -> %s",
            ltm_id, t.subject_label, t.object_label, new_edge_type,
        )

    if upgrade_count:
        log.info(
            "  pass-2 enrichment complete for entry %d: %d/%d related_to triples upgraded",
            ltm_id, upgrade_count, len(related_indices),
        )

    return upgraded


def _build_node_cache(existing) -> tuple[dict[str, int], int]:
    """Build the extraction node-id cache from all symbol_nodes rows (T022).

    A LIVE node owns its (normalized_label:node_type) key. Archived (merged-away) nodes are excluded
    so new facts never attach to a dead node — activation filters `WHERE NOT archived`, so an edge
    into an archived node is silently invisible (knowledge lost). For a key claimed by NO live node,
    a re-mentioned merged entity is resolved to its live SURVIVOR via metadata.merged_into (the
    pointer merge_nodes stamps), following the chain to a live node — so the fact lands on the
    survivor, not a resurrected duplicate. A legacy merge without the pointer leaves the key unclaimed
    → a later cache miss makes a fresh live node (still activation-visible, just un-deduped until
    re-clustered). Returns (node_cache, aliases_resolved). Pure — unit-testable without a DB.

    Each row must expose: id, normalized_label, node_type, archived, merged_into (int survivor id or
    None). `merged_into` is read from metadata->>'merged_into' by the caller's SELECT.
    """
    by_id = {r["id"]: r for r in existing}

    def _resolve_live(nid):
        """Follow merged_into from an archived node to a LIVE survivor (cycle/steps-guarded)."""
        seen: set[int] = set()
        while nid is not None and nid in by_id and nid not in seen:
            seen.add(nid)
            r = by_id[nid]
            if not r["archived"]:
                return nid
            nid = r["merged_into"]
        return None

    node_cache: dict[str, int] = {}
    alias_survivor: dict[str, int] = {}   # (label:type) of a merged-away node → its survivor id
    for row in existing:
        key = f"{row['normalized_label']}:{row['node_type']}"
        if not row["archived"]:
            node_cache[key] = row["id"]          # a live node always wins its key
        elif row["merged_into"] is not None:
            alias_survivor.setdefault(key, row["merged_into"])

    aliases_resolved = 0
    for key, survivor_id in alias_survivor.items():
        if key in node_cache:                    # a live node already claims it → no alias needed
            continue
        live = _resolve_live(survivor_id)
        if live is not None:
            node_cache[key] = live
            aliases_resolved += 1
    return node_cache, aliases_resolved


async def run_extraction(
    db_dsn: str | None = None,
    limit: int = 10,
    entry_ids: list[int] | None = None,
    edge_types: set[str] | None = None,
    domain: str | None = None,
    backends: list[str] | None = None,
    model: str | None = None,
    source_table: str = "nmem_long_term_memory",
    embedder=None,
):
    """Extract triples from memory entries with round-robin backends.

    `embedder` is an EmbeddingProvider (embed/embed_batch). When called via
    SymbolGraph.extract() the graph passes its own provider so no second model
    is loaded; a standalone/CLI caller leaves it None and one is built here."""
    dsn = db_dsn or config.settings.db_dsn
    if not dsn:
        raise ValueError("db_dsn required — set NMEM_SYM_DB_DSN or pass explicitly")

    # Bounded pool: each run_extraction opens its own pool, so the asyncpg
    # default (min=max=10) meant every extraction eagerly grabbed 10 connections
    # — across two services at startup that collided with Postgres
    # max_connections. Extraction only needs a handful of concurrent connections
    # (see EXTRACT_MAX_PARALLEL); cap it so bursts stay bounded.
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=4)
    if embedder is None:
        from nmem_sym.embedding import default_embedder
        embedder = default_embedder(config.settings.embed_model)
    backend_list = backends or config.settings.vllm_backends
    types = (edge_types or set()) | config.DEFAULT_EDGE_TYPES

    if not backend_list:
        raise ValueError("No vLLM backends configured — set NMEM_SYM_VLLM_0 or pass backends")

    # Ensure extraction log table exists
    await pool.execute("""
        CREATE TABLE IF NOT EXISTS symbol_extraction_log (
            ltm_id BIGINT PRIMARY KEY,
            attempted_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
            triples_found INTEGER NOT NULL DEFAULT 0
        )
    """)

    # Fetch entries — exclude already-extracted entries (unless specific IDs requested)
    if entry_ids:
        rows = await pool.fetch(
            f"SELECT id, agent_id, category, key, content, importance, record_type, grounding "
            f"FROM {source_table} WHERE id = ANY($1) ORDER BY id",
            entry_ids,
        )
    else:
        rows = await pool.fetch(
            f"SELECT id, agent_id, category, key, content, importance, record_type, grounding "
            f"FROM {source_table} s "
            f"WHERE NOT EXISTS (SELECT 1 FROM symbol_extraction_log l WHERE l.ltm_id = s.id) "
            f"ORDER BY id LIMIT $1",
            limit,
        )
    entries = [dict(r) for r in rows]
    log.info(f"Entries: {len(entries)}, Backends: {len(backend_list)} (round-robin)")
    log.info(f"Edge types: {len(types)} ({len(types - config.DEFAULT_EDGE_TYPES)} domain-specific)")

    # Pre-load node cache. T022: exclude archived (merged-away) nodes so new facts never attach to a
    # dead node — activation reads filter `WHERE NOT archived`, so an edge into an archived node is
    # silently invisible (knowledge lost). A LIVE node owns its (label:type) key. For a key with no
    # live node, resolve a re-mentioned merged entity to its SURVIVOR via metadata.merged_into (the
    # pointer merge_nodes stamps), following the chain to a live node — so the fact lands on the
    # survivor instead of resurrecting a duplicate. Legacy merges without the pointer fall back to a
    # cache miss → a fresh live node (still visible to activation, just un-deduped until re-clustered).
    existing = await pool.fetch(
        "SELECT id, normalized_label, node_type, archived, "
        "(metadata->>'merged_into')::bigint AS merged_into FROM symbol_nodes"
    )
    node_cache, aliases_resolved = _build_node_cache(existing)
    if aliases_resolved:
        log.info("  Node cache: %d merged-away label(s) alias-resolved to a live survivor", aliases_resolved)

    total_triples = 0
    total_nodes = 0
    total_edges = 0
    total_self_ref_filtered = 0   # triples dropped because an endpoint was a goal/pursuit self-ref
    # Nodes whose degree may change this run — the endpoints of every edge we
    # upsert. Only these need their firing_threshold recomputed, so we scope
    # update_firing_thresholds to them instead of re-scanning the whole table
    # (which deadlocked under concurrent runs; see graph.update_firing_thresholds).
    touched_node_ids: set[int] = set()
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

                triples_result, rejected_result, extract_ok = result
                # Drop the agent's own goal/pursuit self-references from BOTH the accepted triples AND
                # the rejected edge-type proposals — not domain knowledge, and their near-identical
                # embeddings drive a self-referential curiosity echo. Filtering the proposals too
                # stops auto-promotion (dreamstate) replaying the pollution back in (codex).
                _n0 = len(triples_result) + len(rejected_result)
                triples_result = [t for t in triples_result if not _triple_is_self_ref(t)]
                rejected_result = [r for r in rejected_result if not _proposal_is_self_ref(r)]
                total_self_ref_filtered += _n0 - len(triples_result) - len(rejected_result)

                # T020/codex: DO NOT commit an INCOMPLETE extraction. A hard failure in any chunk
                # (extract_ok=False) means this memory will be re-extracted next sweep (it stays
                # un-logged) — so persisting the surviving chunks' nodes/edges NOW would let each
                # retry re-increment groundedness, re-append source_ids, and re-run upsert_edge from
                # the SAME source memory, manufacturing false support. Skip ALL persistence (nodes,
                # edges, proposals, and the log row) and re-attempt the whole entry cleanly. The
                # accepted cost of retry-until-success (the chosen strategy): a memory with a
                # PERMANENTLY failing chunk (e.g. its response always exceeds the token limit) is
                # re-attempted every sweep and, being oldest-first, can hold a batch slot — a
                # bounded-retry/attempt-cap would trade a schema column to cap that. See tracker T020.
                if not extract_ok:
                    log.warning(
                        "  Entry %d extraction incomplete (transient failure) — not persisting; "
                        "will re-attempt next sweep (retry-until-success)", entry["id"],
                    )
                    continue

                if rejected_result:
                    await _record_proposals(pool, entry["id"], domain, rejected_result)

                agent = entry.get("agent_id")
                # T021: credit each node's provenance from THIS source memory exactly once. A cache
                # MISS routes through upsert_node (which credits on insert/conflict); a cache HIT
                # previously skipped crediting entirely, freezing an existing node's groundedness/
                # source_ids at its first source. Dedup per entry so a node mentioned by two triples
                # in the same memory still counts as one source (matches upsert_node's semantics).
                credited: set[int] = set()

                async def _resolve_endpoint(label: str, node_type: str, cache_key: str) -> tuple[int, bool]:
                    if cache_key not in node_cache:
                        emb = embedder.embed(label)
                        nid = await upsert_node(pool, label, node_type, emb, entry["id"], agent)
                        node_cache[cache_key] = nid
                        credited.add(nid)          # upsert_node already recorded this source
                        return nid, True
                    nid = node_cache[cache_key]
                    if nid not in credited:
                        # T021: existing/cached node re-mentioned by a new source memory — record it.
                        await add_node_source(pool, nid, entry["id"], agent)
                        credited.add(nid)
                    return nid, False

                for t in triples_result:
                    cache_key_s = f"{normalize_label(t.subject_label)}:{t.subject_type}"
                    cache_key_o = f"{normalize_label(t.object_label)}:{t.object_type}"

                    src_id, s_new = await _resolve_endpoint(t.subject_label, t.subject_type, cache_key_s)
                    tgt_id, o_new = await _resolve_endpoint(t.object_label, t.object_type, cache_key_o)
                    total_nodes += int(s_new) + int(o_new)

                    # Build causal metadata if present
                    edge_meta = None
                    if t.conditions or t.mechanism or t.causal_strength:
                        edge_meta = {}
                        if t.conditions:
                            edge_meta["conditions"] = t.conditions
                        if t.mechanism:
                            edge_meta["mechanism"] = t.mechanism
                        if t.causal_strength:
                            edge_meta["causal_strength"] = t.causal_strength

                    # 0.6.0 Stage C: contradiction detection. Before
                    # upserting, check whether the graph already has an
                    # opposing-polarity edge between the same pair (e.g.
                    # new claim 'causes' vs existing 'prevents'). Fire
                    # extraction.contradiction so the bridge can spawn
                    # an abductive hypothesis exploring what conditions
                    # distinguish the two. The upsert itself proceeds
                    # — contradictions become parallel edges, the
                    # mechanism for choosing between them is the
                    # abductive cascade.
                    try:
                        opposing = await _find_opposing_edge(
                            pool, src_id, tgt_id, t.edge_type,
                        )
                        if opposing is not None:
                            await drive_emit('extraction.contradiction', {
                                'subject_label': t.subject_label,
                                'object_label': t.object_label,
                                'new_edge_type': t.edge_type,
                                'existing_edge_type': opposing["edge_type"],
                                'existing_edge_id': opposing["id"],
                                'ltm_id': entry["id"],
                            })
                            log.info(
                                "Contradiction: '%s' %s '%s' vs existing %s",
                                t.subject_label, t.edge_type,
                                t.object_label, opposing["edge_type"],
                            )
                    except Exception as e:
                        log.debug("contradiction check failed: %s", e)

                    new_edge_id = await upsert_edge(pool, src_id, tgt_id,
                                      t.edge_type, t.confidence, entry["id"], agent,
                                      metadata=edge_meta)
                    total_edges += 1
                    touched_node_ids.add(src_id)
                    touched_node_ids.add(tgt_id)

                    # Semantic encoding — raw memory → structured knowledge.
                    # viz_emit feeds visualisation; drive_emit feeds the
                    # DriveAccumulator's EVENT_PRESSURE_MAP (novelty / coherence).
                    await drive_emit('extraction.triple', {'ltm_id': entry["id"]})
                    await viz_emit('extraction.triple', {
                        'source_id': src_id,
                        'target_id': tgt_id,
                        'edge_type': t.edge_type,
                        'source_label': t.subject_label,
                        'target_label': t.object_label,
                        'confidence': t.confidence,
                        'ltm_id': entry["id"],
                    })
                total_triples += len(triples_result)

                # T020: mark the entry extracted. We only reach here when extract_ok (a hard failure
                # `continue`d above without persisting), so this records a COMPLETE extraction — a
                # transient failure never writes the log row, so the sweep's `WHERE NOT EXISTS (...
                # extraction_log ...)` re-attempts it instead of skipping it forever. A genuine empty
                # (ok=True, 0 triples) IS logged (nothing to extract ≠ failure).
                await pool.execute(
                    """INSERT INTO symbol_extraction_log (ltm_id, triples_found)
                       VALUES ($1, $2)
                       ON CONFLICT (ltm_id) DO UPDATE
                       SET attempted_at = NOW(), triples_found = $2""",
                    entry["id"], len(triples_result),
                )

    await update_firing_thresholds(pool, sorted(touched_node_ids))
    elapsed = time.monotonic() - t_start
    stats = await graph_stats(pool)

    log.info(f"\n=== Extraction Complete ({elapsed:.1f}s) ===")
    log.info(f"  Triples: {total_triples}, New nodes: {total_nodes}, New edges: {total_edges}"
             + (f", self-ref filtered: {total_self_ref_filtered}" if total_self_ref_filtered else ""))
    log.info(f"  Graph: {stats['nodes']} nodes, {stats['edges']} edges ({stats['archived']} archived)")

    await pool.close()


async def _record_proposals(
    pool: asyncpg.Pool,
    ltm_id: int,
    domain: str | None,
    rejected: list[dict],
) -> None:
    """Persist rejected edge-type proposals for later review/promotion.

    Idempotent via UNIQUE (domain, proposed_label, source_ltm_id) — re-extracting
    the same LTM entry will not double-record.
    """
    # asyncpg treats NULL and '' differently in UNIQUE constraints; '' lets us
    # use the constraint as a true dedup key when domain is None.
    domain_key = domain or ""
    for r in rejected:
        try:
            await pool.execute(
                """
                INSERT INTO symbol_edge_type_proposals
                    (proposed_label, domain, source_ltm_id, triple_data)
                VALUES ($1, $2, $3, $4::jsonb)
                ON CONFLICT (domain, proposed_label, source_ltm_id) DO NOTHING
                """,
                r["proposed_label"],
                domain_key,
                ltm_id,
                json.dumps(r["triple_data"]),
            )
        except Exception as e:
            log.warning(f"  Failed to record proposal '{r.get('proposed_label')}' for entry {ltm_id}: {e}")


async def _extract_one(client, entry, backend_url, index, total, *, edge_types, domain, model):
    """Extract triples from one entry. Returns (triples, rejected_proposals, ok).

    `ok` is False when the underlying extraction hard-failed (T020) so the run loop leaves the
    source memory un-logged for a re-attempt instead of permanently skipping it."""
    host = backend_url.split("//")[1].split("/")[0]
    log.info(f"\n--- Entry {index}/{total}: #{entry['id']} ({entry.get('agent_id', '?')}) → {host} ---")
    log.info(f"  Key: {entry.get('key', '?')}")

    triples, rejected, ok = await extract_triples_llm(
        client, entry["content"], entry["id"], backend_url,
        edge_types=edge_types, domain=domain, model=model,
    )

    # 0.5.3: pass-2 enrichment opt-in via env var. Doubles per-entry LLM
    # cost on related_to-heavy entries but produces a substantially
    # richer substrate downstream. Default off.
    if config.settings.extraction_pass2_enrich and triples:
        triples = await pass2_enrich_triples(
            client, entry["content"], entry["id"], triples, backend_url,
            domain=domain, model=model,
        )

    log.info(f"  Extracted {len(triples)} triples, {len(rejected)} proposals")
    for t in triples:
        log.info(f"    [{t.subject_label}] --{t.edge_type}--> [{t.object_label}] (conf={t.confidence:.2f})")
    return triples, rejected, ok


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


# ── 0.6.0 Stage C: contradiction detection ──────────────────


async def _find_opposing_edge(
    pool,
    source_id: int,
    target_id: int,
    new_edge_type: str,
) -> dict | None:
    """Look up an existing edge between (source, target) with an edge
    type that contradicts the proposed one.

    Returns {'id': ..., 'edge_type': ...} when found, None otherwise.
    Uses config.CONTRADICTING_EDGE_PAIRS — symmetric (the pair is in
    the set regardless of order).
    """
    pairs = config.CONTRADICTING_EDGE_PAIRS
    if not pairs:
        return None
    opposites = set()
    for a, b in pairs:
        if a == new_edge_type:
            opposites.add(b)
        elif b == new_edge_type:
            opposites.add(a)
    if not opposites:
        return None

    row = await pool.fetchrow(
        """
        SELECT id, edge_type
        FROM symbol_edges
        WHERE source_id = $1
          AND target_id = $2
          AND edge_type = ANY($3::text[])
        LIMIT 1
        """,
        source_id, target_id, list(opposites),
    )
    return dict(row) if row else None
