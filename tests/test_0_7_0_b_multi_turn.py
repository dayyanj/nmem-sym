"""
Acceptance tests for 0.7.0 Stage B — multi-turn extraction.

Stage B's contract from docs/0.7.0-implementation-plan.md:

  1. chunk_by_paragraphs splits content on blank-line boundaries and
     groups greedily until a chunk would exceed max_chars. Oversized
     single paragraphs fall through to sentence splitting; that
     fallback's failure mode is a hard char-count split, never lost
     content.

  2. extract_triples_llm dispatches to the chunked path only when
     EXTRACT_MULTI_TURN_ENABLED=1 AND len(content) > threshold. Below
     the threshold or with the flag off, behaviour is identical to
     pre-Stage-B single-shot.

  3. Per-chunk LLM failures degrade gracefully — one failed chunk
     doesn't lose triples from the others. Return shape stays
     (triples, rejected) so callers see no API change.

  4. Dedup responsibility stays with upsert_edge's ON CONFLICT logic
     (not asserted here — that's in the extraction integration tests).
"""
import json as json_mod
from unittest.mock import AsyncMock, MagicMock

import pytest

from nmem_sym import config, extract


# ──────────────────────────────────────────────────────────────
# Stage B.1 — chunk_by_paragraphs
# ──────────────────────────────────────────────────────────────


class TestChunkByParagraphs:

    def test_empty_input_returns_empty(self):
        assert extract.chunk_by_paragraphs("") == []
        assert extract.chunk_by_paragraphs("   ") == []
        assert extract.chunk_by_paragraphs("\n\n\n") == []

    def test_single_paragraph_becomes_single_chunk(self):
        content = "This is one paragraph."
        chunks = extract.chunk_by_paragraphs(content, max_chars=1000)
        assert chunks == ["This is one paragraph."]

    def test_multi_paragraph_below_cap_stays_one_chunk(self):
        """Paragraphs that fit together stay together — the LLM sees
        related context."""
        content = "First paragraph.\n\nSecond paragraph.\n\nThird."
        chunks = extract.chunk_by_paragraphs(content, max_chars=1000)
        assert len(chunks) == 1
        assert "First paragraph." in chunks[0]
        assert "Second paragraph." in chunks[0]
        assert "Third." in chunks[0]

    def test_greedy_grouping_respects_cap(self):
        """Greedy accumulation: paragraphs added until the next one
        would push over the cap, then a new chunk starts."""
        # Each paragraph is ~50 chars; cap at 120 → ~2 paragraphs per chunk
        paras = [
            "This is paragraph number one with some content in it.",
            "This is paragraph number two with some content in it.",
            "This is paragraph number three with some content in it.",
            "This is paragraph number four with some content in it.",
        ]
        content = "\n\n".join(paras)
        chunks = extract.chunk_by_paragraphs(content, max_chars=120)
        # Result should be 2-3 chunks (depending on the +2 joiner budget)
        assert 2 <= len(chunks) <= 4
        # No chunk exceeds cap (allowing a small overshoot for the
        # joiner budget)
        for c in chunks:
            assert len(c) <= 200, f"chunk too large: {len(c)}"

    def test_oversized_single_paragraph_splits_on_sentences(self):
        """A paragraph larger than max_chars falls through to sentence
        splitting rather than being force-split mid-word."""
        # Build a paragraph with several sentences totalling > cap
        sentences = [
            "This is the first sentence of the very long paragraph.",
            "This is the second sentence that adds more content.",
            "This is a third sentence continuing the paragraph.",
            "This is a fourth sentence rounding out the paragraph.",
        ]
        para = " ".join(sentences)  # ~200+ chars total
        chunks = extract.chunk_by_paragraphs(para, max_chars=100)
        # Multiple chunks — none contain mid-sentence breaks (each
        # ends with a period)
        assert len(chunks) >= 2
        for c in chunks:
            # Every chunk must be complete sentences — the last non-
            # whitespace char is punctuation
            assert c.rstrip().endswith(("."))

    def test_paragraph_with_no_sentence_boundary_hard_splits(self):
        """Absolute last resort: no sentence boundaries + oversized —
        hard char-count split so content isn't lost."""
        # A single blob with no ., !, ? and no double-newlines
        content = "x" * 500
        chunks = extract.chunk_by_paragraphs(content, max_chars=100)
        assert len(chunks) == 5
        # Every chunk is exactly 100 chars
        assert all(len(c) == 100 for c in chunks)
        # Reassembly reproduces the content
        assert "".join(chunks) == content

    def test_uses_config_default_when_max_chars_none(self):
        content = "A. B. C."
        # Default is EXTRACT_CHUNK_MAX_CHARS = 3000; small content
        # fits in one chunk
        chunks = extract.chunk_by_paragraphs(content, max_chars=None)
        assert len(chunks) == 1

    def test_preserves_paragraph_internal_structure(self):
        """Single-newline breaks within a paragraph aren't treated as
        chunk boundaries — the LLM sees the paragraph as one unit."""
        content = "Line one of a paragraph.\nLine two of the same paragraph.\n\nSecond paragraph."
        chunks = extract.chunk_by_paragraphs(content, max_chars=1000)
        assert len(chunks) == 1
        # The single-newline structure is preserved in the joined chunk
        assert "Line one" in chunks[0]
        assert "Line two" in chunks[0]


# ──────────────────────────────────────────────────────────────
# Stage B.2 — extract_triples_llm multi-turn dispatch
# ──────────────────────────────────────────────────────────────


def _mock_llm_client(responses):
    """Build a mock httpx.AsyncClient that returns each response in
    order across successive POST calls. Each response is a dict passed
    to json_mod.dumps."""
    call_count = {"n": 0}

    async def fake_post(url, json=None, timeout=None):  # noqa: A002 — matches httpx
        idx = call_count["n"]
        call_count["n"] += 1
        payload = responses[idx] if idx < len(responses) else {"triples": []}
        resp = MagicMock()
        resp.json = MagicMock(return_value={
            "choices": [{"message": {"content": json_dumps(payload)}}],
        })
        resp.raise_for_status = MagicMock()
        return resp

    client = MagicMock()
    client.post = fake_post
    client._call_count = call_count
    return client


def json_dumps(payload):
    return json_mod.dumps(payload)


class TestMultiTurnDispatch:

    @pytest.mark.asyncio
    async def test_flag_off_uses_single_shot_regardless_of_size(self, monkeypatch):
        """Multi-turn is opt-in — flag off means every extraction is
        single-shot even for very large content."""
        monkeypatch.setattr(config.settings, "extract_multi_turn_enabled", False)
        monkeypatch.setattr(config.settings, "extract_chunk_threshold_chars", 100)
        monkeypatch.setattr(config.settings, "extract_max_parallel", 0)

        client = _mock_llm_client([{"triples": []}])
        # Content way above the threshold
        huge_content = "\n\n".join([f"Paragraph {i}." for i in range(50)])
        assert len(huge_content) > 100

        triples, rejected, _ = await extract.extract_triples_llm(
            client=client, content=huge_content, ltm_id=1,
            backend_url="http://x", edge_types={"causes"}, model="m",
        )
        # Exactly one LLM call — single-shot path
        assert client._call_count["n"] == 1

    @pytest.mark.asyncio
    async def test_flag_on_below_threshold_uses_single_shot(self, monkeypatch):
        """Multi-turn enabled but small content stays single-shot —
        avoid chunking overhead for typical journal entries."""
        monkeypatch.setattr(config.settings, "extract_multi_turn_enabled", True)
        monkeypatch.setattr(config.settings, "extract_chunk_threshold_chars", 10000)
        monkeypatch.setattr(config.settings, "extract_max_parallel", 0)

        client = _mock_llm_client([{"triples": []}])
        content = "Small content."

        await extract.extract_triples_llm(
            client=client, content=content, ltm_id=1,
            backend_url="http://x", edge_types={"causes"}, model="m",
        )
        assert client._call_count["n"] == 1

    @pytest.mark.asyncio
    async def test_flag_on_above_threshold_chunks(self, monkeypatch):
        """The dispatch condition — enabled + content > threshold →
        multi-turn."""
        monkeypatch.setattr(config.settings, "extract_multi_turn_enabled", True)
        monkeypatch.setattr(config.settings, "extract_chunk_threshold_chars", 100)
        monkeypatch.setattr(config.settings, "extract_chunk_max_chars", 80)
        monkeypatch.setattr(config.settings, "extract_max_parallel", 0)

        # Content that will chunk into 3 pieces at 80-char cap
        paras = [
            "Paragraph one has around fifty characters of content in it.",
            "Paragraph two has around fifty characters of content in it.",
            "Paragraph three has around fifty characters of content.",
        ]
        content = "\n\n".join(paras)
        assert len(content) > 100

        # One response per chunk
        client = _mock_llm_client([
            {"triples": [{"subject": {"label": "A", "type": "concept"},
                           "edge_type": "causes",
                           "object": {"label": "B", "type": "concept"},
                           "confidence": 0.8, "mechanism": "chunk1 mechanism"}]},
            {"triples": [{"subject": {"label": "C", "type": "concept"},
                           "edge_type": "causes",
                           "object": {"label": "D", "type": "concept"},
                           "confidence": 0.7, "mechanism": "chunk2 mechanism"}]},
            {"triples": [{"subject": {"label": "E", "type": "concept"},
                           "edge_type": "causes",
                           "object": {"label": "F", "type": "concept"},
                           "confidence": 0.9, "mechanism": "chunk3 mechanism"}]},
        ])

        triples, rejected, _ = await extract.extract_triples_llm(
            client=client, content=content, ltm_id=1,
            backend_url="http://x", edge_types={"causes"}, model="m",
        )
        assert client._call_count["n"] >= 2, "expected multiple chunks"
        # Triples from every chunk should be combined
        labels = {t.subject_label for t in triples}
        assert "A" in labels
        assert "C" in labels
        # Not asserting E because chunk boundaries depend on greedy fit

    @pytest.mark.asyncio
    async def test_per_chunk_failure_isolated(self, monkeypatch):
        """One failed chunk (LLM error, JSON parse failure, whatever)
        must not lose triples from the other chunks."""
        monkeypatch.setattr(config.settings, "extract_multi_turn_enabled", True)
        monkeypatch.setattr(config.settings, "extract_chunk_threshold_chars", 50)
        monkeypatch.setattr(config.settings, "extract_chunk_max_chars", 40)
        monkeypatch.setattr(config.settings, "extract_max_parallel", 0)

        content = "First paragraph here.\n\nSecond paragraph here.\n\nThird paragraph here."

        # Mid-chunk failure: first call succeeds, second raises, third succeeds
        call_count = {"n": 0}
        async def fake_post(url, json=None, timeout=None):  # noqa: A002 — matches httpx
            idx = call_count["n"]
            call_count["n"] += 1
            resp = MagicMock()
            if idx == 1:
                raise RuntimeError("LLM offline for this chunk")
            payload = {"triples": [{
                "subject": {"label": f"n{idx}", "type": "concept"},
                "edge_type": "causes",
                "object": {"label": f"m{idx}", "type": "concept"},
                "confidence": 0.8, "mechanism": "yes",
            }]}
            resp.json = MagicMock(return_value={
                "choices": [{"message": {"content": json_mod.dumps(payload)}}],
            })
            resp.raise_for_status = MagicMock()
            return resp

        client = MagicMock()
        client.post = fake_post

        triples, rejected, ok = await extract.extract_triples_llm(
            client=client, content=content, ltm_id=1,
            backend_url="http://x", edge_types={"causes"}, model="m",
        )
        # Whole extraction did NOT fail — surviving chunks yield triples
        assert len(triples) >= 1, (
            "per-chunk failure must not cascade — surviving chunks' "
            "triples must be returned"
        )
        assert call_count["n"] >= 2
        # T020: but a failed chunk DID make the aggregate incomplete → ok=False so the run
        # loop won't mark the source memory extracted (it retries for the dropped chunk).
        assert ok is False

    @pytest.mark.asyncio
    async def test_malformed_json_shape_per_chunk_isolated(self, monkeypatch):
        """Codex P2 (0.7.0 Stage B). A chunk that returns valid JSON
        with the wrong top-level shape (e.g. `[]`, `null`, a raw list
        instead of `{"triples": [...]}`) must NOT abort the whole
        multi-turn extraction. The dispatch loop's per-chunk failure
        isolation depends on _extract_from_prompt validating the
        top-level shape before calling data.get(); without the guard,
        AttributeError propagates and every remaining chunk's triples
        are lost."""
        monkeypatch.setattr(config.settings, "extract_multi_turn_enabled", True)
        monkeypatch.setattr(config.settings, "extract_chunk_threshold_chars", 50)
        monkeypatch.setattr(config.settings, "extract_chunk_max_chars", 40)
        monkeypatch.setattr(config.settings, "extract_max_parallel", 0)

        content = "First paragraph here.\n\nSecond paragraph here.\n\nThird paragraph here."

        call_count = {"n": 0}
        async def fake_post(url, json=None, timeout=None):
            idx = call_count["n"]
            call_count["n"] += 1
            # Second chunk returns malformed shape (a bare list —
            # valid JSON, wrong type). First and third are normal.
            if idx == 1:
                bad_payload = []  # not a dict
            else:
                bad_payload = {"triples": [{
                    "subject": {"label": f"good{idx}", "type": "concept"},
                    "edge_type": "causes",
                    "object": {"label": f"other{idx}", "type": "concept"},
                    "confidence": 0.8, "mechanism": "yes",
                }]}
            resp = MagicMock()
            resp.json = MagicMock(return_value={
                "choices": [{"message": {"content": json_mod.dumps(bad_payload)}}],
            })
            resp.raise_for_status = MagicMock()
            return resp

        client = MagicMock()
        client.post = fake_post

        triples, rejected, ok = await extract.extract_triples_llm(
            client=client, content=content, ltm_id=42,
            backend_url="http://x", edge_types={"causes"}, model="m",
        )

        # Extraction did NOT abort — surviving chunks yielded triples
        assert len(triples) >= 1, (
            "malformed JSON shape in ONE chunk must not lose triples "
            "from the other chunks. Codex P2 (0.7.0 Stage B)."
        )
        # And we DID try every chunk (the bad one didn't short-circuit
        # subsequent iterations)
        assert call_count["n"] >= 3
        # T020: the malformed chunk marks the aggregate incomplete → ok=False (retry, don't skip).
        assert ok is False

    @pytest.mark.asyncio
    async def test_rejected_proposals_combined_across_chunks(self, monkeypatch):
        """Rejected proposals (unknown edge_type) from every chunk are
        combined into the returned list — same as accepted triples."""
        monkeypatch.setattr(config.settings, "extract_multi_turn_enabled", True)
        monkeypatch.setattr(config.settings, "extract_chunk_threshold_chars", 40)
        monkeypatch.setattr(config.settings, "extract_chunk_max_chars", 30)
        monkeypatch.setattr(config.settings, "extract_max_parallel", 0)

        content = "First para.\n\nSecond para.\n\nThird para content."

        # Each chunk returns one rejected proposal with a unique unknown edge
        call_count = {"n": 0}
        async def fake_post(url, json=None, timeout=None):  # noqa: A002 — matches httpx
            idx = call_count["n"]
            call_count["n"] += 1
            payload = {"triples": [{
                "subject": {"label": f"s{idx}", "type": "concept"},
                "edge_type": f"unknown_edge_{idx}",  # not in allowed set
                "object": {"label": f"o{idx}", "type": "concept"},
                "confidence": 0.5,
            }]}
            resp = MagicMock()
            resp.json = MagicMock(return_value={
                "choices": [{"message": {"content": json_mod.dumps(payload)}}],
            })
            resp.raise_for_status = MagicMock()
            return resp
        client = MagicMock()
        client.post = fake_post

        triples, rejected, _ = await extract.extract_triples_llm(
            client=client, content=content, ltm_id=1,
            backend_url="http://x", edge_types={"causes"}, model="m",
        )
        # Every chunk's rejected proposal appears in the merged list
        assert len(rejected) == call_count["n"]
        proposed_labels = {r["proposed_label"] for r in rejected}
        assert len(proposed_labels) == call_count["n"]

    def test_config_defaults(self, monkeypatch):
        """User-locked defaults from Q6 + plan doc."""
        import importlib
        import os
        for var in (
            "NMEM_SYM_EXTRACT_MULTI_TURN_ENABLED",
            "NMEM_SYM_EXTRACT_CHUNK_THRESHOLD_CHARS",
            "NMEM_SYM_EXTRACT_CHUNK_MAX_CHARS",
        ):
            os.environ.pop(var, None)
        importlib.reload(config)
        # GRADUATED default-on for the v1.0.0 wild-test release
        assert config.settings.extract_multi_turn_enabled is True
        assert config.settings.extract_chunk_threshold_chars == 6000
        assert config.settings.extract_chunk_max_chars == 3000
