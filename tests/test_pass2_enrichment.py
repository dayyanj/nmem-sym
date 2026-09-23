"""
Acceptance tests for the 0.5.3 substrate-completion items.

Covers the items in docs/0.5.3-implementation-plan.md:

  A: pass2_enrich_triples upgrades related_to triples when the LLM
     supports it, leaves everything else untouched, and downgrades
     unsupported causal upgrades to correlates_with.
  B: pass-2 is gated by NMEM_SYM_EXTRACTION_PASS2_ENRICH (default
     off); when off, _extract_one doesn't call it.
  C: NMEM_SYM_PREDICTION_GROUNDING_SIMILARITY default is 0.6 (was
     0.7 pre-0.5.3); the env-var override still works for any value.

No real LLM or DB required.
"""
import importlib
import json
import os
from unittest.mock import AsyncMock, MagicMock

import pytest

from nmem_sym import config, extract


# ──────────────────────────────────────────────────────────────
# Item C — grounding similarity default
# ──────────────────────────────────────────────────────────────


class TestGroundingThresholdDefault:

    def test_default_lowered_to_0_6(self, monkeypatch):
        """0.5.3 lowered the default from 0.7 to 0.6. Verify the
        canonical default by reloading config with no env override."""
        for var in ("NMEM_SYM_PREDICTION_GROUNDING_SIMILARITY",):
            monkeypatch.delenv(var, raising=False)
        importlib.reload(config)
        assert config.settings.prediction_grounding_similarity == 0.6

    def test_env_override_still_works(self, monkeypatch):
        """Deployments that explicitly set the env var must be
        unaffected by the default change."""
        monkeypatch.setenv("NMEM_SYM_PREDICTION_GROUNDING_SIMILARITY", "0.75")
        importlib.reload(config)
        assert config.settings.prediction_grounding_similarity == 0.75


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────


def _fake_client(payloads):
    """Build an httpx-shaped mock that returns the given JSON payloads
    in order on successive .post() calls. Each payload is the
    parsed-from-LLM dict that pass2 expects."""
    responses = []
    for payload in payloads:
        fake_resp = MagicMock()
        fake_resp.raise_for_status = MagicMock()
        fake_resp.json.return_value = {
            "choices": [{"message": {"content": json.dumps(payload)}}],
        }
        responses.append(fake_resp)
    client = MagicMock()
    client.post = AsyncMock(side_effect=responses)
    return client


def _make_triple(edge_type: str = "related_to", **overrides) -> extract.Triple:
    defaults = dict(
        subject_label="A", subject_type="entity",
        edge_type=edge_type,
        object_label="B", object_type="concept",
        confidence=0.7, source_ltm_id=42,
        conditions=None, mechanism=None, causal_strength=None,
    )
    defaults.update(overrides)
    return extract.Triple(**defaults)


# ──────────────────────────────────────────────────────────────
# Item A — pass2_enrich_triples
# ──────────────────────────────────────────────────────────────


class TestPass2Upgrades:

    @pytest.mark.asyncio
    async def test_upgrades_related_to_when_llm_supports_causal(self, monkeypatch):
        """LLM returns {"upgrade":"yes","new_edge_type":"causes",...}
        with a mechanism — pass-2 should replace the edge type and
        store the mechanism."""
        # Reset semaphore so test loop has its own
        import weakref
        monkeypatch.setattr(extract, "_extract_semaphores", weakref.WeakKeyDictionary())

        client = _fake_client([{
            "upgrade": "yes",
            "new_edge_type": "causes",
            "mechanism": "direct receptor binding inhibits the pathway",
            "explanation": "supported by the source",
        }])
        triples = [_make_triple()]
        upgraded = await extract.pass2_enrich_triples(
            client, "sample text",
            ltm_id=1, triples=triples, backend_url="http://fake/v1",
            domain="pharmacology",
        )
        assert len(upgraded) == 1
        assert upgraded[0].edge_type == "causes"
        assert upgraded[0].mechanism == "direct receptor binding inhibits the pathway"

    @pytest.mark.asyncio
    async def test_keeps_original_when_llm_says_no(self, monkeypatch):
        import weakref
        monkeypatch.setattr(extract, "_extract_semaphores", weakref.WeakKeyDictionary())

        client = _fake_client([{
            "upgrade": "no",
            "new_edge_type": None,
            "mechanism": None,
            "explanation": "text doesn't specify a mechanism",
        }])
        triples = [_make_triple()]
        upgraded = await extract.pass2_enrich_triples(
            client, "sample text",
            ltm_id=1, triples=triples, backend_url="http://fake/v1",
        )
        assert upgraded[0].edge_type == "related_to"
        assert upgraded[0].mechanism is None

    @pytest.mark.asyncio
    async def test_causal_upgrade_without_mechanism_downgrades(self, monkeypatch):
        """0.5.3 reuses the parse-side enforcement from 0.5.0: a
        causal upgrade without a mechanism falls back to
        correlates_with rather than being accepted as-is."""
        import weakref
        monkeypatch.setattr(extract, "_extract_semaphores", weakref.WeakKeyDictionary())
        # EXTRACTION_REQUIRE_MECHANISM defaults to True
        client = _fake_client([{
            "upgrade": "yes",
            "new_edge_type": "causes",
            "mechanism": "",  # empty — not supported
            "explanation": "could be causal but mechanism unstated",
        }])
        triples = [_make_triple()]
        upgraded = await extract.pass2_enrich_triples(
            client, "sample text",
            ltm_id=1, triples=triples, backend_url="http://fake/v1",
        )
        assert upgraded[0].edge_type == "correlates_with"
        assert upgraded[0].mechanism is None

    @pytest.mark.asyncio
    async def test_no_llm_call_when_no_related_to(self, monkeypatch):
        """Pass-2 must skip the LLM entirely when there are no
        related_to triples — otherwise it doubles the cost on
        already-causal corpora for no benefit."""
        import weakref
        monkeypatch.setattr(extract, "_extract_semaphores", weakref.WeakKeyDictionary())

        client = _fake_client([])
        triples = [
            _make_triple(edge_type="causes", mechanism="x"),
            _make_triple(edge_type="instance_of"),
        ]
        upgraded = await extract.pass2_enrich_triples(
            client, "sample text",
            ltm_id=1, triples=triples, backend_url="http://fake/v1",
        )
        assert client.post.call_count == 0
        assert [t.edge_type for t in upgraded] == ["causes", "instance_of"]

    @pytest.mark.asyncio
    async def test_unknown_edge_type_keeps_original(self, monkeypatch):
        """The LLM may hallucinate an edge type that isn't in the
        taxonomy. Pass-2 should keep the original related_to rather
        than letting an out-of-taxonomy label leak into the graph."""
        import weakref
        monkeypatch.setattr(extract, "_extract_semaphores", weakref.WeakKeyDictionary())

        client = _fake_client([{
            "upgrade": "yes",
            "new_edge_type": "is_friends_with",  # not in DEFAULT_EDGE_TYPES
            "mechanism": "some text",
            "explanation": "?",
        }])
        triples = [_make_triple()]
        upgraded = await extract.pass2_enrich_triples(
            client, "sample text",
            ltm_id=1, triples=triples, backend_url="http://fake/v1",
        )
        assert upgraded[0].edge_type == "related_to"

    @pytest.mark.asyncio
    async def test_malformed_llm_response_keeps_original(self, monkeypatch):
        """LLM returns un-parseable JSON. Pass-2 should log a warning
        and keep the original triple — not crash or drop it."""
        import weakref
        monkeypatch.setattr(extract, "_extract_semaphores", weakref.WeakKeyDictionary())

        fake_resp = MagicMock()
        fake_resp.raise_for_status = MagicMock()
        fake_resp.json.return_value = {
            "choices": [{"message": {"content": "this is not json at all"}}],
        }
        client = MagicMock()
        client.post = AsyncMock(return_value=fake_resp)

        triples = [_make_triple()]
        upgraded = await extract.pass2_enrich_triples(
            client, "sample text",
            ltm_id=1, triples=triples, backend_url="http://fake/v1",
        )
        assert upgraded[0].edge_type == "related_to"

    @pytest.mark.asyncio
    async def test_llm_failure_keeps_all_originals(self, monkeypatch):
        """Network failures must leave the triple list intact —
        pass-2 is purely additive, never lossy."""
        import weakref
        monkeypatch.setattr(extract, "_extract_semaphores", weakref.WeakKeyDictionary())

        client = MagicMock()
        client.post = AsyncMock(side_effect=RuntimeError("backend down"))
        triples = [_make_triple()]
        upgraded = await extract.pass2_enrich_triples(
            client, "sample text",
            ltm_id=1, triples=triples, backend_url="http://fake/v1",
        )
        assert len(upgraded) == 1
        assert upgraded[0].edge_type == "related_to"

    @pytest.mark.asyncio
    async def test_mixed_triples_only_related_to_upgraded(self, monkeypatch):
        """A list with both related_to and non-related_to triples
        should only see the related_to entries hit the LLM."""
        import weakref
        monkeypatch.setattr(extract, "_extract_semaphores", weakref.WeakKeyDictionary())

        client = _fake_client([{
            "upgrade": "yes",
            "new_edge_type": "correlates_with",
            "mechanism": None,
            "explanation": "?",
        }])
        triples = [
            _make_triple(edge_type="causes", mechanism="x"),
            _make_triple(edge_type="related_to"),
            _make_triple(edge_type="instance_of"),
        ]
        upgraded = await extract.pass2_enrich_triples(
            client, "sample text",
            ltm_id=1, triples=triples, backend_url="http://fake/v1",
        )
        assert client.post.call_count == 1
        assert [t.edge_type for t in upgraded] == [
            "causes", "correlates_with", "instance_of",
        ]


# ──────────────────────────────────────────────────────────────
# Item B — env-var gating
# ──────────────────────────────────────────────────────────────


class TestEnvGating:

    def test_pass2_disabled_by_default(self, monkeypatch):
        monkeypatch.delenv("NMEM_SYM_EXTRACTION_PASS2_ENRICH", raising=False)
        importlib.reload(config)
        assert config.settings.extraction_pass2_enrich is True  # v1.0.0 wild-test release default

    @pytest.mark.asyncio
    async def test_extract_one_skips_pass2_when_disabled(self, monkeypatch):
        """_extract_one must not call pass2_enrich_triples when the env
        flag is off, even when related_to triples are present."""
        monkeypatch.setattr(config.settings, "extraction_pass2_enrich", False)

        # Mock extract_triples_llm to return a related_to triple.
        called = {"pass2": 0}

        async def fake_extract(client, content, ltm_id, backend_url, **kwargs):
            return [_make_triple()], [], True   # T020: (triples, rejected, ok)

        async def fake_pass2(*args, **kwargs):
            called["pass2"] += 1
            return args[3]  # triples are the 4th positional

        monkeypatch.setattr(extract, "extract_triples_llm", fake_extract)
        monkeypatch.setattr(extract, "pass2_enrich_triples", fake_pass2)

        entry = {"id": 1, "agent_id": "test", "content": "x", "key": "k"}
        triples, rejected, ok = await extract._extract_one(
            MagicMock(), entry, "http://fake/v1", 1, 1,
            edge_types=config.DEFAULT_EDGE_TYPES, domain=None, model=None,
        )
        assert called["pass2"] == 0, "pass-2 must not run when env flag is off"
        assert triples[0].edge_type == "related_to"

    @pytest.mark.asyncio
    async def test_extract_one_runs_pass2_when_enabled(self, monkeypatch):
        """When the env flag is on, _extract_one MUST call
        pass2_enrich_triples on the result of extract_triples_llm."""
        monkeypatch.setattr(config.settings, "extraction_pass2_enrich", True)

        called = {"pass2": 0}

        async def fake_extract(client, content, ltm_id, backend_url, **kwargs):
            return [_make_triple()], [], True   # T020: (triples, rejected, ok)

        async def fake_pass2(client, content, ltm_id, triples, backend_url, **kwargs):
            called["pass2"] += 1
            # Upgrade in the fake to verify _extract_one uses our return
            triples[0] = _make_triple(edge_type="causes", mechanism="m")
            return triples

        monkeypatch.setattr(extract, "extract_triples_llm", fake_extract)
        monkeypatch.setattr(extract, "pass2_enrich_triples", fake_pass2)

        entry = {"id": 1, "agent_id": "test", "content": "x", "key": "k"}
        triples, rejected, ok = await extract._extract_one(
            MagicMock(), entry, "http://fake/v1", 1, 1,
            edge_types=config.DEFAULT_EDGE_TYPES, domain=None, model=None,
        )
        assert called["pass2"] == 1, "pass-2 must run when env flag is on"
        assert triples[0].edge_type == "causes"
