"""
Acceptance tests for the 0.5.0 extraction substrate fix.

Two tiers:

  - Unit tests (always run): verify prompt template rendering, env-var
    gating, parse-side mechanism enforcement, and the return-tuple
    shape on LLM failure. No real vLLM needed.

  - Integration test (skipped unless NMEM_SYM_VLLM_0 is set): runs the
    new prompt against a fixed mechanism-rich text excerpt and
    asserts the edge-type distribution shifts as the 0.5.0 plan
    requires: causal share ≥ 15%, every causal edge carries a
    mechanism, related_to ≤ baseline. This is the gate the plan
    names as Item E — the proof that the prompt rewrite actually
    moves the substrate.

See docs/0.5.0-implementation-plan.md for the rationale.
"""
import asyncio
import json
import os

import pytest
import importlib
from unittest.mock import AsyncMock, MagicMock

from nmem_sym import config


# A 240-word excerpt covering a topic where mechanism content is dense
# (drug pharmacology). Chosen because the relationships are explicit:
# Metformin causes X via mechanism Y. The pre-0.5.0 prompt extracts
# mostly `related_to` from this; the post-0.5.0 prompt should extract
# causal edges with mechanism fields.
MECHANISM_RICH_TEXT = """\
Metformin is a first-line treatment for type 2 diabetes. It works by
activating AMP-activated protein kinase (AMPK), which suppresses
hepatic gluconeogenesis and increases peripheral insulin sensitivity.
The drug accumulates in mitochondria, where it inhibits complex I of
the respiratory chain. This inhibition reduces ATP production and
increases the AMP/ATP ratio, which is the upstream trigger for AMPK
activation. In patients with renal impairment, reduced clearance can
cause metformin to accumulate to toxic levels, causing lactic acidosis
via excess anaerobic metabolism. The risk increases when contrast
agents are administered, because contrast nephropathy further reduces
clearance. Metformin also reduces hepatic glucose output by inhibiting
glycerophosphate dehydrogenase, which limits gluconeogenic precursors.
Long-term use has been associated with B12 deficiency; the mechanism
is reduced intestinal absorption due to interference with calcium-
dependent membrane transport. Co-administration with cimetidine
increases plasma levels because cimetidine competes for tubular
secretion. Metformin does not cause hypoglycaemia when used as
monotherapy because it does not stimulate insulin secretion; it
improves insulin action without increasing insulin levels.
"""

# Baseline measured against the legacy prompt on the same text:
# approximate counts the legacy prompt produces (used for assertion
# floors only; not exact because LLM output varies).
PRE_REWRITE_BASELINE = {
    "approx_total_triples": 12,
    "approx_causal_share": 0.10,    # ~10% historically
    "approx_related_to_share": 0.40,  # ~40% historically
}


# ──────────────────────────────────────────────────────────────
# Unit-level tests (always run)
# ──────────────────────────────────────────────────────────────

class TestPromptRendering:
    """The new prompt template must render correctly under all configs."""

    def test_causal_bias_prompt_renders_with_full_taxonomy(self):
        from nmem_sym.extract import EXTRACTION_PROMPT_CAUSAL_BIAS
        rendered = EXTRACTION_PROMPT_CAUSAL_BIAS.format(
            domain_line="\nDomain context: pharmacology",
            content="Sample text.",
            causal_types=", ".join(sorted(config.CAUSAL_EDGE_TYPES)),
            mechanism_types=", ".join(sorted(config.MECHANISM_EDGE_TYPES)),
            structural_types=", ".join(sorted(config.STRUCTURAL_EDGE_TYPES)),
            temporal_types=", ".join(sorted(config.TEMPORAL_EDGE_TYPES)),
            associative_types=", ".join(sorted(config.ASSOCIATIVE_EDGE_TYPES)),
        )
        # The taxonomy ordering must be visible to the LLM
        assert "CAUSAL edges" in rendered
        assert "MECHANISM" in rendered
        assert "STRUCTURAL" in rendered
        assert "TEMPORAL" in rendered
        assert "ASSOCIATIVE" in rendered
        # related_to must be marked as last resort
        assert "LAST RESORT" in rendered
        # All causal types appear
        for ct in config.CAUSAL_EDGE_TYPES:
            assert ct in rendered

    def test_causal_bias_prompt_renders_with_empty_categories(self):
        """If a caller passes only a subset of edge types, missing
        categories render as `(none active)` rather than blank."""
        from nmem_sym.extract import EXTRACTION_PROMPT_CAUSAL_BIAS
        rendered = EXTRACTION_PROMPT_CAUSAL_BIAS.format(
            domain_line="",
            content="x",
            causal_types="causes",
            mechanism_types="(none active)",
            structural_types="instance_of",
            temporal_types="(none active)",
            associative_types="related_to",
        )
        assert "(none active)" in rendered

    def test_taxonomy_groups_are_disjoint(self):
        """The category sets must not overlap — otherwise the prompt
        gives the LLM ambiguous guidance on which category an edge
        belongs to."""
        groups = {
            "CAUSAL": config.CAUSAL_EDGE_TYPES,
            "MECHANISM": config.MECHANISM_EDGE_TYPES,
            "STRUCTURAL": config.STRUCTURAL_EDGE_TYPES,
            "TEMPORAL": config.TEMPORAL_EDGE_TYPES,
            "ASSOCIATIVE": config.ASSOCIATIVE_EDGE_TYPES,
            "SELF_MODEL": config.SELF_MODEL_EDGE_TYPES,
            "PROCEDURAL": config.PROCEDURAL_EDGE_TYPES,
        }
        for name_a, set_a in groups.items():
            for name_b, set_b in groups.items():
                if name_a >= name_b:
                    continue
                overlap = set_a & set_b
                assert not overlap, (
                    f"Edge groups {name_a} and {name_b} overlap: {overlap}"
                )

    def test_default_edge_types_is_union_of_groups(self):
        """DEFAULT_EDGE_TYPES must equal the union of all groups."""
        union = (
            config.CAUSAL_EDGE_TYPES
            | config.MECHANISM_EDGE_TYPES
            | config.STRUCTURAL_EDGE_TYPES
            | config.TEMPORAL_EDGE_TYPES
            | config.ASSOCIATIVE_EDGE_TYPES
            | config.SELF_MODEL_EDGE_TYPES
            | config.PROCEDURAL_EDGE_TYPES
        )
        assert union == config.DEFAULT_EDGE_TYPES


class TestMechanismDowngrade:
    """Parse-side enforcement of the required-mechanism contract."""

    @pytest.mark.asyncio
    async def test_causal_without_mechanism_is_downgraded(self):
        from nmem_sym import extract
        client, fake_resp = _fake_client_returning({
            "triples": [
                {"subject": {"label": "A", "type": "entity"},
                 "edge_type": "causes",
                 "object": {"label": "B", "type": "concept"},
                 "confidence": 0.8},
            ]
        })
        triples, _, _ = await extract.extract_triples_llm(
            client, "x", 1, "http://fake/v1",
            edge_types=config.DEFAULT_EDGE_TYPES,
        )
        assert len(triples) == 1
        assert triples[0].edge_type == "correlates_with"
        assert triples[0].mechanism is None

    @pytest.mark.asyncio
    async def test_causal_with_mechanism_is_preserved(self):
        from nmem_sym import extract
        client, _ = _fake_client_returning({
            "triples": [
                {"subject": {"label": "A", "type": "entity"},
                 "edge_type": "causes",
                 "object": {"label": "B", "type": "concept"},
                 "confidence": 0.8,
                 "mechanism": "direct receptor binding"},
            ]
        })
        triples, _, _ = await extract.extract_triples_llm(
            client, "x", 1, "http://fake/v1",
            edge_types=config.DEFAULT_EDGE_TYPES,
        )
        assert len(triples) == 1
        assert triples[0].edge_type == "causes"
        assert triples[0].mechanism == "direct receptor binding"

    @pytest.mark.asyncio
    async def test_non_causal_edges_untouched(self):
        from nmem_sym import extract
        client, _ = _fake_client_returning({
            "triples": [
                {"subject": {"label": "A", "type": "entity"},
                 "edge_type": "related_to",
                 "object": {"label": "B", "type": "concept"},
                 "confidence": 0.5},
                {"subject": {"label": "C", "type": "entity"},
                 "edge_type": "instance_of",
                 "object": {"label": "D", "type": "concept"},
                 "confidence": 0.9},
            ]
        })
        triples, _, _ = await extract.extract_triples_llm(
            client, "x", 1, "http://fake/v1",
            edge_types=config.DEFAULT_EDGE_TYPES,
        )
        assert len(triples) == 2
        assert triples[0].edge_type == "related_to"
        assert triples[1].edge_type == "instance_of"

    @pytest.mark.asyncio
    async def test_empty_string_mechanism_counts_as_missing(self):
        from nmem_sym import extract
        client, _ = _fake_client_returning({
            "triples": [
                {"subject": {"label": "A", "type": "entity"},
                 "edge_type": "causes",
                 "object": {"label": "B", "type": "concept"},
                 "confidence": 0.8,
                 "mechanism": "   "},  # whitespace-only
            ]
        })
        triples, _, _ = await extract.extract_triples_llm(
            client, "x", 1, "http://fake/v1",
            edge_types=config.DEFAULT_EDGE_TYPES,
        )
        assert triples[0].edge_type == "correlates_with"


class TestConcurrencyGuard:
    """0.5.0.1: NMEM_SYM_EXTRACT_MAX_PARALLEL bounds in-flight LLM calls."""

    @pytest.mark.asyncio
    async def test_semaphore_caps_concurrent_requests(self, monkeypatch):
        """When EXTRACT_MAX_PARALLEL=2, at most 2 LLM calls overlap even
        when many extract_triples_llm coroutines run concurrently."""
        monkeypatch.setattr(config.settings, "extract_max_parallel", 2)
        # Clear cached per-loop semaphores so the new limit takes effect
        # in this test's event loop.
        from nmem_sym import extract
        import weakref
        monkeypatch.setattr(extract, "_extract_semaphores", weakref.WeakKeyDictionary())

        import asyncio as aio
        in_flight = 0
        max_in_flight = 0

        async def fake_post(*args, **kwargs):
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await aio.sleep(0.05)
            in_flight -= 1
            fake_resp = MagicMock()
            fake_resp.raise_for_status = MagicMock()
            fake_resp.json.return_value = {
                "choices": [{"message": {"content": '{"triples": []}'}}]
            }
            return fake_resp

        client = MagicMock()
        client.post = fake_post
        await asyncio.gather(*[
            extract.extract_triples_llm(client, "x", i, "http://fake/v1",
                                        edge_types=config.DEFAULT_EDGE_TYPES)
            for i in range(8)
        ])
        assert max_in_flight <= 2, (
            f"semaphore breached: {max_in_flight} concurrent calls when cap=2"
        )

    @pytest.mark.asyncio
    async def test_semaphore_disabled_when_zero(self, monkeypatch):
        """EXTRACT_MAX_PARALLEL=0 disables the semaphore entirely."""
        monkeypatch.setattr(config.settings, "extract_max_parallel", 0)
        from nmem_sym import extract
        sem = extract._get_extract_semaphore()
        assert sem is None

    def test_semaphore_is_per_event_loop(self, monkeypatch):
        """Regression for codex 0.5.0.1 P2: the semaphore must be bound
        per running loop, not globally. Otherwise a process that runs
        `asyncio.run()` more than once (test runners, batch jobs, daemons
        that restart their loop) will hit
        'Semaphore is bound to a different event loop' on the second call.
        """
        monkeypatch.setattr(config.settings, "extract_max_parallel", 4)
        from nmem_sym import extract
        import weakref
        monkeypatch.setattr(extract, "_extract_semaphores", weakref.WeakKeyDictionary())

        # Hold strong references to the semaphores (not their id()): a GC'd
        # object's id() can be reused by the next allocation, which made this
        # assertion flaky depending on test ordering / memory layout.
        seen: list = []

        async def grab():
            sem = extract._get_extract_semaphore()
            assert sem is not None
            async with sem:
                seen.append(sem)

        # Two separate asyncio.run() calls = two distinct loops.
        # Pre-codex-fix: the second call would hit the global semaphore
        # bound to the first loop and raise RuntimeError on `async with`.
        asyncio.run(grab())
        asyncio.run(grab())

        assert len(seen) == 2
        assert seen[0] is not seen[1], (
            "the same Semaphore object was reused across event loops — "
            "the per-loop cache isn't working"
        )


class TestPromptObservedByGuidance:
    """0.5.0.1: prompt must guide observed_by usage for event records."""

    def test_prompt_contains_observed_by_example(self):
        from nmem_sym.extract import EXTRACTION_PROMPT_CAUSAL_BIAS
        rendered = EXTRACTION_PROMPT_CAUSAL_BIAS.format(
            domain_line="",
            content="x",
            causal_types="causes",
            mechanism_types="correlates_with",
            structural_types="observed_by, instance_of",
            temporal_types="temporal_before",
            associative_types="related_to",
        )
        # The deployment report flagged correlates_with being chosen for
        # "X happened in run Y" cases where observed_by would fit better.
        # Verify the prompt now has explicit guidance.
        assert "observed_by" in rendered
        assert "happened in run" in rendered or "happened in" in rendered
        # And explicit reservation note for correlates_with
        assert "Reserve correlates_with" in rendered


class TestLLMFailurePath:
    """The function signature is tuple[list, list] — must always return
    a tuple, even on LLM failure."""

    @pytest.mark.asyncio
    async def test_llm_failure_returns_tuple(self):
        """Regression for 0.4.4: this used to `return []`, causing
        tuple-unpacking errors in _extract_one on every LLM failure."""
        from nmem_sym import extract
        client = MagicMock()
        client.post = AsyncMock(side_effect=RuntimeError("backend down"))
        result = await extract.extract_triples_llm(
            client, "x", 1, "http://fake/v1",
            edge_types=config.DEFAULT_EDGE_TYPES,
        )
        # Must be tuple-unpackable into (triples, rejected, ok); ok=False on a hard failure (T020)
        triples, rejected, ok = result
        assert triples == []
        assert rejected == []
        assert ok is False


# ──────────────────────────────────────────────────────────────
# Integration acceptance gate (only with a real vLLM backend)
# ──────────────────────────────────────────────────────────────

@pytest.mark.skipif(
    not os.environ.get("NMEM_SYM_VLLM_0"),
    reason="acceptance gate — set NMEM_SYM_VLLM_0 to run",
)
class TestSubstrateDistribution:
    """Item E from docs/0.5.0-implementation-plan.md.

    Runs extraction against MECHANISM_RICH_TEXT with the new prompt
    enabled and asserts the resulting edge-type distribution actually
    shifts as the plan promises. Requires a real vLLM backend in the
    env. When run without one, the test is skipped.
    """

    @pytest.mark.asyncio
    async def test_causal_share_clears_threshold(self):
        """Causal share should be at least 15% on mechanism-dense
        content. With the legacy prompt this hovers near 10%."""
        import httpx
        from nmem_sym import extract

        async with httpx.AsyncClient() as client:
            triples, _, _ = await extract.extract_triples_llm(
                client,
                content=MECHANISM_RICH_TEXT,
                ltm_id=999,
                backend_url=config.settings.vllm_backends[0],
                edge_types=config.DEFAULT_EDGE_TYPES,
                domain="pharmacology",
            )

        assert triples, "expected non-empty extraction"
        total = len(triples)
        causal = sum(1 for t in triples if t.edge_type in config.CAUSAL_EDGE_TYPES)
        related = sum(1 for t in triples if t.edge_type in config.ASSOCIATIVE_EDGE_TYPES)
        causal_share = causal / total
        related_share = related / total

        assert causal_share >= 0.15, (
            f"causal share {causal_share:.2%} below 15% floor "
            f"({causal}/{total} triples)"
        )
        assert related_share <= 0.30, (
            f"related_to share {related_share:.2%} above 30% — "
            f"prompt isn't biasing away from associative edges"
        )

    @pytest.mark.asyncio
    async def test_all_causal_edges_have_mechanism(self):
        """Item C: every causal triple must carry a non-empty mechanism."""
        import httpx
        from nmem_sym import extract

        async with httpx.AsyncClient() as client:
            triples, _, _ = await extract.extract_triples_llm(
                client,
                content=MECHANISM_RICH_TEXT,
                ltm_id=998,
                backend_url=config.settings.vllm_backends[0],
                edge_types=config.DEFAULT_EDGE_TYPES,
                domain="pharmacology",
            )
        causal_triples = [t for t in triples if t.edge_type in config.CAUSAL_EDGE_TYPES]
        for t in causal_triples:
            assert t.mechanism and t.mechanism.strip(), (
                f"causal triple {t.subject_label} --{t.edge_type}--> "
                f"{t.object_label} has no mechanism"
            )


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

class TestStatusEdgeDistributionWarnings:
    """0.5.0.1: status CLI warns when the substrate is being starved."""

    def test_high_related_to_share_fires_warning(self):
        from nmem_sym.status import _evaluate_warnings
        health = {
            "subsystems": {},
            "plugins_pending": [],
            "feedback_channels": {
                "predictions": {"pending": 0, "resolved": 0},
                "hypotheses": {"total": 0, "grounded": 0, "speculative": 0},
                "plasticity": {"myelinated": 0, "hebbian_shortcuts": 0},
                "analogies": {"total": 0},
                "activation_traces": {"total": 100, "last_hour": 5},
                "schemas": {"total": 50},
                "edge_distribution": {
                    "causal": 5,
                    "mechanism": 10,
                    "structural": 30,
                    "temporal": 5,
                    "associative": 400,  # 80% of 500
                    "self_model": 25,
                    "procedural": 25,
                    "other": 0,
                    "total": 500,
                },
            },
            "stats": {},
        }
        warnings = _evaluate_warnings(health)
        flat = "\n".join(warnings)
        assert "associative" in flat
        assert "substrate is being" in flat
        assert "NMEM_SYM_EXTRACTION_BIAS_CAUSAL" in flat

    def test_low_causal_share_fires_warning_when_corpus_large(self):
        from nmem_sym.status import _evaluate_warnings
        health = {
            "subsystems": {},
            "plugins_pending": [],
            "feedback_channels": {
                "predictions": {"pending": 0, "resolved": 0},
                "hypotheses": {"total": 0, "grounded": 0, "speculative": 0},
                "plasticity": {"myelinated": 0, "hebbian_shortcuts": 0},
                "analogies": {"total": 0},
                "activation_traces": {"total": 100, "last_hour": 5},
                "schemas": {"total": 50},
                "edge_distribution": {
                    "causal": 5,  # 0.5% causal
                    "mechanism": 150,
                    "structural": 600,
                    "temporal": 50,
                    "associative": 150,  # 15% associative — doesn't trip the assoc rule
                    "self_model": 25,
                    "procedural": 20,
                    "other": 0,
                    "total": 1000,
                },
            },
            "stats": {},
        }
        warnings = _evaluate_warnings(health)
        flat = "\n".join(warnings)
        assert "causal" in flat
        assert "below 5%" in flat or "0.5%" in flat

    def test_small_graph_skips_distribution_warnings(self):
        """No noise when the graph has <200 edges — distribution is too sparse."""
        from nmem_sym.status import _evaluate_warnings
        health = {
            "subsystems": {},
            "plugins_pending": [],
            "feedback_channels": {
                "predictions": {"pending": 0, "resolved": 0},
                "hypotheses": {"total": 0, "grounded": 0, "speculative": 0},
                "plasticity": {"myelinated": 0, "hebbian_shortcuts": 0},
                "analogies": {"total": 0},
                "activation_traces": {"total": 0, "last_hour": 0},
                "schemas": {"total": 0},
                "edge_distribution": {
                    "causal": 1, "mechanism": 2, "structural": 5,
                    "temporal": 1, "associative": 80,  # 80% associative
                    "self_model": 1, "procedural": 0, "other": 0,
                    "total": 90,
                },
            },
            "stats": {},
        }
        warnings = _evaluate_warnings(health)
        flat = "\n".join(warnings)
        assert "substrate is being starved" not in flat, (
            "should not warn on tiny graphs even when distribution is skewed"
        )


def _fake_client_returning(payload: dict):
    """Build an httpx-shaped mock that returns `payload` as JSON."""
    fake_resp = MagicMock()
    fake_resp.raise_for_status = MagicMock()
    fake_resp.json.return_value = {
        "choices": [{"message": {"content": json.dumps(payload)}}],
    }
    client = MagicMock()
    client.post = AsyncMock(return_value=fake_resp)
    return client, fake_resp
