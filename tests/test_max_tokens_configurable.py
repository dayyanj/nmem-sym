"""
Acceptance test for configurable LLM max_tokens.

Reported by deployments: the previously-hard-coded `max_tokens=2048`
ceiling on the extraction LLM call truncated JSON responses mid-triple
on larger source content (long-form articles, multi-paragraph LTM
entries). Multi-turn extraction would be the long-term fix; env-var
configurability is the unblock — deployments running larger backends
(8K+ output limits) can raise the ceiling per-call.

Verifies:
  1. Each new env var has a sensible default matching the previously-
     hard-coded value (so existing deployments see no behaviour change).
  2. Env-var overrides take effect after config reload.
  3. The call-site SQL/JSON payloads use the configured value.
"""
import importlib
import os
from unittest.mock import AsyncMock, MagicMock

import pytest

from nmem_sym import config


class TestMaxTokensDefaults:
    """User-facing contract — the defaults match what was hard-coded."""

    def test_extract_max_tokens_defaults_to_2048(self):
        os.environ.pop("NMEM_SYM_EXTRACT_MAX_TOKENS", None)
        importlib.reload(config)
        assert config.settings.extract_max_tokens == 2048

    def test_extract_enrich_max_tokens_defaults_to_256(self):
        os.environ.pop("NMEM_SYM_EXTRACT_ENRICH_MAX_TOKENS", None)
        importlib.reload(config)
        assert config.settings.extract_enrich_max_tokens == 256

    def test_prediction_max_tokens_defaults_to_2048(self):
        os.environ.pop("NMEM_SYM_PREDICTION_MAX_TOKENS", None)
        importlib.reload(config)
        assert config.settings.prediction_max_tokens == 2048

    def test_hypothesis_plausibility_max_tokens_defaults_to_512(self):
        os.environ.pop("NMEM_SYM_HYPOTHESIS_PLAUSIBILITY_MAX_TOKENS", None)
        importlib.reload(config)
        assert config.settings.hypothesis_plausibility_max_tokens == 512

    def test_hypothesis_abductive_max_tokens_defaults_to_1024(self):
        os.environ.pop("NMEM_SYM_HYPOTHESIS_ABDUCTIVE_MAX_TOKENS", None)
        importlib.reload(config)
        assert config.settings.hypothesis_abductive_max_tokens == 1024

    def test_hypothesis_shape_max_tokens_defaults_to_512(self):
        os.environ.pop("NMEM_SYM_HYPOTHESIS_SHAPE_MAX_TOKENS", None)
        importlib.reload(config)
        assert config.settings.hypothesis_shape_max_tokens == 512

    def test_procedural_enrich_max_tokens_defaults_to_512(self):
        os.environ.pop("NMEM_SYM_PROCEDURAL_ENRICH_MAX_TOKENS", None)
        importlib.reload(config)
        assert config.settings.procedural_enrich_max_tokens == 512


class TestMaxTokensOverrides:
    """Env vars actually override the defaults on reload."""

    def test_extract_max_tokens_env_override(self):
        os.environ["NMEM_SYM_EXTRACT_MAX_TOKENS"] = "8192"
        try:
            importlib.reload(config)
            assert config.settings.extract_max_tokens == 8192
        finally:
            os.environ.pop("NMEM_SYM_EXTRACT_MAX_TOKENS", None)
            importlib.reload(config)

    def test_prediction_max_tokens_env_override(self):
        os.environ["NMEM_SYM_PREDICTION_MAX_TOKENS"] = "4096"
        try:
            importlib.reload(config)
            assert config.settings.prediction_max_tokens == 4096
        finally:
            os.environ.pop("NMEM_SYM_PREDICTION_MAX_TOKENS", None)
            importlib.reload(config)


class TestCallSiteUsesConfig:
    """The values flow through to the actual LLM call payloads."""

    @pytest.mark.asyncio
    async def test_extract_uses_config_max_tokens(self, monkeypatch):
        """extract_triples_llm's POST body must use config.settings.extract_max_tokens,
        not the hard-coded 2048. Verified by setting the config to a
        sentinel value and inspecting the captured request."""
        monkeypatch.setattr(config.settings, "extract_max_tokens", 12345)
        monkeypatch.setattr(config.settings, "extract_max_parallel", 0)  # skip semaphore

        from nmem_sym.extract import extract_triples_llm

        captured: dict = {}
        client = MagicMock()
        async def fake_post(url, json=None, timeout=None):
            captured["json"] = json
            resp = MagicMock()
            resp.json = MagicMock(return_value={
                "choices": [{"message": {"content": '{"triples": []}'}}],
            })
            resp.raise_for_status = MagicMock()
            return resp
        client.post = fake_post

        triples, rejected, _ = await extract_triples_llm(
            client=client, ltm_id=1, content="test content",
            edge_types={"causes"}, backend_url="http://x", model="m",
            domain=None,
        )
        assert captured["json"]["max_tokens"] == 12345, (
            "extract_triples_llm must thread config.settings.extract_max_tokens "
            "into the LLM POST body. Hard-coding the limit prevents "
            "deployments with larger backends from extracting long-form "
            "content without JSON truncation."
        )

    @pytest.mark.asyncio
    async def test_hypothesis_plausibility_uses_config(self, monkeypatch):
        monkeypatch.setattr(config.settings, "hypothesis_plausibility_max_tokens", 9999)

        from nmem_sym import hypothesis as hyp_mod
        from nmem_sym.hypothesis import HypothesisCandidate

        captured: dict = {}
        async def fake_post(url, json=None, timeout=None):
            captured["json"] = json
            resp = MagicMock()
            resp.json = MagicMock(return_value={
                "choices": [{"message": {"content": '{"plausibility": 0.5}'}}],
            })
            resp.raise_for_status = MagicMock()
            return resp
        client = MagicMock()
        client.post = fake_post

        c = HypothesisCandidate(
            path_node_ids=[1, 2], path_labels=["a", "b"],
            path_edge_types=["causes"], path_edge_ids=[1],
            hop_count=1, novelty_score=0.5,
        )
        await hyp_mod.score_plausibility(
            client, [c], "http://x", "m",
            domain="general", seed_query="test",
        )
        assert captured["json"]["max_tokens"] == 9999

    @pytest.mark.asyncio
    async def test_shape_helper_uses_config(self, monkeypatch):
        """The shape generator helper (_call_shape_llm) used by
        mechanistic / counterfactual / exception / analogical_completion
        threads HYPOTHESIS_SHAPE_MAX_TOKENS through."""
        monkeypatch.setattr(config.settings, "hypothesis_shape_max_tokens", 7777)

        from nmem_sym.hypothesis import _call_shape_llm

        captured: dict = {}
        async def fake_post(url, json=None, timeout=None):
            captured["json"] = json
            resp = MagicMock()
            resp.json = MagicMock(return_value={
                "choices": [{"message": {"content": '{}'}}],
            })
            resp.raise_for_status = MagicMock()
            return resp
        client = MagicMock()
        client.post = fake_post

        await _call_shape_llm(client, "http://x", "m", "test prompt")
        assert captured["json"]["max_tokens"] == 7777
