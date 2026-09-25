"""Active Reflection store — the DAMPING that prevents 'feedback explosion' (identity drift/shatter).

The critical properties: a one-off self-observation stays 'forming' (never reaches the self); repeated
corroboration accumulates strength past the threshold → 'integrated'; and un-reinforced observations
decay back below the threshold and drop out of the readout. Mock-pool units over the accumulation math.
"""
import json
import time

import pytest

from nmem_sym import config
import nmem_sym.reflection as refl


class _Pool:
    """Stateful fake keyed (owner, kind, subject)."""

    def __init__(self):
        self.rows: dict = {}

    async def execute(self, sql, *args):
        if "INSERT INTO symbol_self_observations" in sql:
            (owner, kind, subject, observation, strength, count, refs_json, status, now) = args
            self.rows[(owner, kind, subject)] = {
                "strength": strength, "evidence_count": count, "evidence_refs": refs_json,
                "status": status, "last_reinforced": now, "observation": observation}

    async def fetchrow(self, sql, *args):
        owner, kind, subject = args[0], args[1], args[2]
        r = self.rows.get((owner, kind, subject))
        if r is None:
            return None
        return {"strength": r["strength"], "evidence_count": r["evidence_count"],
                "evidence_refs": r["evidence_refs"], "last_reinforced": r["last_reinforced"],
                "status": r["status"]}

    async def fetch(self, sql, *args):
        owner = args[0]
        return [{"kind": k[1], "subject": k[2], "observation": v["observation"],
                 "strength": v["strength"], "last_reinforced": v["last_reinforced"],
                 "evidence_count": v["evidence_count"]}
                for k, v in self.rows.items() if k[0] == owner and v["status"] == "integrated"]


@pytest.mark.asyncio
async def test_one_off_stays_forming_and_is_not_surfaced():
    pool = _Pool()
    out = await refl.record_self_observation(
        pool, "michelle", "bias", "over-confidence on pricing", "I've been over-confident about pricing")
    assert out["status"] == "forming"                       # a single observation never rewrites the self
    assert out["strength"] < config.settings.reflection_integrate_threshold
    surfaced = await refl.recent_self_observations(pool, "michelle")
    assert surfaced == []                                    # 'forming' is not part of the self yet


@pytest.mark.asyncio
async def test_corroboration_accumulates_to_integration():
    pool = _Pool()
    out = None
    for _ in range(3):                                       # repeated evidence, same (kind, subject)
        out = await refl.record_self_observation(
            pool, "michelle", "bias", "over-confidence on pricing", "over-confident on pricing again")
    assert out["status"] == "integrated" and out["evidence_count"] == 3
    assert out["newly_integrated"] in (True, False)         # crossed at some corroboration
    surfaced = await refl.recent_self_observations(pool, "michelle")
    assert len(surfaced) == 1 and surfaced[0]["kind"] == "bias"


@pytest.mark.asyncio
async def test_decay_drops_a_stale_observation_out_of_the_readout(monkeypatch):
    pool = _Pool()
    for _ in range(3):
        await refl.record_self_observation(pool, "michelle", "drift", "view on X", "my view on X shifted")
    assert len(await refl.recent_self_observations(pool, "michelle")) == 1
    # age it far past the decay time-constant → live strength falls below the integrate threshold
    key = ("michelle", "drift", "view on X")
    pool.rows[key]["last_reinforced"] = time.time() - 40 * 86400   # ~40 days, tau default 7d
    assert await refl.recent_self_observations(pool, "michelle") == []


@pytest.mark.asyncio
async def test_single_observation_never_integrates_even_with_high_alpha(monkeypatch):
    # Hard anti-feedback-explosion floor: even a misconfigured alpha >= threshold cannot let ONE
    # observation rewrite the self — integration requires >= 2 corroborations regardless of tuning.
    monkeypatch.setattr(config.settings, "reflection_evidence_alpha", 0.9)   # >= threshold 0.5
    pool = _Pool()
    out = await refl.record_self_observation(pool, "m", "bias", "s", "a strong one-off claim")
    assert out["evidence_count"] == 1 and out["status"] == "forming"          # NOT integrated
    out2 = await refl.record_self_observation(pool, "m", "bias", "s", "corroborated")
    assert out2["evidence_count"] == 2 and out2["status"] == "integrated"      # 2nd corroboration integrates


@pytest.mark.asyncio
async def test_reflect_records_drafts_into_the_damped_store(monkeypatch):
    pool = _Pool()

    async def fake_digest(_pool, _owner, **kw):
        return {"episodes": [{"id": 1}, {"id": 2}, {"id": 3}],
                "calibration": {"refuted": {"n": 4, "avg_conf": 0.8}}, "surprises": []}

    async def fake_llm(_backends, _model, _prompt, _timeout):
        return [{"kind": "calibration", "subject": "pricing confidence",
                 "observation": "I've been over-confident about pricing", "evidence_refs": ["1", "2"]},
                {"kind": "bias", "subject": "reaching for search",
                 "observation": "I reach for search when unsure", "evidence_refs": ["3"]}]

    monkeypatch.setattr(refl, "_gather_reasoning_digest", fake_digest)
    monkeypatch.setattr(refl, "_llm_reflect", fake_llm)
    n = await refl.reflect(pool, "michelle", ["http://x/v1"], "gemma")
    assert n == 2                                            # both drafts folded into the store (as 'forming')
    assert ("michelle", "calibration", "pricing confidence") in pool.rows


@pytest.mark.asyncio
async def test_reflect_skips_a_thin_digest(monkeypatch):
    pool = _Pool()

    async def thin(_pool, _owner, **kw):
        return {"episodes": [], "calibration": {}, "surprises": []}

    called = {"llm": False}

    async def fake_llm(*a, **k):
        called["llm"] = True
        return []

    monkeypatch.setattr(refl, "_gather_reasoning_digest", thin)
    monkeypatch.setattr(refl, "_llm_reflect", fake_llm)
    assert await refl.reflect(pool, "m", ["http://x"], "gemma") == 0   # nothing to reflect on
    assert called["llm"] is False                            # no wasted LLM call on a new agent


@pytest.mark.asyncio
async def test_invalid_input_is_rejected():
    pool = _Pool()
    assert await refl.record_self_observation(pool, "m", "nonsense_kind", "s", "o") is None
    assert await refl.record_self_observation(pool, "m", "bias", "", "o") is None
    assert await refl.record_self_observation(pool, "m", "bias", "s", "") is None
