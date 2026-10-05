"""Curated plasticity — the efficacy gate on Modulate (docs/integrated-agency-plasticity-design.md §7).

The FUTILITY variant of Phase 2: modulate_for_decision must stop injecting a corrective strategy whose
operational efficacy has proven persistently HURT ("failed N times"), driven by the durable
corrective_efficacy rollup — WITHOUT mutating that rollup (the 2.5 consolidation gate still reads it).
Reuses test_reflection's mock helpers to drive the real modulate_for_decision; only the new gate is under
test. Gate OFF must be byte-identical (the persistently-hurt strategy is still offered).
"""
import os
import sys

import pytest

from nmem_sym import config
from nmem_sym import reflection as refl
# reuse test_reflection's mock helpers (the Pool/embedder/seeders that already drive
# modulate_for_decision). Ensure the tests dir is importable for the sibling import.
sys.path.insert(0, os.path.dirname(__file__))
from test_reflection import _Emb, _Pool, _mod_hit, _seed_modulate_obs  # noqa: E402

pytestmark = pytest.mark.asyncio


async def _run(monkeypatch, *, gate_on, trials, score):
    monkeypatch.setattr(config.settings, "reflection_modulate_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_modulate_efficacy_gate_enabled", gate_on)
    monkeypatch.setattr(config.settings, "reflection_modulate_efficacy_min_trials", 3)
    monkeypatch.setattr(config.settings, "reflection_modulate_efficacy_floor", -2.0)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="path-fixation", strength=0.6,
                       corrective_strategy="[try-alternative] pivot to a broad search")
    row = pool.rows[("m", "bias", "path-fixation")]
    row["evidence_count"] = 3                    # push above 'tentative'
    row["corrective_efficacy_trials"] = trials   # the durable efficacy rollup the gate reads
    row["corrective_efficacy_score"] = score

    async def fake_similar(pool_, owner, query, **k):
        return [_mod_hit("bias", "path-fixation", 0.6, 3)]
    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    return await refl.modulate_for_decision(pool, "m", "trying the repo again", embedder=_Emb(),
                                            action_ref="t")


async def test_gate_off_still_injects_persistently_hurt(monkeypatch):
    # OFF → byte-identical: a persistently-hurt strategy is STILL offered (today's behaviour)
    out = await _run(monkeypatch, gate_on=False, trials=5, score=-5.0)
    assert len(out) == 1 and out[0]["strategy"].startswith("[try-alternative]")


async def test_gate_on_skips_persistently_hurt(monkeypatch):
    # ON + failed N times (trials>=3, score<=-2) → not injected
    out = await _run(monkeypatch, gate_on=True, trials=5, score=-5.0)
    assert out == []


async def test_gate_on_allows_an_effective_strategy(monkeypatch):
    # ON but net-helped efficacy → still offered (only futile steps are gated)
    out = await _run(monkeypatch, gate_on=True, trials=5, score=3.0)
    assert len(out) == 1


async def test_gate_on_spares_thin_evidence(monkeypatch):
    # ON but too few trials (< min) → don't retire on thin evidence
    out = await _run(monkeypatch, gate_on=True, trials=2, score=-2.0)
    assert len(out) == 1


# ── Guard-rung parity ─────────────────────────────────────────────────────────────────────────────
# Guard fires on the TOP band and SUPERSEDES Modulate for the hunch, so a persistently-hurt step on a
# well-established hunch would bypass the Modulate gate. Guard must drop the STEP but still gate STEPLESS.
from test_reflection import _mod_hit, _seed_modulate_obs  # noqa: E402  (already imported _Emb/_Pool above)


async def _run_guard(monkeypatch, *, gate_on, trials, score):
    monkeypatch.setattr(config.settings, "reflection_guard_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_modulate_efficacy_gate_enabled", gate_on)
    monkeypatch.setattr(config.settings, "reflection_modulate_efficacy_min_trials", 3)
    monkeypatch.setattr(config.settings, "reflection_modulate_efficacy_floor", -2.0)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="repeats a dead-end",
                       corrective_strategy="[try-alternative] pivot on repeat")
    row = pool.rows[("m", "bias", "repeats a dead-end")]
    row["corrective_efficacy_trials"] = trials
    row["corrective_efficacy_score"] = score

    async def fake_similar(pool_, owner, query, **k):
        return [_mod_hit("bias", "repeats a dead-end", 0.9, 5)]   # score 0.95 → well-established → Guard
    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    return await refl.guard_for_decision(pool, "m", "about to retry the same call", embedder=_Emb(),
                                         action_ref="tG")


async def test_guard_gate_off_still_carries_persistently_hurt_step(monkeypatch):
    # OFF → byte-identical: Guard still carries the persistently-hurt step (today's behaviour)
    out = await _run_guard(monkeypatch, gate_on=False, trials=5, score=-5.0)
    assert len(out) == 1 and out[0]["strategy"] == "[try-alternative] pivot on repeat"


async def test_guard_gate_on_drops_step_but_still_gates_stepless(monkeypatch):
    # ON + persistently hurt → the hunch STILL gates (pause & verify), but WITHOUT the hurt step
    out = await _run_guard(monkeypatch, gate_on=True, trials=5, score=-5.0)
    assert len(out) == 1                                          # Guard still fires (its value is the gate)
    assert out[0]["confidence_label"] == "well-established"
    assert out[0]["strategy"] is None                             # the persistently-hurt step is dropped


async def test_guard_gate_on_keeps_an_effective_step(monkeypatch):
    # ON but net-helped → the step rides along (only futile steps are dropped)
    out = await _run_guard(monkeypatch, gate_on=True, trials=5, score=3.0)
    assert len(out) == 1 and out[0]["strategy"] == "[try-alternative] pivot on repeat"


async def test_guard_gate_on_spares_thin_evidence(monkeypatch):
    # ON but too few trials (< min) → keep the step; don't retire on thin evidence
    out = await _run_guard(monkeypatch, gate_on=True, trials=2, score=-5.0)
    assert len(out) == 1 and out[0]["strategy"] == "[try-alternative] pivot on repeat"
