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
            (owner, kind, subject, observation, reasoning, reasoning_emb,
             strength, count, refs_json, status, now) = args
            prev = self.rows.get((owner, kind, subject), {})
            self.rows[(owner, kind, subject)] = {
                "strength": strength, "evidence_count": count, "evidence_refs": refs_json,
                "status": status, "last_reinforced": now, "observation": observation,
                # reasoning COALESCEs (bare reinforce keeps prior account); the embedding is gated on
                # WHETHER new reasoning came (CASE), so text+vector never diverge — new reasoning with a
                # failed embed nulls the vector rather than keeping the stale one.
                "reasoning": reasoning if reasoning is not None else prev.get("reasoning"),
                "reasoning_embedding": (reasoning_emb if reasoning is not None
                                        else prev.get("reasoning_embedding"))}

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
async def test_boot_projection_caps_and_guards_identity_drift(monkeypatch):
    # KI-3: the wake boot-state caps hypotheses and reserves a slot for a generative observation so a
    # run of failures can't produce a pure-caution persona. Seed 4 integrated failure-kind + 1 strength.
    pool = _Pool()
    now = time.time()
    obs = [("bias", "s1"), ("contradiction", "s2"), ("calibration", "s3"), ("drift", "s4"),
           ("strength", "sg")]
    for i, (kind, subj) in enumerate(obs):
        pool.rows[("m", kind, subj)] = {
            "strength": 0.9 - i * 0.01, "evidence_count": 3, "evidence_refs": "[]",
            "status": "integrated", "last_reinforced": now, "observation": f"obs {subj}"}
    boot = await refl.self_model_for_boot(pool, "m", cap=3)
    assert len(boot) == 3                                     # hard cap honored
    assert all(o["provisional"] is True for o in boot)        # framed as falsifiable, never fact
    kinds = [o["kind"] for o in boot]
    assert "strength" in kinds                                # generative slot reserved (drift guard)
    assert sum(1 for k in kinds if k in refl._FAILURE_KINDS) <= 2   # at most cap-1 failure-kind


@pytest.mark.asyncio
async def test_boot_projection_grades_confidence_by_corroboration(monkeypatch):
    # Step 2 (graded confidence): a freshly-integrated observation (n=2) reads 'tentative'; a
    # repeatedly-corroborated one (n=6, high strength) reads 'well-established' — so the wake can weight
    # them and a tentative hunch can't override an established pattern.
    monkeypatch.setattr(config.settings, "reflection_integrate_threshold", 0.5)
    pool = _Pool()
    now = time.time()
    pool.rows[("m", "strength", "fresh")] = {"strength": 0.55, "evidence_count": 2, "evidence_refs": "[]",
                                             "status": "integrated", "last_reinforced": now,
                                             "observation": "a newly noticed strength"}
    pool.rows[("m", "value", "seasoned")] = {"strength": 0.9, "evidence_count": 6, "evidence_refs": "[]",
                                             "status": "integrated", "last_reinforced": now,
                                             "observation": "a long-corroborated value"}
    boot = await refl.self_model_for_boot(pool, "m", cap=3)
    by_subj = {o["subject"]: o for o in boot}
    assert by_subj["fresh"]["confidence_label"] == "tentative"
    assert by_subj["seasoned"]["confidence_label"] == "well-established"
    # confidence is monotone: the seasoned one outweighs the fresh one regardless of list position.
    assert by_subj["seasoned"]["confidence"] > by_subj["fresh"]["confidence"]


def test_confidence_grades_are_monotone_and_bounded():
    # Unit the grader directly: more corroboration + strength ⇒ higher score; bounded [0,1].
    lo = refl._confidence(0.52, 2)      # just integrated
    mid = refl._confidence(0.70, 3)
    hi = refl._confidence(0.90, 6)      # corroboration saturates at 5
    assert lo[1] == "tentative" and mid[1] == "moderately held" and hi[1] == "well-established"
    assert 0.0 <= lo[0] < mid[0] < hi[0] <= 1.0


@pytest.mark.asyncio
async def test_boot_projection_cap1_still_reserves_the_generative_slot():
    # Regression: at cap=1 the guard must still reserve the sole slot for a generative when one exists —
    # a stronger failure observation must NOT seize the only wake slot (the "pure caution" outcome).
    pool = _Pool()
    now = time.time()
    pool.rows[("m", "bias", "f")] = {"strength": 0.95, "evidence_count": 3, "evidence_refs": "[]",
                                     "status": "integrated", "last_reinforced": now, "observation": "bias"}
    pool.rows[("m", "strength", "g")] = {"strength": 0.80, "evidence_count": 3, "evidence_refs": "[]",
                                         "status": "integrated", "last_reinforced": now, "observation": "str"}
    boot = await refl.self_model_for_boot(pool, "m", cap=1)
    assert len(boot) == 1 and boot[0]["kind"] == "strength"   # generative wins the sole slot, not the failure


@pytest.mark.asyncio
async def test_boot_projection_backfills_when_no_generative_exists():
    # If ONLY failure-kind observations are integrated, the guard must not starve the boot-state — it
    # backfills the reserved slot rather than surfacing fewer than the cap.
    pool = _Pool()
    now = time.time()
    for i, subj in enumerate(("a", "b", "c", "d")):
        pool.rows[("m", "bias", subj)] = {
            "strength": 0.9 - i * 0.01, "evidence_count": 3, "evidence_refs": "[]",
            "status": "integrated", "last_reinforced": now, "observation": f"bias {subj}"}
    boot = await refl.self_model_for_boot(pool, "m", cap=3)
    assert len(boot) == 3 and all(o["kind"] == "bias" for o in boot)


@pytest.mark.asyncio
async def test_boot_projection_failure_kinds_decay_faster(monkeypatch):
    # A failure-kind and a generative observation at equal stored strength (0.9), both aged ~2 days: with
    # the 3-day failure tau vs 7-day normal tau, the failure one falls below the integrate threshold
    # (0.9·e^-2/3 ≈ 0.46) and drops out of the wake, while the generative one survives (0.9·e^-2/7 ≈ 0.68).
    monkeypatch.setattr(config.settings, "reflection_decay_tau_s", 7 * 86400.0)
    monkeypatch.setattr(config.settings, "reflection_failure_decay_tau_s", 3 * 86400.0)
    monkeypatch.setattr(config.settings, "reflection_integrate_threshold", 0.5)
    pool = _Pool()
    aged = time.time() - 2 * 86400
    for kind, subj in (("bias", "f"), ("strength", "g")):
        pool.rows[("m", kind, subj)] = {
            "strength": 0.9, "evidence_count": 3, "evidence_refs": "[]",
            "status": "integrated", "last_reinforced": aged, "observation": f"{kind} {subj}"}
    boot = await refl.self_model_for_boot(pool, "m", cap=3)
    kinds = [o["kind"] for o in boot]
    assert "strength" in kinds and "bias" not in kinds        # failure faded faster, generative persists


class _Emb:
    """Fake embedder — record.embed returns a fixed 384-vector so _embed produces a pgvector-text string."""
    def embed(self, text):
        return [0.01] * 384


@pytest.mark.asyncio
async def test_record_captures_reasoning_and_embeds_and_coalesces():
    # Step 3a: a self-observation carries its ACCOUNT (reasoning), vectorized when an embedder is given;
    # a later reinforcement WITHOUT reasoning must not blank the stored account.
    pool = _Pool()
    out = await refl.record_self_observation(
        pool, "m", "bias", "anchoring", "I anchor on my first estimate",
        reasoning="in eps 12/19 confidence_before was high then the outcome refuted", embedder=_Emb())
    assert out is not None
    row = pool.rows[("m", "bias", "anchoring")]
    assert row["reasoning"].startswith("in eps 12/19")
    assert row["reasoning_embedding"] is not None            # embedded to a pgvector-text string
    await refl.record_self_observation(pool, "m", "bias", "anchoring", "I anchor on my first estimate")
    assert pool.rows[("m", "bias", "anchoring")]["reasoning"].startswith("in eps 12/19")  # account preserved


@pytest.mark.asyncio
async def test_reinforce_with_new_reasoning_but_failed_embed_does_not_leave_stale_vector():
    # Adversarial finding #1: text and vector must not diverge. Seed with a good embed, then reinforce
    # with NEW reasoning but NO embedder (embed → None): the vector must drop, not keep the stale one.
    pool = _Pool()
    await refl.record_self_observation(pool, "m", "bias", "anchoring", "obs", reasoning="account one",
                                       embedder=_Emb())
    assert pool.rows[("m", "bias", "anchoring")]["reasoning_embedding"] is not None
    await refl.record_self_observation(pool, "m", "bias", "anchoring", "obs", reasoning="account two now")
    row = pool.rows[("m", "bias", "anchoring")]
    assert row["reasoning"] == "account two now"              # text updated to the new account
    assert row["reasoning_embedding"] is None                # stale vector dropped (not kept), no divergence


@pytest.mark.asyncio
async def test_wrong_dim_embedding_keeps_the_observation_and_drops_only_the_vector():
    # Adversarial finding #2: a wrong-dimension vector must not fail the whole INSERT (dropping the text) —
    # _embed returns None on a dim mismatch so the account is still stored.
    class _BadEmb:
        def embed(self, text):
            return [0.1] * 7                                 # not 384
    pool = _Pool()
    out = await refl.record_self_observation(pool, "m", "value", "care", "I value rigor",
                                             reasoning="the account", embedder=_BadEmb())
    assert out is not None                                    # observation NOT dropped
    row = pool.rows[("m", "value", "care")]
    assert row["reasoning"] == "the account" and row["reasoning_embedding"] is None


@pytest.mark.asyncio
async def test_record_without_embedder_stores_reasoning_but_no_vector():
    pool = _Pool()
    await refl.record_self_observation(pool, "m", "value", "care", "I value getting it right",
                                       reasoning="repeatedly re-checked my work in eps 3/7")
    row = pool.rows[("m", "value", "care")]
    assert row["reasoning"].startswith("repeatedly re-checked")
    assert row["reasoning_embedding"] is None                # no embedder → account stored, not vectorized


async def _digest_stub(*a, **k):
    return {"episodes": [{"id": 1}, {"id": 2}, {"id": 3}], "calibration": {"refuted": {"n": 3}},
            "surprises": []}


@pytest.mark.asyncio
async def test_within_cycle_exact_duplicate_is_not_double_counted(monkeypatch):
    # Correctness (independent of the 3b flag): two drafts with the SAME (kind, subject) in ONE reflection
    # must not bump evidence_count to 2 — that would fabricate a corroboration from a single cycle and
    # prematurely integrate. The run_touched guard records it once.
    pool = _Pool()

    async def llm(*a, **k):
        return [{"kind": "bias", "subject": "anchoring", "observation": "I anchor",
                 "reasoning": "eps 1/2 show it", "evidence_refs": ["1"]},
                {"kind": "bias", "subject": "anchoring", "observation": "I anchor, again",
                 "reasoning": "eps also show it", "evidence_refs": ["2"]}]

    monkeypatch.setattr(refl, "_gather_reasoning_digest", _digest_stub)
    monkeypatch.setattr(refl, "_llm_reflect", llm)
    n = await refl.reflect(pool, "m", ["http://x"], "model")
    assert n == 1
    assert pool.rows[("m", "bias", "anchoring")]["evidence_count"] == 1   # NOT 2 — no self-corroboration


@pytest.mark.asyncio
async def test_semantic_corroboration_reinforces_existing_account(monkeypatch):
    # 3b ON: a draft under a NEW subject whose ACCOUNT matches an existing prior-cycle observation
    # reinforces that row (count 1→2) instead of spawning a near-dup.
    monkeypatch.setattr(config.settings, "reflection_corroboration_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_corroboration_sim_threshold", 0.8)
    pool = _Pool()
    pool.rows[("m", "calibration", "overconfidence")] = {
        "strength": 0.34, "evidence_count": 1, "evidence_refs": "[]", "status": "forming",
        "last_reinforced": time.time() - 99999, "observation": "prior", "reasoning": "prior account",
        "reasoning_embedding": "[0.0]"}

    async def llm(*a, **k):
        return [{"kind": "calibration", "subject": "over-trusting my estimates", "observation": "I over-trust",
                 "reasoning": "same account, different words", "evidence_refs": ["9"]}]

    async def fake_similar(pool_, owner, query, **k):
        return [{"kind": "calibration", "subject": "overconfidence", "observation": "prior",
                 "reasoning": "prior account", "status": "forming", "similarity": 0.92}]

    monkeypatch.setattr(refl, "_gather_reasoning_digest", _digest_stub)
    monkeypatch.setattr(refl, "_llm_reflect", llm)
    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    await refl.reflect(pool, "m", ["http://x"], "model", embedder=_Emb())
    assert ("m", "calibration", "over-trusting my estimates") not in pool.rows   # no near-dup spawned
    assert pool.rows[("m", "calibration", "overconfidence")]["evidence_count"] == 2   # corroborated


@pytest.mark.asyncio
async def test_within_cycle_semantic_match_is_excluded(monkeypatch):
    # The subtle trap: draft 2's account matches draft 1 (written THIS cycle). It must NOT merge into it —
    # exclude_keys(run_touched) blocks self-corroboration, so both become separate forming rows.
    monkeypatch.setattr(config.settings, "reflection_corroboration_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_corroboration_sim_threshold", 0.8)
    pool = _Pool()

    async def llm(*a, **k):
        return [{"kind": "drift", "subject": "s1", "observation": "o1", "reasoning": "acct A",
                 "evidence_refs": ["1"]},
                {"kind": "drift", "subject": "s2", "observation": "o2", "reasoning": "acct A-ish",
                 "evidence_refs": ["2"]}]

    async def fake_similar(pool_, owner, query, **k):
        return [{"kind": "drift", "subject": "s1", "observation": "o1", "reasoning": "acct A",
                 "status": "forming", "similarity": 0.95}]

    monkeypatch.setattr(refl, "_gather_reasoning_digest", _digest_stub)
    monkeypatch.setattr(refl, "_llm_reflect", llm)
    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    await refl.reflect(pool, "m", ["http://x"], "model", embedder=_Emb())
    assert ("m", "drift", "s1") in pool.rows and ("m", "drift", "s2") in pool.rows   # NOT merged
    assert pool.rows[("m", "drift", "s1")]["evidence_count"] == 1
    assert pool.rows[("m", "drift", "s2")]["evidence_count"] == 1


@pytest.mark.asyncio
async def test_exact_match_wins_over_semantic_redirect(monkeypatch):
    # If the draft's exact (kind, subject) already exists, reinforce IT — never redirect onto a merely
    # similar row (that would corrupt a distinct existing belief).
    monkeypatch.setattr(config.settings, "reflection_corroboration_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_corroboration_sim_threshold", 0.8)
    pool = _Pool()
    pool.rows[("m", "bias", "sub")] = {
        "strength": 0.34, "evidence_count": 1, "evidence_refs": "[]", "status": "forming",
        "last_reinforced": time.time() - 99999, "observation": "x", "reasoning": "r", "reasoning_embedding": "[0.0]"}

    async def llm(*a, **k):
        return [{"kind": "bias", "subject": "sub", "observation": "y", "reasoning": "r2", "evidence_refs": ["3"]}]

    async def fake_similar(pool_, owner, query, **k):
        return [{"kind": "bias", "subject": "other", "reasoning": "r", "observation": "x",
                 "status": "forming", "similarity": 0.99}]

    monkeypatch.setattr(refl, "_gather_reasoning_digest", _digest_stub)
    monkeypatch.setattr(refl, "_llm_reflect", llm)
    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    await refl.reflect(pool, "m", ["http://x"], "model", embedder=_Emb())
    assert pool.rows[("m", "bias", "sub")]["evidence_count"] == 2       # exact reinforced
    assert ("m", "bias", "other") not in pool.rows                       # NOT merged onto the similar row


@pytest.mark.asyncio
async def test_invalid_input_is_rejected():
    pool = _Pool()
    assert await refl.record_self_observation(pool, "m", "nonsense_kind", "s", "o") is None
    assert await refl.record_self_observation(pool, "m", "bias", "", "o") is None
    assert await refl.record_self_observation(pool, "m", "bias", "s", "") is None
