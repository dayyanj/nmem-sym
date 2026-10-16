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


@pytest.fixture(autouse=True)
def _neutralize_resolve_grace(monkeypatch):
    # The judging tests seed influences at "now" and resolve them immediately; the prod 30-min grace floor
    # (reflection_resolve_grace_s) would exclude them. Zero it here so those tests exercise the JUDGING logic;
    # the dedicated fresh-first test sets a positive grace explicitly to prove the floor.
    monkeypatch.setattr(config.settings, "reflection_resolve_grace_s", 0.0)


class _Pool:
    """Stateful fake for the self-observation store (keyed (owner, kind, subject)) + the Phase-2.0
    influence ledger (keyed by id). Branches on the SQL so both tables share one fake."""

    def __init__(self):
        self.rows: dict = {}          # obs: (owner, kind, subject) -> dict
        self.influences: dict = {}    # id -> ledger row
        self.proposals: dict = {}     # (owner, kind, subject) -> probe proposal (open)
        self.episodes: list = []      # 2.4b: symbol_episodes (chronological; {owner_agent, verification_reason})
        self.procedures: list = []    # 2.5a: symbol_procedures minted by consolidation
        self.goals: dict = {}         # 2.3c+: symbol_goals by id -> {owner_agent, status, objective}
        self._next_id = 1
        self._next_proc_id = 1

    # 2.5a: the mint runs inside `async with pool.acquire() as conn: async with conn.transaction():` — the
    # fake pool acts as its own connection (no real tx; statements apply immediately, which is fine here).
    def acquire(self):
        return self

    def transaction(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def execute(self, sql, *args):
        if "SET consolidated_procedure_id=$4, consolidated_at=$5" in sql:           # 2.5a link real proc id
            owner, kind, subject, pid, now = args
            r = self.rows.get((owner, kind, subject))
            if r is not None:
                r["consolidated_procedure_id"] = pid
                r["consolidated_at"] = now
            return None
        if "INSERT INTO symbol_self_observations" in sql:
            (owner, kind, subject, observation, reasoning, reasoning_emb,
             strength, count, refs_json, status, claim_form, now) = args
            prev = self.rows.get((owner, kind, subject), {})
            self.rows[(owner, kind, subject)] = {
                "strength": strength, "evidence_count": count, "evidence_refs": refs_json,
                "status": status, "last_reinforced": now, "observation": observation,
                # reasoning COALESCEs (bare reinforce keeps prior account); the embedding is gated on
                # WHETHER new reasoning came (CASE), so text+vector never diverge — new reasoning with a
                # failed embed nulls the vector rather than keeping the stale one.
                "reasoning": reasoning if reasoning is not None else prev.get("reasoning"),
                "reasoning_embedding": (reasoning_emb if reasoning is not None
                                        else prev.get("reasoning_embedding")),
                # claim_form COALESCEs like reasoning — a bare corroboration keeps the prior claim.
                "claim_form": claim_form if claim_form is not None else prev.get("claim_form")}
        elif "WITH claim AS" in sql and "SET efficacy" in sql:                # record_efficacy (ATOMIC stamp + rollup)
            # Claim the modulate ledger row (efficacy IS NULL) and, iff won, bump the obs rollup — mirroring
            # the single-statement atomicity. Checked BEFORE the resolve_influence CTE (both start "WITH claim
            # AS"). Returns the OUTER update's status string (record_efficacy reads it): "UPDATE 1" iff the
            # claim won AND the obs row exists (deltas may be 0 for untested/sibling), else "UPDATE 0".
            (iid, efficacy, reason, now, trials_delta, score_delta, count_trial) = args
            inf = self.influences.get(iid)
            if inf is not None and inf.get("rung") in ("modulate", "guard") and inf.get("efficacy") is None:
                inf.update(efficacy=efficacy, efficacy_reason=reason, efficacy_at=now)
                r = self.rows.get((inf["owner_agent"], inf["obs_kind"], inf["obs_subject"]))
                if r is not None:
                    r["corrective_efficacy_trials"] = (r.get("corrective_efficacy_trials") or 0) + trials_delta
                    r["corrective_efficacy_score"] = (r.get("corrective_efficacy_score") or 0.0) + score_delta
                    # 2.9 enforcement: ignore-streak — only on the counted pass; +1 on not_applied, reset on any
                    # engaged verdict, unchanged on untested (mirrors the SQL CASE).
                    if count_trial:
                        cur = r.get("corrective_not_applied_streak") or 0
                        if efficacy == "not_applied":
                            r["corrective_not_applied_streak"] = cur + 1
                        elif efficacy in ("helped", "neutral", "hurt", "inconclusive"):
                            r["corrective_not_applied_streak"] = 0
                    return "UPDATE 1"
            return "UPDATE 0"
        elif "WITH claim AS" in sql:                                          # resolve_influence (ATOMIC, claim-first)
            # CLAIM the influence conditionally (cause IS NULL), then write the belief ONLY if the claim
            # won — mirrors the real single-statement atomicity + concurrency safety. Applies BOTH or
            # NEITHER; a raised exception before this point writes NEITHER. Checked BEFORE the legacy branch
            # (the CTE also CONTAINS "UPDATE symbol_self_observations SET strength" as a substring).
            (cause, delta, now, iid, new, count, status, now2, owner, kind, subject) = args
            inf = self.influences.get(iid)
            if inf is not None and inf["cause"] is None:                       # claim wins only if still pending
                inf.update(cause=cause, delta=delta, applied=True, resolved_at=now)
                r = self.rows.get((owner, kind, subject))
                if r is not None:                                             # belief writes iff claim won
                    r.update(strength=new, evidence_count=count, status=status, last_reinforced=now2)
        elif "UPDATE symbol_self_observations SET strength" in sql:           # (legacy solo write path)
            owner, kind, subject, new, count, status, now = args
            r = self.rows.get((owner, kind, subject))
            if r is not None:
                r.update(strength=new, evidence_count=count, status=status, last_reinforced=now)
        elif "SET cause='abstain'" in sql and "created_at < $3" in sql:       # fresh-first expire sweep
            owner, now, floor = args
            for inf in self.influences.values():
                if (inf["owner_agent"] == owner and inf["rung"] in ("surface", "modulate", "guard")
                        and inf["cause"] is None and (inf.get("created_at") or 0) < floor):
                    inf.update(cause="abstain", resolved_at=now)
        elif "UPDATE symbol_self_observation_influences SET cause" in sql:    # resolve_influence (ledger-only)
            iid, cause, delta, applied, now = args
            inf = self.influences.get(iid)
            if inf is not None:
                inf.update(cause=cause, delta=delta, applied=applied, resolved_at=now)
        elif "INSERT INTO symbol_probe_proposals" in sql:                     # run_probe_cycle (upsert open)
            owner, kind, subject, claim, plan, score, conf, prox, interference, now = args
            prev = self.proposals.get((owner, kind, subject))
            pid = prev["id"] if (prev and not prev.get("executed")) else self._next_id
            if pid == self._next_id:
                self._next_id += 1
            self.proposals[(owner, kind, subject)] = {
                "id": pid, "owner_agent": owner, "obs_kind": kind, "obs_subject": subject,
                "claim": claim, "probe_plan": plan, "candidate_score": score, "confidence": conf,
                "failure_proximity": prox, "interference": interference, "executed": False,
                "outcome": None, "cause": None, "created_at": now}
        elif "UPDATE symbol_probe_proposals SET executed" in sql:             # run_probe_execution (mark)
            pid, outcome, cause = args
            for p in self.proposals.values():
                if p.get("id") == pid:
                    p.update(executed=True, outcome=outcome, cause=cause)
        elif "SET corrective_strategy" in sql:                               # derive_corrective_strategies
            owner, kind, subject, strat, now = args
            r = self.rows.get((owner, kind, subject))
            if r is not None:
                r.update(corrective_strategy=strat, corrective_strategy_at=now)

    async def fetchval(self, sql, *args):
        if "INSERT INTO symbol_procedures" in sql:                          # 2.5a mint
            pid = self._next_proc_id
            self._next_proc_id += 1
            self.procedures.append({"id": pid, "name": args[0], "description": args[1],
                                    "trigger_description": args[3], "metadata": args[10]})
            return pid
        if "corrective_strategy IS NOT NULL" in sql and "kind = ANY" in sql:  # modulate pre-check
            owner, kinds = args[0], args[1]
            for (o, k, _s), v in self.rows.items():
                if (o == owner and v.get("status") == "integrated"
                        and v.get("reasoning_embedding") is not None
                        and v.get("corrective_strategy") and k in kinds):
                    return 1
            return None
        if sql.strip().startswith("SELECT corrective_strategy"):             # modulate per-candidate fetch
            owner, kind, subject = args[0], args[1], args[2]
            r = self.rows.get((owner, kind, subject))
            return r.get("corrective_strategy") if r else None
        if "SELECT 1 FROM symbol_self_observations" in sql and "kind = ANY" in sql:  # guard pre-check
            owner, kinds = args[0], args[1]
            for (o, k, _s), v in self.rows.items():
                if (o == owner and v.get("status") == "integrated"
                        and v.get("reasoning_embedding") is not None and k in kinds):
                    return 1
            return None
        if "consolidated_procedure_id IS NOT NULL" in sql:                    # 2.5b consolidated_steps has_any
            owner = args[0]
            for (o, _k, _s), v in self.rows.items():
                if (o == owner and v.get("status") == "integrated" and v.get("reasoning_embedding") is not None
                        and v.get("consolidated_procedure_id") is not None):
                    return 1
            return None
        if "SELECT 1 FROM symbol_self_observations" in sql:                   # surface pre-check
            owner = args[0]
            for (o, _k, _s), v in self.rows.items():
                if o == owner and v.get("status") == "integrated" and v.get("reasoning_embedding") is not None:
                    return 1
            return None
        if "INSERT INTO symbol_self_observation_influences" in sql:           # record_influence (upsert)
            owner, obs_kind, obs_subject, action_ref, rung, conf, injected, now = args
            if action_ref is not None:                   # dedup on (owner, kind, subject, action_ref)
                for inf in self.influences.values():
                    if (inf["owner_agent"], inf["obs_kind"], inf["obs_subject"], inf["action_ref"]) \
                            == (owner, obs_kind, obs_subject, action_ref):
                        inf["rung"], inf["confidence_at_decision"] = rung, conf   # ON CONFLICT DO UPDATE
                        inf["injected_strategy"] = injected
                        return inf["id"]
            iid = self._next_id
            self._next_id += 1
            self.influences[iid] = {
                "id": iid, "owner_agent": owner, "obs_kind": obs_kind, "obs_subject": obs_subject,
                "action_ref": action_ref, "rung": rung, "confidence_at_decision": conf,
                "injected_strategy": injected, "cause": None, "applied": False, "delta": None,
                "created_at": now, "resolved_at": None}
            return iid
        return None

    async def fetchrow(self, sql, *args):
        if "FROM symbol_procedures WHERE id" in sql:                          # 2.5b consolidated_steps_for_decision
            want_active = "status='active'" in sql or "status = 'active'" in sql
            for p in self.procedures:
                if p.get("id") == args[0] and (not want_active or p.get("status", "active") == "active"):
                    return {"expected_outcome": p.get("expected_outcome"), "description": p.get("description")}
            return None
        if "FROM symbol_goals g" in sql and "LATERAL" in sql:                 # _strategy_application_evidence
            gid, after, owner = args[0], args[1], args[2]                     # time-matched to the attempt (>= after)
            g = self.goals.get(gid)
            if g is None or (g.get("owner_agent") not in (owner, None)):
                return None
            eps = sorted([e for e in self.episodes if e.get("goal_id") == gid
                          and (e.get("created_at") is None or e.get("created_at") >= after)],
                         key=lambda e: e.get("created_at") or 0)
            ep = eps[0] if eps else {}                                        # LEFT JOIN LATERAL → NULLs if none
            return {"gstatus": g.get("status"), "objective": g.get("objective"),
                    "outcome_status": ep.get("outcome_status"), "estatus": ep.get("status"),
                    "lessons": ep.get("lessons"), "error_text": ep.get("error_text"),
                    "verification_reason": ep.get("verification_reason"),
                    "actual_outcome": ep.get("actual_outcome"),              # Slice A trace
                    "attempted_strategy": ep.get("attempted_strategy")}      # Slice B pre-outcome intent
        if "FOR UPDATE" in sql and "consolidated_procedure_id FROM symbol_self_observations" in sql:  # 2.5a mint lock
            r = self.rows.get((args[0], args[1], args[2]))
            if r is None:
                return None
            return {"status": r.get("status"), "strength": r.get("strength"),
                    "evidence_count": r.get("evidence_count"), "last_reinforced": r.get("last_reinforced"),
                    "corrective_strategy": r.get("corrective_strategy"),
                    "eff_trials": r.get("corrective_efficacy_trials") or 0,
                    "eff_score": r.get("corrective_efficacy_score") or 0.0,
                    "consolidated_procedure_id": r.get("consolidated_procedure_id")}
        if "FROM symbol_self_observation_influences" in sql:                  # resolve_influence load
            inf = self.influences.get(args[0])
            if inf is not None and inf["cause"] is None:
                return {"owner_agent": inf["owner_agent"], "obs_kind": inf["obs_kind"],
                        "obs_subject": inf["obs_subject"]}
            return None
        if "corrective_efficacy_trials AS trials" in sql:                     # corrective_efficacy read (2.3c) + Guard combined fetch
            r = self.rows.get((args[0], args[1], args[2]))
            if r is None:
                return None
            return {"strategy": r.get("corrective_strategy"),                  # present for Guard's strategy+efficacy row (ignored by trials/score-only readers)
                    "trials": r.get("corrective_efficacy_trials") or 0,
                    "score": r.get("corrective_efficacy_score") or 0.0}
        if "ORDER BY strength DESC LIMIT 1" in sql and "kind = ANY" in sql:   # thrash gate global-fallback hunch
            owner, kinds = args[0], args[1]
            cands = [(k, v) for k, v in self.rows.items() if k[0] == owner and k[1] in kinds]
            if not cands:
                return None
            (o, kind, subj), v = max(cands, key=lambda kv: kv[1].get("strength") or 0.0)
            return {"kind": kind, "subject": subj, "observation": v.get("observation"),
                    "strength": v.get("strength"), "evidence_count": v.get("evidence_count"),
                    "last_reinforced": v.get("last_reinforced"),
                    "corrective_strategy": v.get("corrective_strategy")}
        owner, kind, subject = args[0], args[1], args[2]                      # obs row
        r = self.rows.get((owner, kind, subject))
        if r is None:
            return None
        return {"strength": r["strength"], "evidence_count": r["evidence_count"],
                "evidence_refs": r["evidence_refs"], "last_reinforced": r["last_reinforced"],
                "status": r["status"]}

    async def fetch(self, sql, *args):
        if "corrective_efficacy_trials >= $3" in sql:                        # 2.5a consolidation_candidates
            owner, kinds, trials_min = args[0], args[1], args[2]
            out = []
            for (o, k, s), v in self.rows.items():
                if (o == owner and v.get("status") == "integrated" and k in kinds
                        and v.get("corrective_strategy")
                        and v.get("consolidated_procedure_id") is None
                        and (v.get("corrective_efficacy_trials") or 0) >= trials_min):
                    out.append({"kind": k, "subject": s, "observation": v.get("observation"),
                                "reasoning": v.get("reasoning"),
                                "corrective_strategy": v.get("corrective_strategy"),
                                "strength": v.get("strength"), "evidence_count": v.get("evidence_count"),
                                "last_reinforced": v.get("last_reinforced"),
                                "eff_trials": v.get("corrective_efficacy_trials") or 0,
                                "eff_score": v.get("corrective_efficacy_score") or 0.0})
            return out
        if "FROM symbol_episodes" in sql and "verification_reason" in sql:    # _recent_thrash / digest
            if len(args) == 2:                           # (owner, limit)
                owner, limit = args[0], args[1]
                if "IS NULL" in sql:                     # isolated: owner-stamped OR NULL-owned are hers
                    rows = [e for e in self.episodes if e.get("owner_agent") in (owner, None)]
                else:                                    # shared graph: STRICTLY this owner
                    rows = [e for e in self.episodes if e.get("owner_agent") == owner]
            else:                                        # legacy unscoped fallback (limit,)
                rows = list(self.episodes)
                limit = args[0]
            rows = list(reversed(rows))[:int(limit)]     # ORDER BY created_at DESC
            if sql.strip().startswith("SELECT verification_reason"):   # _recent_thrash: that col only
                return [{"verification_reason": e.get("verification_reason")} for e in rows]
            _cols = ("id", "source", "action_type", "status", "predicted_outcome", "actual_outcome",
                     "confidence_before", "confidence_after", "lessons", "error_text", "verification_reason")
            return [{c: e.get(c) for c in _cols} for e in rows]        # _gather_reasoning_digest: full episode
        if "JOIN symbol_self_observations" in sql:                            # resolve_surface_influences
            owner, limit = args[0], args[1]
            fresh = "ORDER BY i.created_at DESC" in sql                       # fresh-first mode
            floor = args[2] if (fresh and len(args) > 2) else None            # grace floor (now - grace)
            out = []
            for inf in self.influences.values():
                if (inf["owner_agent"] == owner and inf["rung"] in ("surface", "modulate", "guard")
                        and inf["cause"] is None):
                    if floor is not None and (inf.get("created_at") or 0) > floor:
                        continue                                             # too fresh — pursuit may be in-flight
                    obs = self.rows.get((owner, inf["obs_kind"], inf["obs_subject"]))
                    if obs is None:                                          # JOIN drops a missing hunch
                        continue
                    out.append({"id": inf["id"], "obs_kind": inf["obs_kind"],
                                "obs_subject": inf["obs_subject"], "rung": inf["rung"],
                                "action_ref": inf.get("action_ref"), "created_at": inf.get("created_at"),
                                "observation": obs.get("observation"), "reasoning": obs.get("reasoning"),
                                "claim_form": obs.get("claim_form"),      # SELECT o.claim_form (f89c66b)
                                "injected_strategy": inf.get("injected_strategy")})
            # fresh-first: newest created_at first; legacy: oldest id first.
            out.sort(key=(lambda r: (r.get("created_at") or 0)) if fresh else (lambda r: r["id"]),
                     reverse=fresh)
            return out[:limit]
        if "FROM symbol_probe_proposals" in sql and "interference = 'low'" in sql:   # run_probe_execution
            owner, limit = args[0], args[1]
            props = [p for p in self.proposals.values()
                     if p.get("owner_agent") == owner and not p.get("executed")
                     and p.get("interference") == "low"]
            props.sort(key=lambda p: (p.get("candidate_score") or 0.0), reverse=True)
            return [{"id": p["id"], "obs_kind": p["obs_kind"], "obs_subject": p["obs_subject"],
                     "claim": p.get("claim"), "probe_plan": p.get("probe_plan"),
                     "confidence": p.get("confidence"), "interference": p.get("interference")}
                    for p in props][:limit]
        if "corrective_strategy IS NULL" in sql:                              # derive_corrective_strategies
            owner, kinds, limit = args[0], args[1], args[2]
            out = [{"kind": k[1], "subject": k[2], "observation": v.get("observation"),
                    "reasoning": v.get("reasoning")}
                   for k, v in self.rows.items()
                   if k[0] == owner and v.get("status") == "integrated" and k[1] in kinds
                   and v.get("reasoning") is not None and not v.get("corrective_strategy")]
            out.sort(key=lambda r: -(self.rows[(owner, r["kind"], r["subject"])].get("strength") or 0.0))
            return out[:limit]
        if "FROM symbol_self_observation_influences" in sql:                  # pending_influences
            owner, action_ref = args[0], args[1]
            return [{"id": inf["id"], "obs_kind": inf["obs_kind"], "obs_subject": inf["obs_subject"],
                     "rung": inf["rung"], "confidence_at_decision": inf["confidence_at_decision"]}
                    for inf in self.influences.values()
                    if inf["owner_agent"] == owner and inf["action_ref"] == action_ref
                    and inf["cause"] is None]
        owner = args[0]                                                       # integrated obs read
        return [{"kind": k[1], "subject": k[2], "observation": v["observation"],
                 "strength": v["strength"], "last_reinforced": v["last_reinforced"],
                 "evidence_count": v["evidence_count"]}
                for k, v in self.rows.items() if k[0] == owner and v["status"] == "integrated"]


@pytest.mark.asyncio
async def test_one_off_stays_forming_and_is_not_surfaced():
    pool = _Pool()
    out = await refl.record_self_observation(
        pool, "agent_m", "bias", "over-confidence on pricing", "I've been over-confident about pricing")
    assert out["status"] == "forming"                       # a single observation never rewrites the self
    assert out["strength"] < config.settings.reflection_integrate_threshold
    surfaced = await refl.recent_self_observations(pool, "agent_m")
    assert surfaced == []                                    # 'forming' is not part of the self yet


@pytest.mark.asyncio
async def test_corroboration_accumulates_to_integration():
    pool = _Pool()
    out = None
    for _ in range(3):                                       # repeated evidence, same (kind, subject)
        out = await refl.record_self_observation(
            pool, "agent_m", "bias", "over-confidence on pricing", "over-confident on pricing again")
    assert out["status"] == "integrated" and out["evidence_count"] == 3
    assert out["newly_integrated"] in (True, False)         # crossed at some corroboration
    surfaced = await refl.recent_self_observations(pool, "agent_m")
    assert len(surfaced) == 1 and surfaced[0]["kind"] == "bias"


@pytest.mark.asyncio
async def test_decay_drops_a_stale_observation_out_of_the_readout(monkeypatch):
    pool = _Pool()
    for _ in range(3):
        await refl.record_self_observation(pool, "agent_m", "drift", "view on X", "my view on X shifted")
    assert len(await refl.recent_self_observations(pool, "agent_m")) == 1
    # age it far past the decay time-constant → live strength falls below the integrate threshold
    key = ("agent_m", "drift", "view on X")
    pool.rows[key]["last_reinforced"] = time.time() - 40 * 86400   # ~40 days, tau default 7d
    assert await refl.recent_self_observations(pool, "agent_m") == []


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
    n = await refl.reflect(pool, "agent_m", ["http://x/v1"], "gemma")
    assert n == 2                                            # both drafts folded into the store (as 'forming')
    assert ("agent_m", "calibration", "pricing confidence") in pool.rows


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


def _seed_obs(pool, owner, kind, subject, *, strength, count, status):
    import time as _t
    pool.rows[(owner, kind, subject)] = {
        "strength": strength, "evidence_count": count, "evidence_refs": "[]", "status": status,
        "last_reinforced": _t.time(), "observation": "o", "reasoning": "r", "reasoning_embedding": None}


@pytest.mark.asyncio
async def test_surface_is_off_by_default(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_surface_enabled", False)
    pool = _Pool()
    assert await refl.surface_for_decision(pool, "m", "some turn context", embedder=_Emb()) == []


@pytest.mark.asyncio
async def test_surface_returns_integrated_relevant_and_records_influence(monkeypatch):
    # Phase 2.1a: surface only INTEGRATED hunches relevant to the turn, capped, and record one pending
    # influence per surfaced hunch (keyed to the turn) — the loop's front-half provenance.
    monkeypatch.setattr(config.settings, "reflection_surface_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_surface_cap", 2)
    pool = _Pool()
    # the pre-check requires at least one integrated, vectorized observation to exist
    pool.rows[("m", "calibration", "pricing")] = {
        "strength": 0.75, "evidence_count": 3, "evidence_refs": "[]", "status": "integrated",
        "last_reinforced": None, "observation": "I over-trust estimates", "reasoning": "r",
        "reasoning_embedding": "[0.0]"}

    async def fake_similar(pool_, owner, query, **k):
        assert k.get("status") == "integrated"          # surface must request integrated-only from the SQL
        return [                                         # (so the fake returns only integrated rows)
            {"kind": "calibration", "subject": "pricing", "observation": "I over-trust estimates",
             "reasoning": "r", "status": "integrated", "strength": 0.75, "evidence_count": 3,
             "last_reinforced": None, "similarity": 0.6},
            {"kind": "strength", "subject": "synthesis", "observation": "I connect threads",
             "reasoning": "r", "status": "integrated", "strength": 0.6, "evidence_count": 2,
             "last_reinforced": None, "similarity": 0.45},
            {"kind": "value", "subject": "third", "observation": "extra", "reasoning": "r",
             "status": "integrated", "strength": 0.9, "evidence_count": 5, "last_reinforced": None,
             "similarity": 0.4},
        ]

    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    out = await refl.surface_for_decision(pool, "m", "let's talk pricing", embedder=_Emb(),
                                          action_ref="turn1")
    subs = [o["subject"] for o in out]
    assert len(out) == 2 and subs == ["pricing", "synthesis"]                  # capped at 2, most-similar
    assert all("confidence_label" in o and "observation" in o for o in out)
    pend = await refl.pending_influences(pool, "m", "turn1")
    assert len(pend) == 2 and all(p["rung"] == "surface" for p in pend)         # provenance recorded


@pytest.mark.asyncio
async def test_learning_spine_confirmed_strengthens_when_enabled(monkeypatch):
    # Phase 2.0: acting on a hunch and being right raises its strength (and counts as a corroboration) —
    # only when learning is ENABLED. The ledger row is resolved either way.
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", True)
    pool = _Pool()
    _seed_obs(pool, "m", "calibration", "anchoring", strength=0.34, count=1, status="forming")
    iid = await refl.record_influence(pool, "m", "calibration", "anchoring",
                                      action_ref="ep42", rung="probe", confidence=0.4)
    assert isinstance(iid, int)
    out = await refl.resolve_influence(pool, iid, "confirmed")
    assert out["applied"] is True and out["delta"] > 0
    row = pool.rows[("m", "calibration", "anchoring")]
    assert row["strength"] > 0.34 and row["evidence_count"] == 2           # corroborated by the action
    assert pool.influences[iid]["cause"] == "confirmed"                    # ledger resolved


@pytest.mark.asyncio
async def test_learning_spine_shadow_mode_records_but_does_not_apply(monkeypatch):
    # OFF (default) = shadow: the ledger captures the resolution + the WOULD-BE delta, but the self-belief
    # is untouched, so the loop can be verified before it's allowed to move any belief.
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", False)
    pool = _Pool()
    _seed_obs(pool, "m", "bias", "s", strength=0.6, count=2, status="integrated")
    iid = await refl.record_influence(pool, "m", "bias", "s", action_ref="ep7", rung="guard", confidence=0.8)
    out = await refl.resolve_influence(pool, iid, "confirmed")
    assert out["applied"] is False and out["scored"]["delta"] > 0          # computed…
    assert pool.rows[("m", "bias", "s")]["strength"] == 0.6                # …but NOT applied
    assert pool.influences[iid]["cause"] == "confirmed"


@pytest.mark.asyncio
async def test_learning_spine_refute_can_de_integrate(monkeypatch):
    # A refuted well-established hunch loses strength and, if it drops below the integrate threshold,
    # de-integrates (leaves the wake) — the self-model self-corrects against action.
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_integrate_threshold", 0.5)
    monkeypatch.setattr(config.settings, "reflection_refute_decrement", 0.5)
    pool = _Pool()
    _seed_obs(pool, "m", "drift", "x", strength=0.55, count=2, status="integrated")
    iid = await refl.record_influence(pool, "m", "drift", "x", action_ref="ep9", rung="surface")
    out = await refl.resolve_influence(pool, iid, "refuted")
    assert out["delta"] < 0
    row = pool.rows[("m", "drift", "x")]
    assert row["strength"] < 0.5 and row["status"] == "forming"            # de-integrated


@pytest.mark.asyncio
async def test_learning_spine_abstain_is_a_noop(monkeypatch):
    # Agent_M's survivor-bias guard: an execution failure unrelated to the hunch's claim scores NOTHING —
    # a correct-but-unlucky hunch is never punished.
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", True)
    pool = _Pool()
    _seed_obs(pool, "m", "calibration", "s", strength=0.7, count=3, status="integrated")
    iid = await refl.record_influence(pool, "m", "calibration", "s", action_ref="ep1", rung="probe")
    out = await refl.resolve_influence(pool, iid, "abstain")
    assert out["delta"] is None and out["applied"] is False
    assert pool.rows[("m", "calibration", "s")]["strength"] == 0.7         # untouched
    assert pool.influences[iid]["cause"] == "abstain"


@pytest.mark.asyncio
async def test_learning_spine_resolve_is_idempotent_and_pending_lookup(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", True)
    pool = _Pool()
    _seed_obs(pool, "m", "value", "care", strength=0.34, count=1, status="forming")
    iid = await refl.record_influence(pool, "m", "value", "care", action_ref="epX", rung="disclose")
    pend = await refl.pending_influences(pool, "m", "epX")
    assert len(pend) == 1 and pend[0]["id"] == iid
    assert (await refl.resolve_influence(pool, iid, "confirmed"))["applied"] is True
    assert await refl.resolve_influence(pool, iid, "confirmed") is None    # already resolved → no re-score
    assert await refl.pending_influences(pool, "m", "epX") == []           # no longer pending


@pytest.mark.asyncio
async def test_learning_spine_duplicate_influence_is_deduped(monkeypatch):
    # MED-2: recording the same (hunch, action) twice must upsert ONE ledger row, so the action's outcome
    # scores the hunch exactly once (no fabricated corroboration).
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", True)
    pool = _Pool()
    _seed_obs(pool, "m", "bias", "s", strength=0.34, count=1, status="forming")
    iid1 = await refl.record_influence(pool, "m", "bias", "s", action_ref="epZ", rung="surface")
    iid2 = await refl.record_influence(pool, "m", "bias", "s", action_ref="epZ", rung="probe")
    assert iid1 == iid2 and len(pool.influences) == 1
    await refl.resolve_influence(pool, iid1, "confirmed")
    assert pool.rows[("m", "bias", "s")]["evidence_count"] == 2       # counted once, not twice


@pytest.mark.asyncio
async def test_learning_spine_rejects_bad_rung_and_cause(monkeypatch):
    pool = _Pool()
    _seed_obs(pool, "m", "bias", "s", strength=0.5, count=2, status="integrated")
    assert await refl.record_influence(pool, "m", "bias", "s", action_ref="e", rung="nonsense") is None
    iid = await refl.record_influence(pool, "m", "bias", "s", action_ref="e", rung="surface")
    assert await refl.resolve_influence(pool, iid, "maybe") is None        # invalid cause rejected


@pytest.mark.asyncio
async def test_surface_resolver_scores_a_hunch_once_across_turns(monkeypatch):
    # Phase 2.1b: one judgment about a hunch scores it AT MOST once, even if it was surfaced across
    # several turns (the sibling influences resolve as provenance-only). Closes the loop.
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_surface_enabled", True)
    pool = _Pool()
    _seed_obs(pool, "m", "calibration", "anchoring", strength=0.34, count=1, status="forming")
    pool.rows[("m", "calibration", "anchoring")].update(observation="I anchor", reasoning="acct")
    await refl.record_influence(pool, "m", "calibration", "anchoring", action_ref="t1", rung="surface")
    await refl.record_influence(pool, "m", "calibration", "anchoring", action_ref="t2", rung="surface")

    async def stub_digest(*a, **k):
        return {"episodes": [{"id": 1}, {"id": 2}, {"id": 3}], "calibration": {"refuted": {"n": 3}},
                "surprises": []}

    async def stub_judge(be, model, hunches, digest, timeout_s):
        return {0: {"verdict": "confirmed", "reason": None}}  # index-keyed {verdict, reason}

    monkeypatch.setattr(refl, "_gather_reasoning_digest", stub_digest)
    monkeypatch.setattr(refl, "_llm_judge_hunches", stub_judge)
    n = await refl.resolve_surface_influences(pool, "m", ["http://x"], "model")
    assert n == 2                                             # both influences resolved…
    assert pool.rows[("m", "calibration", "anchoring")]["evidence_count"] == 2   # …but scored ONCE (1→2)
    ledger = [i for i in pool.influences.values() if i["obs_subject"] == "anchoring"]
    assert all(i["cause"] == "confirmed" for i in ledger)
    assert sum(1 for i in ledger if i["applied"]) == 1       # exactly one applied the strength delta


@pytest.mark.asyncio
async def test_surface_resolver_abstains_when_unjudged(monkeypatch):
    # Conservative default: a hunch the judge doesn't rule on → abstain → NO strength change.
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_surface_enabled", True)
    pool = _Pool()
    _seed_obs(pool, "m", "drift", "x", strength=0.34, count=1, status="forming")
    pool.rows[("m", "drift", "x")].update(observation="o", reasoning="r")
    await refl.record_influence(pool, "m", "drift", "x", action_ref="t1", rung="surface")

    async def stub_digest(*a, **k):
        return {"episodes": [{"id": 1}, {"id": 2}, {"id": 3}], "calibration": {"refuted": {"n": 3}},
                "surprises": []}

    async def stub_judge(*a, **k):
        return {}                                            # genuine empty result (no verdict) → abstain

    monkeypatch.setattr(refl, "_gather_reasoning_digest", stub_digest)
    monkeypatch.setattr(refl, "_llm_judge_hunches", stub_judge)
    await refl.resolve_surface_influences(pool, "m", ["http://x"], "model")
    assert pool.rows[("m", "drift", "x")]["strength"] == 0.34   # untouched (abstain)
    inf = [i for i in pool.influences.values() if i["obs_subject"] == "x"][0]
    assert inf["cause"] == "abstain"


@pytest.mark.asyncio
async def test_falsification_vector_datadrift_lapses_gentler_than_logic_error(monkeypatch):
    # 2.2b: a data_drift refute (right hunch, world moved) barely dents strength; a logic_error refute
    # (flawed inference) takes the full decrement. Same starting belief, very different punishment.
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_refute_decrement", 0.5)
    monkeypatch.setattr(config.settings, "reflection_refute_datadrift_decrement", 0.1)
    monkeypatch.setattr(config.settings, "reflection_refute_epistemic_gap_decrement", 0.25)
    pool = _Pool()
    _seed_obs(pool, "m", "bias", "logic", strength=0.8, count=3, status="integrated")
    _seed_obs(pool, "m", "drift", "drifted", strength=0.8, count=3, status="integrated")
    _seed_obs(pool, "m", "calibration", "sparse", strength=0.8, count=3, status="integrated")
    i1 = await refl.record_influence(pool, "m", "bias", "logic", action_ref="a1", rung="surface")
    await refl.resolve_influence(pool, i1, "refuted", refute_reason="logic_error")
    i2 = await refl.record_influence(pool, "m", "drift", "drifted", action_ref="a2", rung="surface")
    await refl.resolve_influence(pool, i2, "refuted", refute_reason="data_drift")
    i3 = await refl.record_influence(pool, "m", "calibration", "sparse", action_ref="a3", rung="surface")
    await refl.resolve_influence(pool, i3, "refuted", refute_reason="epistemic_gap")
    s_logic = pool.rows[("m", "bias", "logic")]["strength"]        # 0.8*(1-0.5)  = 0.40 (full)
    s_drift = pool.rows[("m", "drift", "drifted")]["strength"]     # 0.8*(1-0.1)  = 0.72 (gentle)
    s_gap = pool.rows[("m", "calibration", "sparse")]["strength"]  # 0.8*(1-0.25) = 0.60 (medium)
    assert round(s_logic, 3) == 0.4 and round(s_drift, 3) == 0.72 and round(s_gap, 3) == 0.6
    assert s_logic < s_gap < s_drift                               # logic_error < epistemic_gap < data_drift


@pytest.mark.asyncio
async def test_surface_resolver_leaves_batch_pending_on_judge_failure(monkeypatch):
    # HIGH-1: a judge FAILURE (None, not empty) must NOT resolve the batch as abstain — the influences
    # stay pending for the next tick so their provenance isn't silently burned.
    monkeypatch.setattr(config.settings, "reflection_surface_enabled", True)
    pool = _Pool()
    _seed_obs(pool, "m", "bias", "s", strength=0.34, count=1, status="forming")
    pool.rows[("m", "bias", "s")].update(observation="o", reasoning="r")
    await refl.record_influence(pool, "m", "bias", "s", action_ref="t1", rung="surface")

    async def stub_digest(*a, **k):
        return {"episodes": [{"id": 1}, {"id": 2}, {"id": 3}], "calibration": {"refuted": {"n": 3}},
                "surprises": []}

    async def failed_judge(*a, **k):
        return None                                          # judge failed (timeout/backend/parse)

    monkeypatch.setattr(refl, "_gather_reasoning_digest", stub_digest)
    monkeypatch.setattr(refl, "_llm_judge_hunches", failed_judge)
    assert await refl.resolve_surface_influences(pool, "m", ["http://x"], "model") == 0
    inf = [i for i in pool.influences.values() if i["obs_subject"] == "s"][0]
    assert inf["cause"] is None                              # still pending — not burned as abstain


def test_select_unstable_middle_picks_moderate_confidence_near_failure(monkeypatch):
    # Phase 2.2: probe targets = MODERATE confidence AND near a failure cluster (Agent_M's unstable
    # middle). Exclude the well-established (ritual), the tentative (noise), and the far-from-failure.
    monkeypatch.setattr(config.settings, "reflection_probe_band_lo", 0.4)
    monkeypatch.setattr(config.settings, "reflection_probe_band_hi", 0.72)
    monkeypatch.setattr(config.settings, "reflection_probe_proximity_floor", 0.35)
    now = time.time()
    rows = [
        {"kind": "calibration", "subject": "a", "observation": "o", "reasoning": "r", "strength": 0.6,
         "evidence_count": 2, "last_reinforced": now, "failure_proximity": 0.7},   # conf 0.5, near — PICK
        {"kind": "strength", "subject": "b", "observation": "o", "reasoning": "r", "strength": 0.9,
         "evidence_count": 6, "last_reinforced": now, "failure_proximity": 0.8},    # conf 0.95 — too settled
        {"kind": "drift", "subject": "c", "observation": "o", "reasoning": "r", "strength": 0.6,
         "evidence_count": 2, "last_reinforced": now, "failure_proximity": 0.1},    # far from failure
        {"kind": "bias", "subject": "d", "observation": "o", "reasoning": "r", "strength": 0.34,
         "evidence_count": 1, "last_reinforced": now, "failure_proximity": 0.9},    # conf 0.27 — too tentative
    ]
    out = refl._select_unstable_middle(rows, now, cap=3)
    assert [o["subject"] for o in out] == ["a"]


@pytest.mark.asyncio
async def test_probe_cycle_propose_only_logs_without_executing(monkeypatch):
    # 2.2a PROPOSE-ONLY: the cycle designs + logs a probe proposal but does NOT execute (executed=False),
    # so the target selection + probe design are reviewable before anything runs.
    monkeypatch.setattr(config.settings, "reflection_probe_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_probe_execute", False)
    pool = _Pool()

    async def fake_cands(pool_, owner, **k):
        return [{"kind": "calibration", "subject": "a", "observation": "o", "reasoning": "r",
                 "confidence": 0.5, "failure_proximity": 0.7, "score": 0.7}]

    async def fake_designs(be, model, cands, timeout_s):
        return {0: {"claim": "repo X is empty", "plan": "read-only ls of X", "interference": "low"}}

    monkeypatch.setattr(refl, "probe_candidates", fake_cands)
    monkeypatch.setattr(refl, "_llm_design_probes", fake_designs)
    n = await refl.run_probe_cycle(pool, "m", ["http://x"], "model")
    assert n == 1
    prop = pool.proposals[("m", "calibration", "a")]
    assert prop["executed"] is False and "ls" in prop["probe_plan"] and prop["claim"].startswith("repo X")
    assert prop["interference"] == "low"                 # a read-only probe classified low-interference


@pytest.mark.asyncio
async def test_probe_cycle_defaults_interference_high_when_unclassified(monkeypatch):
    # Agent_M's Probe-to-State gate: a probe the designer didn't classify defaults to HIGH (observer-effect
    # risky → flagged for review), never silently low.
    monkeypatch.setattr(config.settings, "reflection_probe_enabled", True)
    pool = _Pool()

    async def fake_cands(pool_, owner, **k):
        return [{"kind": "drift", "subject": "z", "observation": "o", "reasoning": "r",
                 "confidence": 0.5, "failure_proximity": 0.7, "score": 0.7}]

    async def fake_designs(be, model, cands, timeout_s):
        return {0: {"claim": "c", "plan": "mutating write to the subject"}}   # no interference field

    monkeypatch.setattr(refl, "probe_candidates", fake_cands)
    monkeypatch.setattr(refl, "_llm_design_probes", fake_designs)
    await refl.run_probe_cycle(pool, "m", ["http://x"], "model")
    assert pool.proposals[("m", "drift", "z")]["interference"] == "high"


@pytest.mark.asyncio
async def test_probe_cycle_off_by_default(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_probe_enabled", False)
    pool = _Pool()
    assert await refl.run_probe_cycle(pool, "m", ["http://x"], "model") == 0


@pytest.mark.asyncio
async def test_probe_cycle_design_failure_leaves_cycle(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_probe_enabled", True)
    pool = _Pool()

    async def fake_cands(pool_, owner, **k):
        return [{"kind": "bias", "subject": "z", "observation": "o", "reasoning": "r",
                 "confidence": 0.5, "failure_proximity": 0.7, "score": 0.7}]

    async def failed_design(*a, **k):
        return None                                          # design LLM failed

    monkeypatch.setattr(refl, "probe_candidates", fake_cands)
    monkeypatch.setattr(refl, "_llm_design_probes", failed_design)
    assert await refl.run_probe_cycle(pool, "m", ["http://x"], "model") == 0   # nothing logged
    assert pool.proposals == {}


@pytest.mark.asyncio
async def test_invalid_input_is_rejected():
    pool = _Pool()
    assert await refl.record_self_observation(pool, "m", "nonsense_kind", "s", "o") is None
    assert await refl.record_self_observation(pool, "m", "bias", "", "o") is None
    assert await refl.record_self_observation(pool, "m", "bias", "s", "") is None


# ── Phase 2.2a′: probe EXECUTION — the observer-effect HARD GATE + loop closure ──────────────────────
def _seed_probe(pool, *, subject, interference, strength=0.55, count=2, score=0.7, conf=0.5):
    """An integrated obs + an OPEN probe proposal against it (so execution can adjudicate + score)."""
    pool.rows[("m", "calibration", subject)] = {
        "strength": strength, "evidence_count": count, "evidence_refs": "[]", "status": "integrated",
        "last_reinforced": time.time(), "observation": "obs " + subject, "reasoning": "acct " + subject,
        "reasoning_embedding": [0.1] * 384}
    pid = pool._next_id
    pool._next_id += 1
    pool.proposals[("m", "calibration", subject)] = {
        "id": pid, "owner_agent": "m", "obs_kind": "calibration", "obs_subject": subject,
        "claim": "claim " + subject, "probe_plan": "read-only check " + subject,
        "candidate_score": score, "confidence": conf, "failure_proximity": 0.7,
        "interference": interference, "executed": False, "outcome": None, "cause": None,
        "created_at": time.time()}
    return pid


@pytest.mark.asyncio
async def test_probe_execution_off_by_default(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_probe_execute", False)
    pool = _Pool()
    _seed_probe(pool, subject="s", interference="low")
    assert await refl.run_probe_execution(pool, "m", ["http://x"], "model") == 0


@pytest.mark.asyncio
async def test_probe_execution_hard_gate_never_runs_high_interference(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_probe_execute", True)
    monkeypatch.setattr(config.settings, "reflection_probe_exec_cap", 4)
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", False)  # shadow
    pool = _Pool()
    _seed_probe(pool, subject="lo", interference="low")
    _seed_probe(pool, subject="hi", interference="high")
    _seed_probe(pool, subject="unclassified", interference=None)

    seen = []

    async def fake_run(backends, model, proposal, digest, timeout_s):
        seen.append(proposal["obs_subject"])
        return {"verdict": "confirmed", "reason": None, "finding": "record shows it"}

    async def fat_digest(pool_, owner, **k):
        return {"episodes": [{"id": i} for i in range(5)], "calibration": {"confirmed": {"n": 3}}}

    monkeypatch.setattr(refl, "_llm_run_probe", fake_run)
    monkeypatch.setattr(refl, "_gather_reasoning_digest", fat_digest)
    n = await refl.run_probe_execution(pool, "m", ["http://x"], "model")
    assert n == 1                                            # ONLY the low-interference one ran
    assert seen == ["lo"]                                    # high + unclassified never adjudicated
    assert pool.proposals[("m", "calibration", "hi")]["executed"] is False
    assert pool.proposals[("m", "calibration", "unclassified")]["executed"] is False


@pytest.mark.asyncio
async def test_probe_execution_shadow_records_but_moves_no_belief(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_probe_execute", True)
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", False)  # SHADOW
    pool = _Pool()
    pid = _seed_probe(pool, subject="s", interference="low", strength=0.55, count=2)
    before = pool.rows[("m", "calibration", "s")]["strength"]

    async def fake_run(*a, **k):
        return {"verdict": "confirmed", "reason": None, "finding": "did not vary the path"}

    async def fat_digest(pool_, owner, **k):
        return {"episodes": [{"id": i} for i in range(5)], "calibration": {"confirmed": {"n": 3}}}

    monkeypatch.setattr(refl, "_llm_run_probe", fake_run)
    monkeypatch.setattr(refl, "_gather_reasoning_digest", fat_digest)
    n = await refl.run_probe_execution(pool, "m", ["http://x"], "model")
    assert n == 1
    # belief UNCHANGED (shadow)…
    assert pool.rows[("m", "calibration", "s")]["strength"] == before
    # …but the loop recorded: a resolved probe influence with a WOULD-BE delta, applied=False
    inf = [i for i in pool.influences.values() if i["action_ref"] == f"probe:{pid}"]
    assert len(inf) == 1 and inf[0]["rung"] == "probe" and inf[0]["cause"] == "confirmed"
    assert inf[0]["applied"] is False and inf[0]["delta"] is not None and inf[0]["delta"] > 0
    # …and the proposal is marked executed with the outcome captured
    p = pool.proposals[("m", "calibration", "s")]
    assert p["executed"] is True and p["cause"] == "confirmed" and "did not vary" in p["outcome"]


@pytest.mark.asyncio
async def test_probe_execution_live_moves_belief_and_is_idempotent(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_probe_execute", True)
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", True)   # LIVE
    pool = _Pool()
    pid = _seed_probe(pool, subject="s", interference="low", strength=0.55, count=2)
    before = pool.rows[("m", "calibration", "s")]["strength"]

    calls = []

    async def fake_run(*a, **k):
        calls.append(1)
        return {"verdict": "confirmed", "reason": None, "finding": "held"}

    async def fat_digest(pool_, owner, **k):
        return {"episodes": [{"id": i} for i in range(5)], "calibration": {"confirmed": {"n": 3}}}

    monkeypatch.setattr(refl, "_llm_run_probe", fake_run)
    monkeypatch.setattr(refl, "_gather_reasoning_digest", fat_digest)
    assert await refl.run_probe_execution(pool, "m", ["http://x"], "model") == 1
    after = pool.rows[("m", "calibration", "s")]["strength"]
    assert after > before                                    # a confirmed probe strengthened the hunch
    inf = [i for i in pool.influences.values() if i["action_ref"] == f"probe:{pid}"][0]
    assert inf["applied"] is True
    # second tick: the proposal is executed → not re-selected → no second run, no second belief move
    assert await refl.run_probe_execution(pool, "m", ["http://x"], "model") == 0
    assert len(calls) == 1
    assert pool.rows[("m", "calibration", "s")]["strength"] == after


@pytest.mark.asyncio
async def test_probe_execution_refute_carries_reason(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_probe_execute", True)
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", False)  # shadow
    pool = _Pool()
    pid = _seed_probe(pool, subject="s", interference="low")

    async def fake_run(*a, **k):
        return {"verdict": "refuted", "reason": "logic_error", "finding": "record shows alternatives tried"}

    async def fat_digest(pool_, owner, **k):
        return {"episodes": [{"id": i} for i in range(5)], "calibration": {"confirmed": {"n": 3}}}

    monkeypatch.setattr(refl, "_llm_run_probe", fake_run)
    monkeypatch.setattr(refl, "_gather_reasoning_digest", fat_digest)
    assert await refl.run_probe_execution(pool, "m", ["http://x"], "model") == 1
    inf = [i for i in pool.influences.values() if i["action_ref"] == f"probe:{pid}"][0]
    assert inf["cause"] == "refuted" and inf["delta"] < 0     # a refute would DECREMENT (shadow: applied False)
    assert inf["applied"] is False
    assert pool.proposals[("m", "calibration", "s")]["outcome"].startswith("refuted:logic_error")


@pytest.mark.asyncio
async def test_probe_execution_adjudication_failure_leaves_proposal_open(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_probe_execute", True)
    pool = _Pool()
    _seed_probe(pool, subject="s", interference="low")

    async def failed_run(*a, **k):
        return None                                          # adjudication failed

    async def fat_digest(pool_, owner, **k):
        return {"episodes": [{"id": i} for i in range(5)], "calibration": {"confirmed": {"n": 3}}}

    monkeypatch.setattr(refl, "_llm_run_probe", failed_run)
    monkeypatch.setattr(refl, "_gather_reasoning_digest", fat_digest)
    assert await refl.run_probe_execution(pool, "m", ["http://x"], "model") == 0
    assert pool.proposals[("m", "calibration", "s")]["executed"] is False   # left OPEN for the next tick
    assert not pool.influences                                              # nothing recorded


@pytest.mark.asyncio
async def test_probe_execution_thin_digest_leaves_proposal_open(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_probe_execute", True)
    pool = _Pool()
    _seed_probe(pool, subject="s", interference="low")

    async def thin_digest(pool_, owner, **k):
        return {"episodes": [], "calibration": {}}           # nothing to test against

    monkeypatch.setattr(refl, "_gather_reasoning_digest", thin_digest)
    assert await refl.run_probe_execution(pool, "m", ["http://x"], "model") == 0
    assert pool.proposals[("m", "calibration", "s")]["executed"] is False


@pytest.mark.asyncio
async def test_probe_execution_mark_failure_leaves_open_and_scores_exactly_once(monkeypatch):
    """The HIGH from review: a mark failure must NOT let the next tick re-score the belief. Marking the
    proposal executed is the idempotency token — scoring runs at most once across retries (LIVE learning)."""
    monkeypatch.setattr(config.settings, "reflection_probe_execute", True)
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", True)   # LIVE
    pool = _Pool()
    pid = _seed_probe(pool, subject="s", interference="low", strength=0.55, count=2)
    before = pool.rows[("m", "calibration", "s")]["strength"]

    async def fake_run(*a, **k):
        return {"verdict": "confirmed", "reason": None, "finding": "held"}

    async def fat_digest(pool_, owner, **k):
        return {"episodes": [{"id": i} for i in range(5)], "calibration": {"confirmed": {"n": 3}}}

    monkeypatch.setattr(refl, "_llm_run_probe", fake_run)
    monkeypatch.setattr(refl, "_gather_reasoning_digest", fat_digest)

    orig = pool.execute
    boom = {"n": 1}                                       # fail the FIRST proposal-mark, then recover

    async def flaky(sql, *args):
        if "UPDATE symbol_probe_proposals SET executed" in sql and boom["n"]:
            boom["n"] -= 1
            raise RuntimeError("transient mark failure")
        return await orig(sql, *args)

    pool.execute = flaky

    # tick 1: mark fails → proposal stays OPEN, belief UNMOVED, ledger row created-but-pending
    assert await refl.run_probe_execution(pool, "m", ["http://x"], "model") == 0
    assert pool.proposals[("m", "calibration", "s")]["executed"] is False
    assert pool.rows[("m", "calibration", "s")]["strength"] == before
    inf = [i for i in pool.influences.values() if i["action_ref"] == f"probe:{pid}"]
    assert len(inf) == 1 and inf[0]["cause"] is None      # recorded, NOT yet scored

    # tick 2: mark succeeds → scored EXACTLY once
    assert await refl.run_probe_execution(pool, "m", ["http://x"], "model") == 1
    after = pool.rows[("m", "calibration", "s")]["strength"]
    assert after > before
    assert len([i for i in pool.influences.values() if i["action_ref"] == f"probe:{pid}"]) == 1

    # tick 3: proposal executed → not re-selected → no further belief move
    assert await refl.run_probe_execution(pool, "m", ["http://x"], "model") == 0
    assert pool.rows[("m", "calibration", "s")]["strength"] == after


@pytest.mark.asyncio
async def test_resolve_influence_atomic_belief_and_ledger(monkeypatch):
    """Shared-spine hardening: under LIVE learning the belief-write and the ledger-mark are ATOMIC. If the
    write fails, NEITHER lands — the belief must not move while the influence stays pending, so a retry can
    re-score exactly once (never double). Protects the Surface rung, which has no external idempotency token."""
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", True)   # LIVE
    pool = _Pool()
    pool.rows[("m", "calibration", "s")] = {
        "strength": 0.55, "evidence_count": 2, "evidence_refs": "[]", "status": "integrated",
        "last_reinforced": time.time(), "observation": "o", "reasoning": "r",
        "reasoning_embedding": [0.1] * 384}
    iid = await refl.record_influence(pool, "m", "calibration", "s", action_ref="a1", rung="probe", confidence=0.5)
    before = pool.rows[("m", "calibration", "s")]["strength"]

    orig = pool.execute
    boom = {"n": 1}                                       # fail the FIRST atomic write, then recover

    async def flaky(sql, *args):
        if "WITH claim AS" in sql and boom["n"]:
            boom["n"] -= 1
            raise RuntimeError("atomic write failed")     # models the whole statement rolling back
        return await orig(sql, *args)

    pool.execute = flaky

    # write fails → transient (None); belief UNMOVED and influence STILL pending (both rolled back together)
    r = await refl.resolve_influence(pool, iid, "confirmed")
    assert r is None
    assert pool.rows[("m", "calibration", "s")]["strength"] == before
    assert pool.influences[iid]["cause"] is None

    # retry succeeds → belief moves EXACTLY once, influence resolved+applied
    r2 = await refl.resolve_influence(pool, iid, "confirmed")
    assert r2 is not None and r2["applied"] is True
    assert pool.rows[("m", "calibration", "s")]["strength"] > before
    assert pool.influences[iid]["cause"] == "confirmed" and pool.influences[iid]["applied"] is True

    # a THIRD resolve is a no-op (already resolved) — no further belief move
    after = pool.rows[("m", "calibration", "s")]["strength"]
    assert await refl.resolve_influence(pool, iid, "confirmed") is None
    assert pool.rows[("m", "calibration", "s")]["strength"] == after


def test_probe_evidence_includes_confidence_and_verification_fields():
    """The evidence-surface fix (#2): the executor's projection must carry confidence_before/after +
    verification_reason — dropping them left calibration/verification probes with no data and every probe
    ABSTAINED. Empty/None fields are still pruned to bound the prompt; the window is respected."""
    digest = {"episodes": [
        {"id": 1, "action_type": "predict", "status": "success", "confidence_before": 0.2,
         "confidence_after": 0.9, "verification_reason": "checked", "lessons": "", "error_text": None},
        {"id": 2, "action_type": "search", "status": "empty", "confidence_before": None},
    ]}
    ev = refl._probe_evidence_episodes(digest)
    assert len(ev) == 2
    assert ev[0]["confidence_before"] == 0.2 and ev[0]["confidence_after"] == 0.9
    assert ev[0]["verification_reason"] == "checked"
    assert "lessons" not in ev[0] and "error_text" not in ev[0]      # empty/None pruned
    assert "confidence_before" not in ev[1]                          # None pruned
    big = {"episodes": [{"id": i, "action_type": "x"} for i in range(50)]}
    assert len(refl._probe_evidence_episodes(big, limit=40)) == 40   # window respected
    # per-field cap: a verbose field is truncated so one episode can't blow the prompt budget
    verbose = {"episodes": [{"id": 1, "error_text": "x" * 5000, "confidence_before": 0.3}]}
    capped = refl._probe_evidence_episodes(verbose, field_cap=300)[0]
    assert len(capped["error_text"]) == 300 and capped["confidence_before"] == 0.3   # number untouched


# ── Phase 2.3 Modulate — off-path corrective-strategy producer (D1(b), Agent_M) ────────────────────
def _seed_modulate_obs(pool, *, kind, subject, status="integrated", reasoning="acct", strength=0.55,
              corrective_strategy=None):
    pool.rows[("m", kind, subject)] = {
        "strength": strength, "evidence_count": 2, "evidence_refs": "[]", "status": status,
        "last_reinforced": time.time(), "observation": f"obs {subject}", "reasoning": reasoning,
        "reasoning_embedding": [0.1] * 384, "corrective_strategy": corrective_strategy,
        "corrective_strategy_at": None}


@pytest.mark.asyncio
async def test_modulate_producer_off_by_default(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_modulate_enabled", False)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="calibration", subject="under-confidence")
    assert await refl.derive_corrective_strategies(pool, "m", ["http://x"], "model") == 0


@pytest.mark.asyncio
async def test_modulate_derives_and_stores_bespoke_strategy(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_modulate_enabled", True)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="calibration", subject="under-confidence", strength=0.6)
    _seed_modulate_obs(pool, kind="bias", subject="path-fixation", strength=0.55)

    async def fake_derive(backends, model, hunches, timeout_s):
        # index-keyed; a bespoke strategy + primitive per hunch
        return {i: {"strategy": f"do X for {h['subject']}",
                    "primitive": "verify" if h["kind"] == "calibration" else "try-alternative"}
                for i, h in enumerate(hunches)}

    monkeypatch.setattr(refl, "_llm_derive_strategies", fake_derive)
    n = await refl.derive_corrective_strategies(pool, "m", ["http://x"], "model")
    assert n == 2
    cs = pool.rows[("m", "calibration", "under-confidence")]["corrective_strategy"]
    assert cs.startswith("[verify] do X for under-confidence")            # primitive prefix applied
    assert pool.rows[("m", "bias", "path-fixation")]["corrective_strategy"].startswith("[try-alternative] ")
    assert pool.rows[("m", "calibration", "under-confidence")]["corrective_strategy_at"] is not None


@pytest.mark.asyncio
async def test_modulate_skips_non_approach_forming_and_already_derived(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_modulate_enabled", True)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="strength", subject="high-recall")                 # not approach-bearing
    _seed_modulate_obs(pool, kind="value", subject="honesty")                        # not approach-bearing
    _seed_modulate_obs(pool, kind="drift", subject="assumption", status="forming")   # not integrated
    _seed_modulate_obs(pool, kind="calibration", subject="already", corrective_strategy="[verify] already set")
    seen = []

    async def fake_derive(backends, model, hunches, timeout_s):
        seen.extend(h["subject"] for h in hunches)
        return {i: {"strategy": "x", "primitive": "verify"} for i in range(len(hunches))}

    monkeypatch.setattr(refl, "_llm_derive_strategies", fake_derive)
    n = await refl.derive_corrective_strategies(pool, "m", ["http://x"], "model")
    assert n == 0 and seen == []                                            # nothing eligible was offered
    assert pool.rows[("m", "calibration", "already")]["corrective_strategy"] == "[verify] already set"


@pytest.mark.asyncio
async def test_modulate_derive_failure_writes_nothing(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_modulate_enabled", True)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="drift", subject="assumption")

    async def failed(*a, **k):
        return None

    monkeypatch.setattr(refl, "_llm_derive_strategies", failed)
    assert await refl.derive_corrective_strategies(pool, "m", ["http://x"], "model") == 0
    assert pool.rows[("m", "drift", "assumption")]["corrective_strategy"] is None


# ── Phase 2.3b Modulate — decision-time injection + resolver widening ────────────────────────────────
def _mod_hit(kind, subject, strength, count, sim=0.6):
    return {"kind": kind, "subject": subject, "observation": f"I tend to {subject}", "reasoning": "r",
            "status": "integrated", "strength": strength, "evidence_count": count,
            "last_reinforced": None, "similarity": sim}


@pytest.mark.asyncio
async def test_modulate_for_decision_off_by_default(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_modulate_enabled", False)
    pool = _Pool()
    assert await refl.modulate_for_decision(pool, "m", "some context", embedder=_Emb()) == []


@pytest.mark.asyncio
async def test_modulate_injects_strategy_and_records_influence(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_modulate_enabled", True)
    pool = _Pool()
    # an integrated, vectorized, approach-bearing hunch WITH a stored strategy (moderate+ confidence)
    _seed_modulate_obs(pool, kind="bias", subject="path-fixation", strength=0.6,
                       corrective_strategy="[try-alternative] on a 404, pivot to a broad search")
    pool.rows[("m", "bias", "path-fixation")]["evidence_count"] = 3   # push above tentative

    async def fake_similar(pool_, owner, query, **k):
        assert k.get("status") == "integrated"
        return [_mod_hit("bias", "path-fixation", 0.6, 3)]

    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    out = await refl.modulate_for_decision(pool, "m", "trying the repo again", embedder=_Emb(),
                                           action_ref="turnM")
    assert len(out) == 1
    assert out[0]["strategy"].startswith("[try-alternative]")          # the bespoke step is returned
    assert out[0]["kind"] == "bias" and "confidence_label" in out[0]
    pend = await refl.pending_influences(pool, "m", "turnM")
    assert len(pend) == 1 and pend[0]["rung"] == "modulate"            # provenance recorded as MODULATE


@pytest.mark.asyncio
async def test_modulate_skips_tentative_nonapproach_and_strategyless(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_modulate_enabled", True)
    pool = _Pool()
    # eligible only: bias hunch w/ strategy + moderate conf. Others must be skipped.
    _seed_modulate_obs(pool, kind="strength", subject="synthesis", strength=0.9,
                       corrective_strategy="[verify] x")             # not approach-bearing
    _seed_modulate_obs(pool, kind="calibration", subject="tentative-one", strength=0.34,
                       corrective_strategy="[verify] y")             # tentative (n=1 low)
    pool.rows[("m", "calibration", "tentative-one")]["evidence_count"] = 1
    _seed_modulate_obs(pool, kind="drift", subject="no-strategy", strength=0.6)   # strategy None
    pool.rows[("m", "drift", "no-strategy")]["evidence_count"] = 3

    async def fake_similar(pool_, owner, query, **k):
        return [_mod_hit("strength", "synthesis", 0.9, 5),
                _mod_hit("calibration", "tentative-one", 0.34, 1),
                _mod_hit("drift", "no-strategy", 0.6, 3)]

    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    out = await refl.modulate_for_decision(pool, "m", "ctx", embedder=_Emb(), action_ref="t2")
    assert out == []                                                   # nothing eligible
    assert await refl.pending_influences(pool, "m", "t2") == []


@pytest.mark.asyncio
async def test_resolver_scores_modulate_influences_too(monkeypatch):
    # 2.3b: the deliberation resolver now judges rung='modulate' influences (accuracy), same as surface.
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", False)   # shadow
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="path-fixation", strength=0.6,
                       corrective_strategy="[try-alternative] pivot")
    iid = await refl.record_influence(pool, "m", "bias", "path-fixation",
                                      action_ref="turnM", rung="modulate", confidence=0.5)
    assert iid is not None

    async def fake_judge(backends, model, hunches, digest, timeout_s):
        return {0: {"verdict": "confirmed", "reason": None}}

    async def fat_digest(pool_, owner, **k):
        return {"episodes": [{"id": i} for i in range(5)], "calibration": {"confirmed": {"n": 3}}}

    monkeypatch.setattr(refl, "_llm_judge_hunches", fake_judge)
    monkeypatch.setattr(refl, "_gather_reasoning_digest", fat_digest)
    n = await refl.resolve_surface_influences(pool, "m", ["http://x"], "model")
    assert n == 1                                                      # the modulate influence was resolved
    assert pool.influences[iid]["cause"] == "confirmed"
    assert pool.influences[iid]["applied"] is False                    # shadow: recorded, belief frozen


# ── Phase 2.3c Modulate efficacy — the operational-utility signal (Agent_M's D2) ───────────────────
@pytest.mark.asyncio
async def test_record_efficacy_stamps_and_bumps_rollup():
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="path-fixation",
                       corrective_strategy="[try-alternative] pivot")
    iid = await refl.record_influence(pool, "m", "bias", "path-fixation",
                                      action_ref="t", rung="modulate", confidence=0.5)
    assert await refl.record_efficacy(pool, iid, "helped", reason="pivoted, unblocked") is True
    inf = pool.influences[iid]
    assert inf["efficacy"] == "helped" and inf["efficacy_reason"] == "pivoted, unblocked"
    track = await refl.corrective_efficacy(pool, "m", "bias", "path-fixation")
    assert track == {"trials": 1, "score": 1.0, "rate": 1.0}           # helped → +1


@pytest.mark.asyncio
async def test_efficacy_never_moves_belief():
    # The whole point of D2: efficacy is operational utility, NOT epistemic accuracy — strength is untouched.
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="path-fixation", strength=0.6,
                       corrective_strategy="[try-alternative] pivot")
    before = pool.rows[("m", "bias", "path-fixation")]["strength"]
    iid = await refl.record_influence(pool, "m", "bias", "path-fixation",
                                      action_ref="t", rung="modulate", confidence=0.5)
    await refl.record_efficacy(pool, iid, "hurt")
    assert pool.rows[("m", "bias", "path-fixation")]["strength"] == before   # belief frozen
    track = await refl.corrective_efficacy(pool, "m", "bias", "path-fixation")
    assert track["trials"] == 1 and track["score"] == -1.0 and track["rate"] == -1.0   # hurt → -1


@pytest.mark.asyncio
async def test_record_efficacy_idempotent_no_double_count():
    pool = _Pool()
    _seed_modulate_obs(pool, kind="drift", subject="x", corrective_strategy="[verify] y")
    iid = await refl.record_influence(pool, "m", "drift", "x",
                                      action_ref="t", rung="modulate", confidence=0.5)
    assert await refl.record_efficacy(pool, iid, "helped") is True
    assert await refl.record_efficacy(pool, iid, "hurt") is False       # already stamped → claim lost
    inf = pool.influences[iid]
    assert inf["efficacy"] == "helped"                                  # first verdict stands
    track = await refl.corrective_efficacy(pool, "m", "drift", "x")
    assert track["trials"] == 1 and track["score"] == 1.0              # NOT double-counted


@pytest.mark.asyncio
async def test_record_efficacy_untested_stamps_but_is_not_a_trial():
    pool = _Pool()
    _seed_modulate_obs(pool, kind="drift", subject="x", corrective_strategy="[verify] y")
    iid = await refl.record_influence(pool, "m", "drift", "x",
                                      action_ref="t", rung="modulate", confidence=0.5)
    await refl.record_efficacy(pool, iid, "untested")
    assert pool.influences[iid]["efficacy"] == "untested"              # stamped for observability
    track = await refl.corrective_efficacy(pool, "m", "drift", "x")
    assert track["trials"] == 0 and track["rate"] is None              # untested ≠ a trial (like abstain)


@pytest.mark.asyncio
async def test_not_applied_streak_increments_and_resets():
    # 2.9 enforcement foundation: the consecutive-ignore streak bumps on not_applied, resets the moment the
    # step is engaged (inconclusive counts as engaged), and untested leaves it unchanged. Only the counted pass.
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="x", corrective_strategy="[verify] y")

    async def _stamp(eff, count=True):
        iid = await refl.record_influence(pool, "m", "bias", "x",
                                          action_ref=f"r{eff}{count}{time.time()}",
                                          rung="modulate", confidence=0.5)
        await refl.record_efficacy(pool, iid, eff, count_trial=count)

    def _streak():
        return pool.rows[("m", "bias", "x")].get("corrective_not_applied_streak") or 0

    await _stamp("not_applied"); await _stamp("not_applied"); await _stamp("not_applied")
    assert _streak() == 3                                   # three ignores in a row
    await _stamp("untested")
    assert _streak() == 3                                   # unknown doesn't touch it
    await _stamp("not_applied", count=False)
    assert _streak() == 3                                   # sibling (uncounted) pass doesn't multiply it
    await _stamp("inconclusive")
    assert _streak() == 0                                   # engaged at last → reset
    await _stamp("not_applied")
    assert _streak() == 1                                   # climbs again from a clean slate


@pytest.mark.asyncio
@pytest.mark.parametrize("label", ["inconclusive", "not_applied"])
async def test_record_efficacy_applied_split_labels_stamp_but_dont_count(label):
    # The judge-labelling fix: 'inconclusive' (applied, unattributable) and 'not_applied' (never taken) are
    # BOTH valid verdicts and BOTH non-counting — they must stamp for observability yet never move the score.
    pool = _Pool()
    _seed_modulate_obs(pool, kind="drift", subject="x", corrective_strategy="[verify] y")
    iid = await refl.record_influence(pool, "m", "drift", "x",
                                      action_ref="t", rung="modulate", confidence=0.5)
    assert await refl.record_efficacy(pool, iid, label) is True
    assert pool.influences[iid]["efficacy"] == label                   # stamped
    track = await refl.corrective_efficacy(pool, "m", "drift", "x")
    assert track["trials"] == 0 and track["rate"] is None              # not a trial


def test_efficacy_taxonomy_invariants():
    # Guardrails the whole fix rests on: the two new labels are valid; only helped/neutral/hurt are TRIALS;
    # 'inconclusive' counts as APPLIED (behavioural yes) while 'not_applied'/'untested' do not; and the
    # prompt forces the taken-vs-not gate the old prose failed to carry across models.
    assert "inconclusive" in refl._VALID_EFFICACY and "not_applied" in refl._VALID_EFFICACY
    assert set(refl._EFFICACY_TRIAL) == {"helped", "neutral", "hurt"}   # unchanged — new labels never bump
    assert "inconclusive" in refl._EFFICACY_APPLIED and "not_applied" not in refl._EFFICACY_APPLIED
    assert "untested" not in refl._EFFICACY_APPLIED
    assert set(refl._EFFICACY_SCHEMA["properties"]["verdicts"]["items"]
               ["properties"]["efficacy"]["enum"]) == set(refl._VALID_EFFICACY)
    assert "not_applied" in refl._EFFICACY_SYSTEM and "inconclusive" in refl._EFFICACY_SYSTEM


@pytest.mark.asyncio
async def test_record_efficacy_sibling_stamps_without_counting():
    # One strategy trial per hunch per pass — a sibling influence records the verdict but does NOT re-count.
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="x", corrective_strategy="[verify] y")
    iid1 = await refl.record_influence(pool, "m", "bias", "x",
                                       action_ref="t1", rung="modulate", confidence=0.5)
    iid2 = await refl.record_influence(pool, "m", "bias", "x",
                                       action_ref="t2", rung="modulate", confidence=0.5)
    await refl.record_efficacy(pool, iid1, "helped", count_trial=True)
    await refl.record_efficacy(pool, iid2, "helped", count_trial=False)
    assert pool.influences[iid1]["efficacy"] == "helped" and pool.influences[iid2]["efficacy"] == "helped"
    track = await refl.corrective_efficacy(pool, "m", "bias", "x")
    assert track["trials"] == 1 and track["score"] == 1.0             # counted once, not twice


@pytest.mark.asyncio
async def test_record_efficacy_rejects_non_modulate_and_bad_verdict():
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="x", corrective_strategy="[verify] y")
    surf = await refl.record_influence(pool, "m", "bias", "x",
                                       action_ref="s", rung="surface", confidence=0.5)
    assert await refl.record_efficacy(pool, surf, "helped") is False   # surface carries no strategy → no efficacy
    assert pool.influences[surf].get("efficacy") is None
    mod = await refl.record_influence(pool, "m", "bias", "x",
                                      action_ref="m1", rung="modulate", confidence=0.5)
    assert await refl.record_efficacy(pool, mod, "bogus") is False      # invalid verdict rejected
    assert pool.influences[mod].get("efficacy") is None


@pytest.mark.asyncio
async def test_efficacy_judge_prompt_never_truncates_an_item(monkeypatch):
    # P2(b) regression: a big batch of oversized items must serialize as WHOLE, valid JSON — never a
    # mid-array slice that corrupts a strategy or silently omits the tail (efficacy loss is permanent).
    import json as _json
    import httpx
    captured = {}

    class _Resp:
        def raise_for_status(self): pass
        def json(self):
            return {"choices": [{"message": {"content": _json.dumps({"verdicts": []})}}]}

    class _Client:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, url, **kw):
            captured["prompt"] = kw["json"]["messages"][1]["content"]
            return _Resp()

    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: _Client())
    items = [{"observation": "obs " + "o" * 800, "strategy": "[verify] " + "s" * 800} for _ in range(12)]
    await refl._llm_judge_efficacy(["http://x"], "model", items, {"episodes": [{"id": 1}]}, 5.0)
    # the serialized listing (after the marker) parses cleanly — no mid-item cut
    marker = "one verdict per `i`):\n"
    blob = captured["prompt"].split(marker, 1)[1]
    parsed = _json.loads(blob)                                        # would raise if truncated mid-JSON
    assert parsed and all(set(e) == {"i", "observation", "strategy"} for e in parsed)   # every item whole
    assert [e["i"] for e in parsed] == list(range(len(parsed)))       # index-aligned prefix
    assert all(len(e["observation"]) <= 300 and len(e["strategy"]) <= 300 for e in parsed)   # per-field cap


@pytest.mark.asyncio
async def test_efficacy_judge_applied_budget_preserves_did_and_said(monkeypatch):
    # codex P2: the `applied` evidence carries BOTH the Slice-A [did:] trace AND the Slice-B [said:] intent;
    # the (previously 600-char) field cap dropped the trailing [said:], blinding the cross-check. Assert the
    # freshest application's trace AND intent both survive serialization into the judge request.
    import json as _json
    import httpx
    captured = {}

    class _Resp:
        def raise_for_status(self): pass
        def json(self):
            return {"choices": [{"message": {"content": _json.dumps({"verdicts": []})}}]}

    class _Client:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, url, **kw):
            captured["prompt"] = kw["json"]["messages"][1]["content"]
            return _Resp()

    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: _Client())
    applied = ("pursuit of '" + "obj " * 30 + "' → achieved"
               + " [did: 3 tool call(s), 3 succeeded — actions: read_file(path=project_map), grep(pattern=x)]"
               + " [said: pre-outcome intent — prioritise: cross-ref project_map; friction: none]")
    await refl._llm_judge_efficacy(["http://x"], "model",
                                   [{"observation": "o", "strategy": "[verify] s", "applied": applied}],
                                   {"episodes": [{"id": 1}]}, 5.0)
    blob = captured["prompt"].split("one verdict per `i`):\n", 1)[1]
    parsed = _json.loads(blob)
    assert "[did:" in parsed[0]["applied"] and "read_file(path=project_map)" in parsed[0]["applied"]
    assert "[said:" in parsed[0]["applied"] and "cross-ref project_map" in parsed[0]["applied"]  # tail survives


@pytest.mark.asyncio
async def test_resolver_captures_efficacy_alongside_accuracy(monkeypatch):
    # End-to-end 2.3c: one resolver pass scores ACCURACY (moves belief when live) AND, separately, EFFICACY
    # (never moves belief). Accuracy 'confirmed' but efficacy 'neutral' — the two signals are independent.
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", False)   # shadow
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="path-fixation", strength=0.6,
                       corrective_strategy="[try-alternative] pivot")
    iid = await refl.record_influence(pool, "m", "bias", "path-fixation", action_ref="turnM",
                                      rung="modulate", confidence=0.5, strategy="[try-alternative] pivot")

    async def fake_judge(backends, model, hunches, digest, timeout_s):
        return {0: {"verdict": "confirmed", "reason": None}}           # accuracy: pattern held

    eff_calls = {"n": 0}

    async def fake_eff(backends, model, items, digest, timeout_s):
        eff_calls["n"] += 1
        assert items[0]["strategy"].startswith("[try-alternative]")    # judge sees the injected step
        return {0: {"efficacy": "neutral", "reason": "applied, no clear gain"}}

    async def fat_digest(pool_, owner, **k):
        return {"episodes": [{"id": i} for i in range(5)], "calibration": {"confirmed": {"n": 3}}}

    monkeypatch.setattr(refl, "_llm_judge_hunches", fake_judge)
    monkeypatch.setattr(refl, "_llm_judge_efficacy", fake_eff)
    monkeypatch.setattr(refl, "_gather_reasoning_digest", fat_digest)
    n = await refl.resolve_surface_influences(pool, "m", ["http://x"], "model")
    assert n == 1 and eff_calls["n"] == 1
    assert pool.influences[iid]["cause"] == "confirmed"               # accuracy resolved
    assert pool.influences[iid]["efficacy"] == "neutral"             # efficacy captured, independent
    track = await refl.corrective_efficacy(pool, "m", "bias", "path-fixation")
    assert track["trials"] == 1 and track["score"] == 0.0            # neutral → a trial worth 0


@pytest.mark.asyncio
async def test_resolver_fresh_first_judges_newest_skips_in_flight_and_expires_stale(monkeypatch):
    # Phase 2.8 resolver-freshness: judge the NEWEST resolvable influence first (so warm, evidence-bearing
    # pursuits get scored instead of a stale backlog), DON'T judge a too-fresh (maybe in-flight) one, and
    # SWEEP the dead-old tail to 'abstain' so it stops clogging the queue.
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", False)
    monkeypatch.setattr(config.settings, "reflection_resolve_fresh_first", True)
    monkeypatch.setattr(config.settings, "reflection_resolve_grace_s", 1000.0)     # must age past this
    monkeypatch.setattr(config.settings, "reflection_resolve_expire_s", 5000.0)    # older than this → abstain
    now = time.time()
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="x", strength=0.6, corrective_strategy="[verify] v")
    ids = {}
    for tag, ref, age in [("stale", "pursuit:1:a", 6000), ("mid", "pursuit:2:b", 2000),
                          ("fresh", "pursuit:3:c", 100)]:
        iid = await refl.record_influence(pool, "m", "bias", "x", action_ref=ref,
                                          rung="modulate", confidence=0.5, strategy="[verify] v")
        pool.influences[iid]["created_at"] = now - age        # control age directly
        ids[tag] = iid

    judged = {"strategies": []}

    async def fake_judge(backends, model, hunches, digest, timeout_s):
        return {i: {"verdict": "confirmed", "reason": None} for i in range(len(hunches))}

    async def fake_eff(backends, model, items, digest, timeout_s):
        judged["strategies"].append(len(items))
        return {i: {"efficacy": "helped", "reason": "r"} for i in range(len(items))}

    async def fat_digest(pool_, owner, **k):
        return {"episodes": [{"id": i} for i in range(5)], "calibration": {"confirmed": {"n": 3}}}

    monkeypatch.setattr(refl, "_llm_judge_hunches", fake_judge)
    monkeypatch.setattr(refl, "_llm_judge_efficacy", fake_eff)
    monkeypatch.setattr(refl, "_gather_reasoning_digest", fat_digest)
    # max_items=1 → only the single NEWEST eligible (the 'mid' one; 'fresh' is within grace, 'stale' expired)
    await refl.resolve_surface_influences(pool, "m", ["http://x"], "model", max_items=1)

    assert pool.influences[ids["stale"]]["cause"] == "abstain"         # expired, not judged
    assert pool.influences[ids["mid"]]["cause"] == "confirmed"         # the newest ELIGIBLE → judged
    assert pool.influences[ids["fresh"]]["cause"] is None              # too fresh (within grace) → left pending


@pytest.mark.asyncio
async def test_resolver_legacy_oldest_first_when_flag_off(monkeypatch):
    # Flag off → legacy oldest-first, no expiry (byte-identical to pre-2.8).
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", False)
    monkeypatch.setattr(config.settings, "reflection_resolve_fresh_first", False)
    now = time.time()
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="x", strength=0.6, corrective_strategy="[verify] v")
    old = await refl.record_influence(pool, "m", "bias", "x", action_ref="pursuit:1:a",
                                      rung="modulate", confidence=0.5, strategy="[verify] v")
    new = await refl.record_influence(pool, "m", "bias", "x", action_ref="pursuit:2:b",
                                      rung="modulate", confidence=0.5, strategy="[verify] v")
    pool.influences[old]["created_at"] = now - 9999          # ancient — would be expired if fresh_first on
    pool.influences[new]["created_at"] = now - 10

    async def fake_judge(backends, model, hunches, digest, timeout_s):
        return {i: {"verdict": "confirmed", "reason": None} for i in range(len(hunches))}

    async def fat_digest(pool_, owner, **k):
        return {"episodes": [{"id": i} for i in range(5)], "calibration": {"confirmed": {"n": 3}}}

    monkeypatch.setattr(refl, "_llm_judge_hunches", fake_judge)
    monkeypatch.setattr(refl, "_llm_judge_efficacy",
                        lambda *a, **k: _async_none())
    monkeypatch.setattr(refl, "_gather_reasoning_digest", fat_digest)
    await refl.resolve_surface_influences(pool, "m", ["http://x"], "model", max_items=1)
    assert pool.influences[old]["cause"] == "confirmed"               # OLDEST judged first (legacy)
    assert pool.influences[new]["cause"] is None                      # not reached
    assert pool.influences[old]["cause"] != "abstain"                 # NOT expired when flag off


async def _async_none():
    return None


def test_goal_id_from_action_ref():
    # 2.3c+: the host encodes the goal id so the resolver can trace a step to its pursuit's outcome.
    assert refl._goal_id_from_action_ref("pursuit:4013:deadbeef") == 4013
    assert refl._goal_id_from_action_ref("pursuit:deadbeef") is None     # legacy goal-less pursuit ref
    assert refl._goal_id_from_action_ref("guard:abc") is None            # chat/other rungs
    assert refl._goal_id_from_action_ref("surface:xyz") is None
    assert refl._goal_id_from_action_ref(None) is None
    assert refl._goal_id_from_action_ref("pursuit::deadbeef") is None    # malformed (empty id) → no crash


@pytest.mark.asyncio
async def test_strategy_application_evidence_builds_outcome_line():
    # 2.3c+: the evidence helper joins a goal + the episode of the attempt the step rode into (first at/after
    # the injection time) into a one-line 'what came of it'.
    pool = _Pool()
    pool.goals[4013] = {"owner_agent": "m", "status": "achieved",
                        "objective": "Investigate the under-confidence pattern"}
    pool.episodes.append({"goal_id": 4013, "created_at": 100.0, "status": "success",
                          "outcome_status": "success",
                          "lessons": "decompose clarified the confidence score"})
    ev = await refl._strategy_application_evidence(pool, "m", [(4013, 50.0), (None, 1.0), (4013, 50.0)])  # dedup+None
    assert (4013, 50.0) in ev
    assert "Investigate the under-confidence pattern" in ev[(4013, 50.0)]
    assert "achieved" in ev[(4013, 50.0)] and "decompose clarified" in ev[(4013, 50.0)]
    assert await refl._strategy_application_evidence(pool, "m", []) == {}           # empty → no query


@pytest.mark.asyncio
async def test_strategy_evidence_surfaces_slice_a_trace_and_slice_b_intent():
    # Slice A: the [did: …] action trace (from actual_outcome) is surfaced so the judge can ATTRIBUTE.
    # Slice B: the [said: …] pre-outcome intent is surfaced ONLY when the probe actually ran (prefix guard) —
    # a bare action_type fallback (probe off) is noise and must NOT be surfaced.
    pool = _Pool()
    pool.goals[1] = {"owner_agent": "m", "status": "achieved", "objective": "map the repo"}
    pool.episodes.append({"goal_id": 1, "created_at": 100.0, "status": "success", "outcome_status": "success",
                          "actual_outcome": "3 tool call(s), 3 succeeded — actions: read_file(path=project_map)",
                          "attempted_strategy": "pre-outcome intent — prioritise: cross-ref project_map; friction: none"})
    line = (await refl._strategy_application_evidence(pool, "m", [(1, 50.0)]))[(1, 50.0)]
    assert "[did:" in line and "read_file(path=project_map)" in line        # A: trace surfaced
    assert "[said:" in line and "cross-ref project_map" in line             # B: intent surfaced (probe ran)

    pool2 = _Pool()
    pool2.goals[2] = {"owner_agent": "m", "status": "achieved", "objective": "x"}
    pool2.episodes.append({"goal_id": 2, "created_at": 100.0, "status": "success", "outcome_status": "success",
                           "actual_outcome": "1 tool call(s), 1 succeeded",
                           "attempted_strategy": "pursue_knowledge"})         # probe OFF → bare action_type
    line2 = (await refl._strategy_application_evidence(pool2, "m", [(2, 50.0)]))[(2, 50.0)]
    assert "[said:" not in line2                                            # action_type fallback NOT surfaced


@pytest.mark.asyncio
async def test_strategy_evidence_ignores_pre_injection_episode_and_flags_unverified():
    # 2.3c+ (review P2s): an episode PREDATING the injection is not credited as the step's result; and an
    # executor 'success' that FAILED verification must not read as a win.
    pool = _Pool()
    pool.goals[7] = {"owner_agent": "m", "status": "failed", "objective": "Fetch from GitHub"}
    pool.episodes.append({"goal_id": 7, "created_at": 10.0, "status": "success",       # BEFORE injection(50) → ignored
                          "outcome_status": "success", "lessons": "old win"})
    pool.episodes.append({"goal_id": 7, "created_at": 90.0, "status": "failure",       # the real attempt (after 50)
                          "outcome_status": "success",                                 # executor over-claimed
                          "verification_reason": "404 — target never fetched"})
    ev = await refl._strategy_application_evidence(pool, "m", [(7, 50.0)])
    line = ev[(7, 50.0)]
    assert "old win" not in line                                   # pre-injection episode excluded
    assert "self-reported success" in line                         # verified≠raw → mismatch surfaced
    assert "404" in line                                           # rejection reason preserved, not hidden


@pytest.mark.asyncio
async def test_resolver_feeds_pursuit_outcome_to_efficacy_judge(monkeypatch):
    # 2.3c+ end-to-end: a step injected into an AUTONOMOUS pursuit (goal-encoded action_ref) reaches the
    # efficacy judge WITH its pursuit outcome as `applied` — so the judge can grade helped/hurt, not untested.
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", False)      # shadow
    pool = _Pool()
    _seed_modulate_obs(pool, kind="calibration", subject="under-confidence", strength=0.6,
                       corrective_strategy="[decompose] force a numeric self-assessment")
    pool.goals[4013] = {"owner_agent": "m", "status": "achieved",
                        "objective": "Investigate the under-confidence pattern"}
    iid = await refl.record_influence(pool, "m", "calibration", "under-confidence",
                                      action_ref="pursuit:4013:abc123", rung="guard", confidence=0.72,
                                      strategy="[decompose] force a numeric self-assessment")
    inj_at = pool.influences[iid]["created_at"]
    pool.episodes.append({"goal_id": 4013, "created_at": inj_at + 1, "status": "success",   # attempt AFTER the step
                          "outcome_status": "success",
                          "lessons": "decompose clarified the confidence score"})

    seen = {}

    async def fake_judge(backends, model, hunches, digest, timeout_s):
        return {0: {"verdict": "confirmed", "reason": None}}

    async def capture_eff(backends, model, items, digest, timeout_s):
        seen["applied"] = items[0].get("applied")
        return {0: {"efficacy": "helped", "reason": "pursuit achieved after decompose"}}

    async def fat_digest(pool_, owner, **k):
        return {"episodes": [{"id": i} for i in range(5)], "calibration": {"confirmed": {"n": 3}}}

    monkeypatch.setattr(refl, "_llm_judge_hunches", fake_judge)
    monkeypatch.setattr(refl, "_llm_judge_efficacy", capture_eff)
    monkeypatch.setattr(refl, "_gather_reasoning_digest", fat_digest)
    n = await refl.resolve_surface_influences(pool, "m", ["http://x"], "model")
    assert n == 1
    assert seen.get("applied")                                            # evidence reached the judge
    assert "Investigate the under-confidence pattern" in seen["applied"]
    assert "achieved" in seen["applied"]
    track = await refl.corrective_efficacy(pool, "m", "calibration", "under-confidence")
    assert track["trials"] == 1 and track["score"] == 1.0                 # helped → +1 trial


@pytest.mark.asyncio
async def test_efficacy_evidence_is_newest_first_regardless_of_fetch_order(monkeypatch):
    # codex P2 (freshness): with >3 applications of one hunch, the judge must see the NEWEST ones — the
    # evidence selection sorts by injection time explicitly, not by fetch order. Fresh-first fetch would
    # otherwise reversed()-flip to oldest-first and drop the newest past the [:3] cap.
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", False)
    monkeypatch.setattr(config.settings, "reflection_resolve_fresh_first", True)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="x", strength=0.6, corrective_strategy="[verify] v")
    base = time.time() - 10000
    for n in range(4):                                   # goals 10..13, oldest→newest
        gid = 10 + n
        pool.goals[gid] = {"owner_agent": "m", "status": "achieved", "objective": f"objective-{gid}"}
        iid = await refl.record_influence(pool, "m", "bias", "x", action_ref=f"pursuit:{gid}:h{n}",
                                          rung="modulate", confidence=0.5, strategy="[verify] v")
        pool.influences[iid]["created_at"] = base + n * 100          # 13 newest
        pool.episodes.append({"goal_id": gid, "created_at": base + n * 100 + 1, "status": "success",
                              "outcome_status": "success", "lessons": "ok"})

    seen = {}

    async def fake_judge(backends, model, hunches, digest, timeout_s):
        return {i: {"verdict": "confirmed", "reason": None} for i in range(len(hunches))}

    async def capture_eff(backends, model, items, digest, timeout_s):
        seen["applied"] = items[0].get("applied")
        return {0: {"efficacy": "helped", "reason": "r"}}

    async def fat_digest(pool_, owner, **k):
        return {"episodes": [{"id": i} for i in range(5)], "calibration": {"confirmed": {"n": 3}}}

    monkeypatch.setattr(refl, "_llm_judge_hunches", fake_judge)
    monkeypatch.setattr(refl, "_llm_judge_efficacy", capture_eff)
    monkeypatch.setattr(refl, "_gather_reasoning_digest", fat_digest)
    await refl.resolve_surface_influences(pool, "m", ["http://x"], "model", max_items=12)
    assert "objective-13" in seen["applied"]             # the NEWEST application IS judged
    assert "objective-10" not in seen["applied"]         # the oldest of four is dropped past the [:3] cap


@pytest.mark.asyncio
async def test_resolver_skips_efficacy_when_no_strategy(monkeypatch):
    # A surface-only hunch (no strategy) is scored for accuracy but the efficacy judge is NEVER called.
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", False)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="plain", strength=0.6, corrective_strategy=None)
    await refl.record_influence(pool, "m", "bias", "plain",
                                action_ref="s", rung="surface", confidence=0.5)

    async def fake_judge(backends, model, hunches, digest, timeout_s):
        return {0: {"verdict": "confirmed", "reason": None}}

    async def boom_eff(backends, model, items, digest, timeout_s):
        raise AssertionError("efficacy judge must not run without a strategy")

    async def fat_digest(pool_, owner, **k):
        return {"episodes": [{"id": i} for i in range(5)], "calibration": {"confirmed": {"n": 3}}}

    monkeypatch.setattr(refl, "_llm_judge_hunches", fake_judge)
    monkeypatch.setattr(refl, "_llm_judge_efficacy", boom_eff)
    monkeypatch.setattr(refl, "_gather_reasoning_digest", fat_digest)
    assert await refl.resolve_surface_influences(pool, "m", ["http://x"], "model") == 1


@pytest.mark.asyncio
async def test_resolver_efficacy_judge_failure_leaves_unstamped(monkeypatch):
    # A failed efficacy judge must NOT block accuracy resolution — a lost trial, not a lost belief.
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", False)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="path-fixation", strength=0.6,
                       corrective_strategy="[try-alternative] pivot")
    iid = await refl.record_influence(pool, "m", "bias", "path-fixation",
                                      action_ref="turnM", rung="modulate", confidence=0.5,
                                      strategy="[try-alternative] pivot")

    async def fake_judge(backends, model, hunches, digest, timeout_s):
        return {0: {"verdict": "confirmed", "reason": None}}

    async def failed_eff(backends, model, items, digest, timeout_s):
        return None                                                   # judge FAILED

    async def fat_digest(pool_, owner, **k):
        return {"episodes": [{"id": i} for i in range(5)], "calibration": {"confirmed": {"n": 3}}}

    monkeypatch.setattr(refl, "_llm_judge_hunches", fake_judge)
    monkeypatch.setattr(refl, "_llm_judge_efficacy", failed_eff)
    monkeypatch.setattr(refl, "_gather_reasoning_digest", fat_digest)
    assert await refl.resolve_surface_influences(pool, "m", ["http://x"], "model") == 1
    assert pool.influences[iid]["cause"] == "confirmed"              # accuracy still resolved
    assert pool.influences[iid].get("efficacy") is None             # efficacy left for a future tick


@pytest.mark.asyncio
async def test_resolver_efficacy_one_trial_across_repeat_injections(monkeypatch):
    # The same hunch modulated across TWO turns = 2 efficacy stamps but ONE counted trial (no inflation).
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", False)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="path-fixation", strength=0.6,
                       corrective_strategy="[try-alternative] pivot")
    iid1 = await refl.record_influence(pool, "m", "bias", "path-fixation", action_ref="turn1",
                                       rung="modulate", confidence=0.5, strategy="[try-alternative] pivot")
    iid2 = await refl.record_influence(pool, "m", "bias", "path-fixation", action_ref="turn2",
                                       rung="modulate", confidence=0.5, strategy="[try-alternative] pivot")

    async def fake_judge(backends, model, hunches, digest, timeout_s):
        return {0: {"verdict": "abstain", "reason": None}}

    async def fake_eff(backends, model, items, digest, timeout_s):
        return {0: {"efficacy": "helped", "reason": None}}

    async def fat_digest(pool_, owner, **k):
        return {"episodes": [{"id": i} for i in range(5)], "calibration": {"confirmed": {"n": 3}}}

    monkeypatch.setattr(refl, "_llm_judge_hunches", fake_judge)
    monkeypatch.setattr(refl, "_llm_judge_efficacy", fake_eff)
    monkeypatch.setattr(refl, "_gather_reasoning_digest", fat_digest)
    await refl.resolve_surface_influences(pool, "m", ["http://x"], "model")
    assert pool.influences[iid1]["efficacy"] == "helped"
    assert pool.influences[iid2]["efficacy"] == "helped"             # both stamped (provenance)
    track = await refl.corrective_efficacy(pool, "m", "bias", "path-fixation")
    assert track["trials"] == 1 and track["score"] == 1.0            # counted ONCE, not twice


# ── Phase 2.4 Guard — the high-friction gate (Agent_M's safety rung, co-designed 2026-09-27) ───────
@pytest.mark.asyncio
async def test_guard_off_by_default(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_guard_enabled", False)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="repeats a dead-end", corrective_strategy="[verify] x")
    assert await refl.guard_for_decision(pool, "m", "some context", embedder=_Emb()) == []


@pytest.mark.asyncio
async def test_guard_fires_on_well_established_failure_carrying_the_step(monkeypatch):
    # G4: a well-established failure hunch gates AND carries its corrective step; records a `guard` influence.
    monkeypatch.setattr(config.settings, "reflection_guard_enabled", True)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="repeats a dead-end",
                       corrective_strategy="[try-alternative] pivot on repeat")

    async def fake_similar(pool_, owner, query, **k):
        return [_mod_hit("bias", "repeats a dead-end", 0.9, 5)]        # score 0.95 → well-established

    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    out = await refl.guard_for_decision(pool, "m", "about to retry the same call", embedder=_Emb(),
                                        action_ref="turnG")
    assert len(out) == 1
    assert out[0]["confidence_label"] == "well-established"
    assert out[0]["strategy"] == "[try-alternative] pivot on repeat"   # carries the Modulate step (G4)
    pend = await refl.pending_influences(pool, "m", "turnG")
    assert len(pend) == 1 and pend[0]["rung"] == "guard"              # provenance recorded as GUARD


@pytest.mark.asyncio
async def test_guard_skips_moderate_and_nonfailure(monkeypatch):
    # Only WELL-ESTABLISHED FAILURE-kind hunches gate. Moderate→Modulate's job; non-failure kind→never Guard.
    monkeypatch.setattr(config.settings, "reflection_guard_enabled", True)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="moderate-fail", corrective_strategy="[verify] a")
    _seed_modulate_obs(pool, kind="strength", subject="well-est-strength", corrective_strategy="[verify] b")

    async def fake_similar(pool_, owner, query, **k):
        return [_mod_hit("strength", "well-est-strength", 0.9, 5),     # well-established but NOT a failure kind
                _mod_hit("bias", "moderate-fail", 0.6, 3)]             # failure kind but only moderately held

    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    out = await refl.guard_for_decision(pool, "m", "ctx", embedder=_Emb(), action_ref="t")
    assert out == []
    assert await refl.pending_influences(pool, "m", "t") == []


@pytest.mark.asyncio
async def test_guard_fires_without_a_strategy(monkeypatch):
    # A strategy is a BONUS, not a requirement — the gate itself is the value (unlike Modulate).
    monkeypatch.setattr(config.settings, "reflection_guard_enabled", True)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="calibration", subject="overconfident-on-X", corrective_strategy=None)

    async def fake_similar(pool_, owner, query, **k):
        return [_mod_hit("calibration", "overconfident-on-X", 0.8, 5)]  # well-established, no strategy

    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    out = await refl.guard_for_decision(pool, "m", "ctx", embedder=_Emb(), action_ref="t")
    assert len(out) == 1 and out[0]["strategy"] is None                # gates anyway
    assert (await refl.pending_influences(pool, "m", "t"))[0]["rung"] == "guard"


@pytest.mark.asyncio
async def test_modulate_excludes_a_guarded_hunch(monkeypatch):
    # G4 supersession: when Guard already spoke to a hunch, Modulate must NOT double-inject it.
    monkeypatch.setattr(config.settings, "reflection_modulate_enabled", True)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="repeats a dead-end", strength=0.6,
                       corrective_strategy="[try-alternative] pivot")

    async def fake_similar(pool_, owner, query, **k):
        return [_mod_hit("bias", "repeats a dead-end", 0.6, 3)]

    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    # without exclude → Modulate fires
    out1 = await refl.modulate_for_decision(pool, "m", "ctx", embedder=_Emb(), action_ref="t1")
    assert len(out1) == 1
    # with the hunch excluded (Guard took it) → Modulate stays silent
    out2 = await refl.modulate_for_decision(pool, "m", "ctx", embedder=_Emb(), action_ref="t2",
                                            exclude={("bias", "repeats a dead-end")})
    assert out2 == []
    assert await refl.pending_influences(pool, "m", "t2") == []


@pytest.mark.asyncio
async def test_resolver_scores_guard_accuracy_and_efficacy(monkeypatch):
    # Guard reuses the whole back half: accuracy (confirmed here) + efficacy (2.3c), belief frozen in shadow.
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", False)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="repeats a dead-end", strength=0.8,
                       corrective_strategy="[try-alternative] pivot")
    iid = await refl.record_influence(pool, "m", "bias", "repeats a dead-end", action_ref="turnG",
                                      rung="guard", confidence=0.9, strategy="[try-alternative] pivot")

    async def fake_judge(backends, model, hunches, digest, timeout_s):
        return {0: {"verdict": "confirmed", "reason": None}}          # the failure recurred → hunch holds

    async def fake_eff(backends, model, items, digest, timeout_s):
        return {0: {"efficacy": "helped", "reason": "pausing avoided the loop"}}

    async def fat_digest(pool_, owner, **k):
        return {"episodes": [{"id": i} for i in range(5)], "calibration": {"confirmed": {"n": 3}}}

    monkeypatch.setattr(refl, "_llm_judge_hunches", fake_judge)
    monkeypatch.setattr(refl, "_llm_judge_efficacy", fake_eff)
    monkeypatch.setattr(refl, "_gather_reasoning_digest", fat_digest)
    n = await refl.resolve_surface_influences(pool, "m", ["http://x"], "model")
    assert n == 1
    assert pool.influences[iid]["cause"] == "confirmed"              # accuracy scored
    assert pool.influences[iid]["applied"] is False                  # shadow: belief frozen
    assert pool.influences[iid]["efficacy"] == "helped"             # efficacy captured on the guard influence
    track = await refl.corrective_efficacy(pool, "m", "bias", "repeats a dead-end")
    assert track["trials"] == 1 and track["score"] == 1.0


@pytest.mark.asyncio
async def test_resolver_guard_quiet_it_refute(monkeypatch):
    # G3 quiet-it: a reasoned bypass that SUCCEEDS reads as 'the failure did NOT recur' → refute. In shadow it
    # records the refute (applied=False); with learning on this is what drops the hunch out of well-established.
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", False)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="repeats a dead-end", strength=0.8,
                       corrective_strategy="[try-alternative] pivot")
    iid = await refl.record_influence(pool, "m", "bias", "repeats a dead-end",
                                      action_ref="turnG", rung="guard", confidence=0.9)

    async def fake_judge(backends, model, hunches, digest, timeout_s):
        return {0: {"verdict": "refuted", "reason": "data_drift"}}    # bypassed with reason, succeeded

    async def fat_digest(pool_, owner, **k):
        return {"episodes": [{"id": i} for i in range(5)], "calibration": {"confirmed": {"n": 3}}}

    monkeypatch.setattr(refl, "_llm_judge_hunches", fake_judge)
    monkeypatch.setattr(refl, "_gather_reasoning_digest", fat_digest)
    n = await refl.resolve_surface_influences(pool, "m", ["http://x"], "model")
    assert n == 1
    assert pool.influences[iid]["cause"] == "refuted"               # quiet-it: the over-cautious guard fades


@pytest.mark.asyncio
async def test_strategyless_guard_is_never_credited_efficacy(monkeypatch):
    # Review P2: a Guard that fired WITHOUT a step must not be scored for efficacy — even if the observation
    # later gains a corrective_strategy (derived after the injection). Efficacy keys on the INFLUENCE's
    # injected_strategy (NULL here), not the obs's current one, so no phantom trial corrupts the rollup.
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", False)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="repeats a dead-end", strength=0.8,
                       corrective_strategy=None)                     # no strategy at injection time
    iid = await refl.record_influence(pool, "m", "bias", "repeats a dead-end", action_ref="turnG",
                                      rung="guard", confidence=0.9, strategy=None)   # stepless gate
    assert pool.influences[iid]["injected_strategy"] is None
    # a strategy is derived LATER (simulating derive_corrective_strategies between injection and resolution)
    pool.rows[("m", "bias", "repeats a dead-end")]["corrective_strategy"] = "[verify] added-after-the-fact"

    async def fake_judge(backends, model, hunches, digest, timeout_s):
        return {0: {"verdict": "confirmed", "reason": None}}

    async def boom_eff(backends, model, items, digest, timeout_s):
        raise AssertionError("efficacy must NOT run for a strategyless injection")

    async def fat_digest(pool_, owner, **k):
        return {"episodes": [{"id": i} for i in range(5)], "calibration": {"confirmed": {"n": 3}}}

    monkeypatch.setattr(refl, "_llm_judge_hunches", fake_judge)
    monkeypatch.setattr(refl, "_llm_judge_efficacy", boom_eff)
    monkeypatch.setattr(refl, "_gather_reasoning_digest", fat_digest)
    n = await refl.resolve_surface_influences(pool, "m", ["http://x"], "model")
    assert n == 1 and pool.influences[iid]["cause"] == "confirmed"   # accuracy still scores
    assert pool.influences[iid].get("efficacy") is None             # NO phantom efficacy trial
    track = await refl.corrective_efficacy(pool, "m", "bias", "repeats a dead-end")
    assert track["trials"] == 0                                      # rollup uncorrupted


@pytest.mark.asyncio
async def test_faded_hunch_no_longer_trips_guard(monkeypatch):
    # Review P2: confidence is graded on LIVE (decayed) strength — a once-well-established failure hunch that
    # has since faded must drop below the well-established band and stop gating.
    import time as _t
    monkeypatch.setattr(config.settings, "reflection_guard_enabled", True)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="stale-fixation", corrective_strategy="[verify] x")
    tau = float(config.settings.reflection_decay_tau_s)
    old = _t.time() - 2.0 * tau                                     # ~2 decay constants ago → strength * e^-2

    async def fake_similar(pool_, owner, query, **k):
        # stored strength 0.9 + 5 corroborations reads 0.95 (well-established) ONLY if not decayed;
        # last_reinforced 2*tau ago drags live strength to ~0.12 → score well below 0.7.
        return [{"kind": "bias", "subject": "stale-fixation", "observation": "o", "reasoning": "r",
                 "status": "integrated", "strength": 0.9, "evidence_count": 5,
                 "last_reinforced": old, "similarity": 0.6}]

    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    out = await refl.guard_for_decision(pool, "m", "ctx", embedder=_Emb(), action_ref="t")
    assert out == []                                                # faded → no longer well-established → no gate


# ── Phase 2.4b Guard — the verification-availability 'dark room' gate (Agent_M's G1, co-designed) ───
_WALL = ("Blocked: cannot complete this — auth:repo_list_repos. What would unblock it: a valid "
         "credential/token for the target.")


class _EmbTopic:
    """Topic-aware fake embedder — a vector aligned to a coarse topic bucket so cosine reflects topic overlap.
    Lets 2.4b's SCOPED topic-match (context vs recent thrash task text) be controlled deterministically."""
    def embed(self, text):
        t = (text or "").lower()
        v = [0.0] * 384
        if "repo" in t:
            v[0] = 1.0
        elif "math" in t or "pearson" in t:
            v[1] = 1.0
        else:
            v[2] = 1.0
        return v


def _thrash(task):
    return (f"Blocked: cannot complete this — thrash:{task}. What would unblock it: a different approach or "
            f"more context — repeated attempts made no progress.")


def _seed_episodes(pool, owner, reasons):
    for r in reasons:
        pool.episodes.append({"owner_agent": owner, "verification_reason": r})


@pytest.mark.asyncio
async def test_thrash_gate_off_by_default(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_enabled", False)
    pool = _Pool()
    _seed_episodes(pool, "m", [_thrash("repo map")] * 5)
    assert await refl.thrash_gate_for_decision(pool, "m", "the repo map", embedder=_EmbTopic()) == []


@pytest.mark.asyncio
async def test_thrash_gate_excludes_walls(monkeypatch):
    # H1: auth/capability 'walls' carry NO 'repeated attempts' marker → a window of walls never arms the gate.
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_enabled", True)
    pool = _Pool()
    _seed_episodes(pool, "m", [_WALL] * 10)
    assert await refl.thrash_gate_for_decision(pool, "m", "the repo map", embedder=_EmbTopic()) == []


@pytest.mark.asyncio
async def test_thrash_gate_needs_min_thrash(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_min", 3)
    pool = _Pool()
    _seed_episodes(pool, "m", [_thrash("repo map"), _thrash("repo map"), _WALL, _WALL])   # 2 < min 3
    assert await refl.thrash_gate_for_decision(pool, "m", "the repo map", embedder=_EmbTopic()) == []


@pytest.mark.asyncio
async def test_thrash_gate_scoped_fires_and_attributes(monkeypatch):
    # H2 scoped (topic-matched) + H3b: recent thrash on a topic ~ THIS turn → fire + attribute a `guard`
    # influence to a relevant failure hunch (the live thrash becomes evidence for it).
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_min", 2)
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_global_ratio", 0.5)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="repetitive failure loops", strength=0.5,
                       corrective_strategy="[try-alternative] pivot")
    _seed_episodes(pool, "m", [_thrash("repo map"), _thrash("repo map")] + [_WALL] * 8)   # density 0.2

    async def fake_similar(pool_, owner, query, **k):
        return [_mod_hit("bias", "repetitive failure loops", 0.5, 3)]

    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    out = await refl.thrash_gate_for_decision(pool, "m", "trying the repo map again", embedder=_EmbTopic(),
                                              action_ref="tG")
    assert len(out) == 1 and out[0]["trigger"] == "scoped"           # topic-matched, density below global
    assert out[0]["kind"] == "bias" and out[0]["strategy"] == "[try-alternative] pivot"   # carries the step
    pend = await refl.pending_influences(pool, "m", "tG")
    assert len(pend) == 1 and pend[0]["rung"] == "guard"             # H3b attribution


@pytest.mark.asyncio
async def test_thrash_gate_global_fires_without_attribution(monkeypatch):
    # H2 global 'dizzy': thrash DENSITY over threshold but THIS turn is off-topic → fire the warning
    # REACTIVELY with NO attribution (never attach an unrelated belief — the review's P2b + documented H3).
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_min", 2)
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_global_ratio", 0.5)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="calibration", subject="persistent tool failure loops", strength=0.6)
    _seed_episodes(pool, "m", [_thrash("repo map")] * 5 + [_WALL] * 3)   # density 0.625; topic = repo

    async def boom(pool_, owner, query, **k):
        raise AssertionError("global trigger must not retrieve/attribute a hunch")

    monkeypatch.setattr(refl, "find_similar_self_observations", boom)
    out = await refl.thrash_gate_for_decision(pool, "m", "an unrelated math question", embedder=_EmbTopic(),
                                              action_ref="tG")
    assert len(out) == 1 and out[0]["trigger"] == "global"
    assert "kind" not in out[0] and "strategy" not in out[0]         # NO attribution on a global trigger
    assert await refl.pending_influences(pool, "m", "tG") == []      # no influence recorded


@pytest.mark.asyncio
async def test_thrash_gate_efficacy_gate_drops_step_but_still_fires(monkeypatch):
    # Efficacy-gate PARITY on the 2.4b thrash path: a persistently-hurt step must be dropped here too (this
    # path carries the SAME corrective step as Guard and would otherwise bypass the gate). The dark-room
    # warning STILL fires + STILL attributes a `guard` influence — only the hurt step is omitted.
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_min", 2)
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_global_ratio", 0.5)
    monkeypatch.setattr(config.settings, "reflection_modulate_efficacy_gate_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_modulate_efficacy_min_trials", 3)
    monkeypatch.setattr(config.settings, "reflection_modulate_efficacy_floor", -2.0)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="repetitive failure loops", strength=0.5,
                       corrective_strategy="[try-alternative] pivot")
    row = pool.rows[("m", "bias", "repetitive failure loops")]
    row["corrective_efficacy_trials"] = 5        # persistently hurt
    row["corrective_efficacy_score"] = -5.0
    _seed_episodes(pool, "m", [_thrash("repo map"), _thrash("repo map")] + [_WALL] * 8)   # density 0.2

    async def fake_similar(pool_, owner, query, **k):
        return [_mod_hit("bias", "repetitive failure loops", 0.5, 3)]

    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    out = await refl.thrash_gate_for_decision(pool, "m", "trying the repo map again", embedder=_EmbTopic(),
                                              action_ref="tG")
    assert len(out) == 1 and out[0]["trigger"] == "scoped"           # the gate STILL fires
    assert out[0]["kind"] == "bias" and out[0]["strategy"] is None    # but the persistently-hurt step is dropped
    pend = await refl.pending_influences(pool, "m", "tG")
    assert len(pend) == 1 and pend[0]["rung"] == "guard"             # attribution still recorded (stepless)


@pytest.mark.asyncio
async def test_thrash_gate_efficacy_gate_off_keeps_step(monkeypatch):
    # Gate OFF → byte-identical: the persistently-hurt step is still carried on the thrash path.
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_min", 2)
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_global_ratio", 0.5)
    monkeypatch.setattr(config.settings, "reflection_modulate_efficacy_gate_enabled", False)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="repetitive failure loops", strength=0.5,
                       corrective_strategy="[try-alternative] pivot")
    row = pool.rows[("m", "bias", "repetitive failure loops")]
    row["corrective_efficacy_trials"] = 5
    row["corrective_efficacy_score"] = -5.0
    _seed_episodes(pool, "m", [_thrash("repo map"), _thrash("repo map")] + [_WALL] * 8)

    async def fake_similar(pool_, owner, query, **k):
        return [_mod_hit("bias", "repetitive failure loops", 0.5, 3)]

    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    out = await refl.thrash_gate_for_decision(pool, "m", "trying the repo map again", embedder=_EmbTopic(),
                                              action_ref="tG")
    assert len(out) == 1 and out[0]["strategy"] == "[try-alternative] pivot"   # unchanged when gate off


@pytest.mark.asyncio
async def test_thrash_gate_armed_but_off_topic_and_not_dizzy_stays_silent(monkeypatch):
    # Enough thrash to arm, but THIS turn is off-topic AND density below global → neither trigger → silent.
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_min", 2)
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_global_ratio", 0.5)
    pool = _Pool()
    _seed_episodes(pool, "m", [_thrash("repo map"), _thrash("repo map")] + [_WALL] * 8)   # density 0.2, topic repo
    out = await refl.thrash_gate_for_decision(pool, "m", "an unrelated math question", embedder=_EmbTopic(),
                                              action_ref="t")
    assert out == []
    assert await refl.pending_influences(pool, "m", "t") == []


@pytest.mark.asyncio
async def test_thrash_gate_influence_scored_and_shadow_frozen(monkeypatch):
    # The scoped 2.4b guard influence rides the SAME resolver: confirmed (thrash held) → would strengthen, but
    # shadow keeps applied=False — Agent_M's graduation fuel accruing without moving the belief yet.
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_min", 2)
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", False)
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="repetitive failure loops", strength=0.5,
                       corrective_strategy="[try-alternative] pivot")
    _seed_episodes(pool, "m", [_thrash("repo map"), _thrash("repo map")] + [_WALL] * 8)

    async def fake_similar(pool_, owner, query, **k):
        return [_mod_hit("bias", "repetitive failure loops", 0.5, 3)]

    async def fake_judge(backends, model, hunches, digest, timeout_s):
        return {0: {"verdict": "confirmed", "reason": None}}

    async def fake_eff(backends, model, items, digest, timeout_s):
        return {0: {"efficacy": "helped", "reason": None}}

    async def fat_digest(pool_, owner, **k):
        return {"episodes": [{"id": i} for i in range(5)], "calibration": {"confirmed": {"n": 3}}}

    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    monkeypatch.setattr(refl, "_llm_judge_hunches", fake_judge)
    monkeypatch.setattr(refl, "_llm_judge_efficacy", fake_eff)
    monkeypatch.setattr(refl, "_gather_reasoning_digest", fat_digest)
    await refl.thrash_gate_for_decision(pool, "m", "the repo map again", embedder=_EmbTopic(), action_ref="tG")
    n = await refl.resolve_surface_influences(pool, "m", ["http://x"], "model")
    assert n == 1
    infl = [i for i in pool.influences.values() if i["rung"] == "guard"][0]
    assert infl["cause"] == "confirmed" and infl["applied"] is False   # scored, belief frozen (shadow)


@pytest.mark.asyncio
async def test_thrash_task_extraction_and_cosine():
    # units: task extraction strips the boilerplate; cosine is a normalized dot.
    assert refl._thrash_task(_thrash("repo map")) == "repo map"
    assert refl._thrash_task("no marker here") == "no marker here"
    assert refl._cosine([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert refl._cosine([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert refl._cosine([], [1.0]) == 0.0


@pytest.mark.asyncio
async def test_recent_thrash_ownership_isolation_and_null_fold():
    # Review P2: SHARED graph reads STRICTLY the owner (no cross-agent leak); ISOLATED folds in NULL-owned
    # (postmortem-off) episodes — but STILL never another agent's owner-stamped rows.
    pool = _Pool()
    _seed_episodes(pool, None, [_thrash("repo map")] * 5)             # this agent's NULL-owned (postmortem off)
    _seed_episodes(pool, "other", [_thrash("x")] * 3)                 # a DIFFERENT agent's thrashing
    n_shared, tot_shared, _ = await refl._recent_thrash(pool, "fresh", 15, isolated=False)
    assert (n_shared, tot_shared) == (0, 0)                          # shared: no NULL, no cross-agent
    n_iso, tot_iso, _ = await refl._recent_thrash(pool, "fresh", 15, isolated=True)
    assert n_iso == 5 and tot_iso == 5                               # isolated: NULL-owned yes, 'other' NO


def test_reflect_prompt_includes_verification_reason():
    # Review P2: the accuracy judge's evidence must carry verification_reason (the 'thrash:' no-progress
    # marker) so a 2.4b guard influence can be substantiated — else thrash looks like any blocked outcome.
    digest = {"episodes": [{"id": 1, "action_type": "pursue_knowledge", "status": "failure",
                            "verification_reason": _thrash("repo map")}], "calibration": {}, "surprises": []}
    prompt = refl._build_reflect_prompt(digest, None)
    assert "verification_reason" in prompt and "repeated attempts made no progress" in prompt


@pytest.mark.asyncio
async def test_gather_digest_isolated_folds_null_owner_episodes():
    # Review P2: an isolated agent's resolver digest must include NULL-owned (postmortem-off) episodes even
    # when older owner-stamped rows exist — the same owner-or-NULL window the 2.4b gate saw.
    pool = _Pool()
    pool.episodes.append({"owner_agent": "m", "id": 1, "status": "success", "verification_reason": None})
    for i in range(4):                                                # newer NULL-owned thrash
        pool.episodes.append({"owner_agent": None, "id": 10 + i, "status": "failure",
                              "verification_reason": _thrash("repo map")})
    d_shared = await refl._gather_reasoning_digest(pool, "m", isolated=False)
    assert len(d_shared["episodes"]) == 1                            # legacy owner-scoped: only the stamped row
    d_iso = await refl._gather_reasoning_digest(pool, "m", isolated=True)
    assert len(d_iso["episodes"]) == 5                               # isolated: owner-stamped + NULL-owned
    assert any("repeated attempts" in (e.get("verification_reason") or "") for e in d_iso["episodes"])


@pytest.mark.asyncio
async def test_thrash_gate_unrelated_tasks_dont_hide_relevant_topic(monkeypatch):
    # Review P2: newer unrelated thrash (math) must not truncate an older still-in-window repeated topic
    # (repo) out of the scoped match. Density is below global, so ONLY the per-topic match can fire it.
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_min", 2)
    monkeypatch.setattr(config.settings, "reflection_guard_thrash_global_ratio", 0.9)   # global won't fire
    pool = _Pool()
    _seed_modulate_obs(pool, kind="bias", subject="repetitive failure loops", strength=0.5)
    # newest-first the fake reverses insertion, so insert repo (older) then math (newer)
    _seed_episodes(pool, "m", [_thrash("repo map task"), _thrash("repo map task")]
                   + [_thrash("math pearson task"), _thrash("math pearson task")] + [_WALL] * 6)

    async def fake_similar(pool_, owner, query, **k):
        return [_mod_hit("bias", "repetitive failure loops", 0.5, 3)]

    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    out = await refl.thrash_gate_for_decision(pool, "m", "back to the repo map", embedder=_EmbTopic(),
                                              action_ref="tG")
    assert len(out) == 1 and out[0]["trigger"] == "scoped"          # repo topic preserved despite newer math


# ── Phase 2.5a Consolidation — graduate a validated hunch+strategy into a durable procedure (Agent_M) ──
def _seed_consolidation_ready(pool, *, kind="bias", subject="repeats a dead-end", strength=0.9, count=5,
                              eff_trials=6, eff_score=5.0, strategy="[try-alternative] pivot",
                              consolidated=None):
    pool.rows[("m", kind, subject)] = {
        "strength": strength, "evidence_count": count, "evidence_refs": "[]", "status": "integrated",
        "last_reinforced": time.time(), "observation": f"I tend to {subject}", "reasoning": "acct",
        "reasoning_embedding": [0.1] * 384, "corrective_strategy": strategy, "corrective_strategy_at": None,
        "corrective_efficacy_trials": eff_trials, "corrective_efficacy_score": eff_score,
        "consolidated_procedure_id": consolidated}


@pytest.mark.asyncio
async def test_consolidate_off_by_default(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_consolidate_enabled", False)
    pool = _Pool()
    _seed_consolidation_ready(pool)
    assert await refl.consolidate_validated_hunches(pool, "m", embedder=_Emb(), mint_enabled=True) == 0


@pytest.mark.asyncio
async def test_consolidation_candidates_gates(monkeypatch):
    # Both gates: well-established (accuracy) AND rate >= 0.5 over >= 5 trials (efficacy, Agent_M's C1).
    monkeypatch.setattr(config.settings, "reflection_consolidate_enabled", True)
    pool = _Pool()
    _seed_consolidation_ready(pool, subject="ready", strength=0.9, eff_trials=6, eff_score=5.0)   # passes
    _seed_consolidation_ready(pool, subject="too-few-trials", eff_trials=3, eff_score=3.0)        # trials<5
    _seed_consolidation_ready(pool, subject="low-rate", eff_trials=6, eff_score=1.0)              # rate 0.17
    _seed_consolidation_ready(pool, subject="moderate", strength=0.5, count=2, eff_trials=6, eff_score=5.0)
    pool.rows[("m", "bias", "moderate")]["evidence_count"] = 2                                    # not well-est
    cands = await refl.consolidation_candidates(pool, "m")
    subs = {c["subject"] for c in cands}
    assert subs == {"ready"}                                       # only the one clearing BOTH gates
    assert cands[0]["efficacy_rate"] >= 0.5 and cands[0]["efficacy_trials"] >= 5


@pytest.mark.asyncio
async def test_consolidate_shadow_logs_but_mints_nothing(monkeypatch):
    # Shadow (learning off): proposed consolidations are logged, but NO procedure is minted and the hunch is
    # NOT marked consolidated — Agent_M sees the ledger before anything changes her behaviour.
    monkeypatch.setattr(config.settings, "reflection_consolidate_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", False)
    pool = _Pool()
    _seed_consolidation_ready(pool)
    n = await refl.consolidate_validated_hunches(pool, "m", embedder=_Emb(), mint_enabled=False)
    assert n == 0 and pool.procedures == []
    assert pool.rows[("m", "bias", "repeats a dead-end")]["consolidated_procedure_id"] is None


@pytest.mark.asyncio
async def test_consolidate_learning_mints_and_retires(monkeypatch):
    # Learning on: mint a symbol_procedure + mark the hunch consolidated (C2 — proposition retired).
    monkeypatch.setattr(config.settings, "reflection_consolidate_enabled", True)
    pool = _Pool()
    _seed_consolidation_ready(pool, strategy="[try-alternative] pivot on repeat")
    n = await refl.consolidate_validated_hunches(pool, "m", embedder=_Emb(), mint_enabled=True)
    assert n == 1 and len(pool.procedures) == 1
    proc = pool.procedures[0]
    assert proc["metadata"] and "consolidation" in proc["metadata"]        # tagged source
    assert "pivot on repeat" in proc["description"]                        # action carried into the procedure
    pid = pool.rows[("m", "bias", "repeats a dead-end")]["consolidated_procedure_id"]
    assert pid == proc["id"] and pid != -1                                 # real id linked (not the sentinel)


@pytest.mark.asyncio
async def test_consolidate_idempotent_skips_already_graduated(monkeypatch):
    monkeypatch.setattr(config.settings, "reflection_consolidate_enabled", True)
    pool = _Pool()
    _seed_consolidation_ready(pool, consolidated=99)                       # already graduated
    assert await refl.consolidation_candidates(pool, "m") == []           # excluded from candidates
    assert await refl.consolidate_validated_hunches(pool, "m", embedder=_Emb(), mint_enabled=True) == 0


@pytest.mark.asyncio
async def test_consolidate_revalidates_under_lock(monkeypatch):
    # Review P2: eligibility is re-checked UNDER the row lock, so a candidate whose evidence lapsed since
    # selection (here: its strategy was cleared) does NOT mint or mark. _mint reads the live row, not the
    # stale candidate dict.
    monkeypatch.setattr(config.settings, "reflection_consolidate_enabled", True)
    monkeypatch.setattr(config.settings, "procedures_enabled", True)
    pool = _Pool()
    _seed_consolidation_ready(pool, subject="lapsed")
    stale = {"kind": "bias", "subject": "lapsed", "observation": "I tend to lapse",
             "strategy": "[try-alternative] pivot", "confidence": 0.9, "efficacy_trials": 6,
             "efficacy_rate": 0.83}                                    # looked eligible at selection time
    pool.rows[("m", "bias", "lapsed")]["corrective_strategy"] = None   # ...but the strategy is now gone
    pid = await refl._mint_consolidated_procedure(pool, "m", stale, _Emb())
    assert pid is None and pool.procedures == []
    assert pool.rows[("m", "bias", "lapsed")]["consolidated_procedure_id"] is None   # not marked


@pytest.mark.asyncio
async def test_consolidate_requires_procedures_enabled(monkeypatch):
    # Review P2: minting would silence the hunch (C2 retire) but the procedure can't SURFACE when procedures
    # are off — so don't graduate.
    monkeypatch.setattr(config.settings, "reflection_consolidate_enabled", True)
    monkeypatch.setattr(config.settings, "procedures_enabled", False)
    pool = _Pool()
    _seed_consolidation_ready(pool)
    n = await refl.consolidate_validated_hunches(pool, "m", embedder=_Emb(), mint_enabled=True)
    assert n == 0 and pool.procedures == []
    assert pool.rows[("m", "bias", "repeats a dead-end")]["consolidated_procedure_id"] is None


@pytest.mark.asyncio
async def test_consolidate_requires_usable_embedding(monkeypatch):
    # Review P2: no embedder → _embed None → find_matching_procedures would exclude the NULL-embedding row, so
    # the replacement could never surface. Leave the hunch unconsolidated for a retry.
    monkeypatch.setattr(config.settings, "reflection_consolidate_enabled", True)
    monkeypatch.setattr(config.settings, "procedures_enabled", True)
    pool = _Pool()
    _seed_consolidation_ready(pool)
    n = await refl.consolidate_validated_hunches(pool, "m", embedder=None, mint_enabled=True)
    assert n == 0 and pool.procedures == []
    assert pool.rows[("m", "bias", "repeats a dead-end")]["consolidated_procedure_id"] is None   # not stuck


@pytest.mark.asyncio
async def test_consolidate_mints_on_mint_flag_independent_of_belief_learning(monkeypatch):
    # 2.5b DECOUPLE: consolidation mints when mint_enabled, EVEN WITH reflection_learning_enabled OFF (the
    # competence axis — "learn what works" — runs without the identity-risk belief-strength axis).
    monkeypatch.setattr(config.settings, "reflection_consolidate_enabled", True)
    monkeypatch.setattr(config.settings, "procedures_enabled", True)
    monkeypatch.setattr(config.settings, "reflection_learning_enabled", False)   # belief-learning stays guarded
    pool = _Pool()
    _seed_consolidation_ready(pool)
    n = await refl.consolidate_validated_hunches(pool, "m", embedder=_Emb(), mint_enabled=True)
    assert n == 1 and len(pool.procedures) == 1                                   # minted despite belief-learning OFF
    # and mint_enabled=False → shadow (log only), no mint
    pool2 = _Pool()
    _seed_consolidation_ready(pool2)
    assert await refl.consolidate_validated_hunches(pool2, "m", embedder=_Emb(), mint_enabled=False) == 0
    assert pool2.procedures == []


def _seed_graduated(pool, pid=42, action="use project_grep on the local mount, not repo_search_code"):
    pool.rows[("m", "calibration", "repetitive thrashing")] = {
        "status": "integrated", "strength": 0.8, "evidence_count": 6, "last_reinforced": time.time(),
        "observation": "I keep thrashing on repo lookups", "reasoning": "r", "reasoning_embedding": "[0.0]",
        "consolidated_procedure_id": pid, "corrective_strategy": action}
    pool.procedures.append({"id": pid, "expected_outcome": action, "description": f"When thrashing — {action}"})
    hit = {"kind": "calibration", "subject": "repetitive thrashing", "observation": "I keep thrashing on repo lookups",
           "reasoning": "r", "status": "integrated", "strength": 0.8, "evidence_count": 6,
           "last_reinforced": time.time(), "consolidated_procedure_id": pid, "similarity": 0.9}
    return hit


@pytest.mark.asyncio
async def test_consolidated_steps_surface_the_graduated_procedure(monkeypatch):
    # 2.5b: a graduated hunch surfaces its DURABLE procedure's action as the authoritative step.
    monkeypatch.setattr(config.settings, "reflection_consolidate_enabled", True)
    pool = _Pool()
    hit = _seed_graduated(pool)

    async def fake_similar(pool_, owner, qvec, **k):
        return [hit]
    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    out = await refl.consolidated_steps_for_decision(pool, "m", "exploring the example repo", embedder=_Emb())
    assert out and out[0]["procedure_id"] == 42
    assert "project_grep" in out[0]["action"]
    # inert when the flag is off
    monkeypatch.setattr(config.settings, "reflection_consolidate_enabled", False)
    assert await refl.consolidated_steps_for_decision(pool, "m", "ctx", embedder=_Emb()) == []


@pytest.mark.asyncio
async def test_consolidated_steps_skip_a_retired_procedure(monkeypatch):
    # 2.5b (codex P2): a RETIRED/superseded procedure must NOT surface as authoritative guidance.
    monkeypatch.setattr(config.settings, "reflection_consolidate_enabled", True)
    pool = _Pool()
    hit = _seed_graduated(pool, pid=99)
    pool.procedures[-1]["status"] = "retired"             # the linked procedure was retired (abandon/supersede)

    async def fake_similar(pool_, owner, qvec, **k):
        return [hit]
    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)
    assert await refl.consolidated_steps_for_decision(pool, "m", "ctx", embedder=_Emb()) == []


@pytest.mark.asyncio
async def test_c2_surface_skips_consolidated_hunch_only_when_consolidate_on(monkeypatch):
    # 2.5b C2: Surface (and the other rungs) skip a GRADUATED hunch when consolidate is ON (its procedure
    # speaks); but when consolidate is OFF the proposition still fires — no silent gap.
    monkeypatch.setattr(config.settings, "reflection_surface_enabled", True)
    pool = _Pool()
    hit = _seed_graduated(pool)

    async def fake_similar(pool_, owner, qvec, **k):
        return [hit]
    monkeypatch.setattr(refl, "find_similar_self_observations", fake_similar)

    monkeypatch.setattr(config.settings, "reflection_consolidate_enabled", True)
    assert await refl.surface_for_decision(pool, "m", "ctx", embedder=_Emb()) == []   # C2: retired

    monkeypatch.setattr(config.settings, "reflection_consolidate_enabled", False)
    out = await refl.surface_for_decision(pool, "m", "ctx", embedder=_Emb())
    assert out and out[0]["subject"] == "repetitive thrashing"                        # not retired → fires


# ── anchored identity charter in the reflection prompt (facet 1) ─────────────────
# Reflection is the self-MODEL mutator; the charter frames the self-mutation against a FIXED identity
# so a bad run revises competence beliefs without rewriting who the agent is. Off by default → the
# reflect prompt is byte-identical.


class _CharterPool:
    """Minimal fake: fetch() returns preset charter rows and records the SQL + args it was called with."""

    def __init__(self, rows):
        self._rows = rows
        self.calls: list = []

    async def fetch(self, sql, *args):
        self.calls.append((sql, args))
        return self._rows


@pytest.mark.asyncio
async def test_charter_frame_off_when_opted_out_does_not_touch_db(monkeypatch):
    # graduated default-on 2026-10-10 → off is explicit opt-out (=0); it must still short-circuit the DB.
    monkeypatch.setenv("NMEM_IDENTITY_CHARTER_ENABLED", "0")
    pool = _CharterPool([{"label": "an autonomous agent"}])
    assert await refl._charter_frame(pool, "agent_a") == ""
    assert pool.calls == []


@pytest.mark.asyncio
async def test_charter_frame_on_by_default_when_env_unset(monkeypatch):
    # graduated default-on 2026-10-10: env UNSET → active (reads the DB and renders the frame).
    monkeypatch.delenv("NMEM_IDENTITY_CHARTER_ENABLED", raising=False)
    pool = _CharterPool([{"label": "an autonomous agent"}])
    text = await refl._charter_frame(pool, "agent_a")
    assert "- an autonomous agent" in text and pool.calls != []


@pytest.mark.asyncio
async def test_charter_frame_renders_anchored_rows_and_owner_scopes(monkeypatch):
    monkeypatch.setenv("NMEM_IDENTITY_CHARTER_ENABLED", "true")
    pool = _CharterPool([{"label": "an autonomous agent"}, {"label": "I value honesty"}])
    text = await refl._charter_frame(pool, "agent_a")
    assert "WHO I AM" in text
    assert "- an autonomous agent" in text and "- I value honesty" in text
    sql, args = pool.calls[0]
    assert "identity_charter" in sql and "is_identity_anchor" in sql
    assert "source_ids @>" in sql and "agent_a" in args[0]        # owner-scoped containment


@pytest.mark.asyncio
async def test_charter_frame_empty_when_no_rows(monkeypatch):
    monkeypatch.setenv("NMEM_IDENTITY_CHARTER_ENABLED", "1")
    assert await refl._charter_frame(_CharterPool([]), None) == ""


@pytest.mark.asyncio
async def test_reflect_prepends_charter_frame_to_prompt(monkeypatch):
    pool = _Pool()
    captured: dict = {}

    async def fake_digest(_pool, _owner, **kw):
        return {"episodes": [{"id": 1}, {"id": 2}, {"id": 3}], "calibration": {}, "surprises": []}

    async def fake_frame(_pool, _owner):
        return "WHO I AM (my charter):\n- an autonomous agent"

    async def fake_llm(_backends, _model, prompt, _timeout):
        captured["prompt"] = prompt
        return []

    monkeypatch.setattr(refl, "_gather_reasoning_digest", fake_digest)
    monkeypatch.setattr(refl, "_charter_frame", fake_frame)
    monkeypatch.setattr(refl, "_llm_reflect", fake_llm)
    await refl.reflect(pool, "agent_m", ["http://x/v1"], "gemma")
    assert captured["prompt"].startswith("WHO I AM (my charter):")
    assert "MY RECENT REASONING EPISODES" in captured["prompt"]   # the charter is PREPENDED, not replacing


@pytest.mark.asyncio
async def test_reflect_prompt_unchanged_when_charter_frame_empty(monkeypatch):
    pool = _Pool()
    captured: dict = {}

    async def fake_digest(_pool, _owner, **kw):
        return {"episodes": [{"id": 1}, {"id": 2}, {"id": 3}], "calibration": {}, "surprises": []}

    async def fake_frame(_pool, _owner):
        return ""                                                 # flag off / no charter

    async def fake_llm(_backends, _model, prompt, _timeout):
        captured["prompt"] = prompt
        return []

    monkeypatch.setattr(refl, "_gather_reasoning_digest", fake_digest)
    monkeypatch.setattr(refl, "_charter_frame", fake_frame)
    monkeypatch.setattr(refl, "_llm_reflect", fake_llm)
    await refl.reflect(pool, "agent_m", ["http://x/v1"], "gemma")
    assert captured["prompt"].startswith("MY RECENT REASONING EPISODES")   # byte-identical to pre-charter


class _BranchCharterPool:
    """Returns different rows for the owner-SCOPED charter query (has 'source_ids @>') vs UNSCOPED."""

    def __init__(self, scoped, unscoped):
        self._scoped, self._unscoped = scoped, unscoped
        self.calls: list = []

    async def fetch(self, sql, *args):
        self.calls.append(sql)
        return self._scoped if "source_ids @>" in sql else self._unscoped


@pytest.mark.asyncio
async def test_charter_frame_falls_back_to_unscoped_when_owner_scope_empty(monkeypatch):
    # Codex P2: reflection's owner (effective_owner → recall_agent_id) can differ from the charter's
    # seed-owner, blanking the scoped read. The frame must still render (broader beats none).
    monkeypatch.setenv("NMEM_IDENTITY_CHARTER_ENABLED", "true")
    pool = _BranchCharterPool(scoped=[], unscoped=[{"label": "an autonomous agent"}])
    text = await refl._charter_frame(pool, "mismatched_owner")
    assert "- an autonomous agent" in text
    assert any("source_ids @>" in s for s in pool.calls)         # tried scoped first
    assert any("source_ids @>" not in s for s in pool.calls)     # then fell back to unscoped


@pytest.mark.asyncio
async def test_charter_frame_hive_fallback_refuses_cross_agent_contamination(monkeypatch):
    # Codex P2 (round 2): a hive (>1 distinct charter owners) scoped miss must NOT reflect FROM another
    # agent's identity — the unscoped fallback is solo-only.
    monkeypatch.setenv("NMEM_IDENTITY_CHARTER_ENABLED", "true")
    pool = _BranchCharterPool(scoped=[], unscoped=[
        {"label": "agent A charter", "source_ids": [{"agent": "a"}]},
        {"label": "agent B charter", "source_ids": [{"agent": "b"}]},
    ])
    assert await refl._charter_frame(pool, "a") == ""             # two owners → no contamination
