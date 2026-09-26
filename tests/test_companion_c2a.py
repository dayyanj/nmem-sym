"""Companion C2a — the relate PRODUCE path (remember + return, produce side).

Covers, over in-memory fakes (no real DB): the `relate` speech act through the pipeline (substance,
addressing, warmth composer), the open-thread helpers (note/resolve_thread), the follow-up
projection (due threads → `relational_thread` concerns), and the `_maybe_mint_relate` producer
(a due-thread concern → a warm relate utterance). Delivery + reciprocation-discharge are C2b.
"""
import json
from types import SimpleNamespace

import pytest

from nmem_sym import config as cfg
from nmem_sym import pending, relationships as R
from nmem_sym.bridge import SymbolBridge
from nmem_sym.drives import DriveAccumulator, Intent

from tests.test_bridge import make_mock_graph


# ══════════════════════════════════════════════════════════════════════════════
# 1. Pure compose: template + warmth prompt
# ══════════════════════════════════════════════════════════════════════════════

def test_relate_in_speech_acts_not_coerced_to_tell():
    assert "relate" in pending.SPEECH_ACTS


def test_relate_template_is_substantive_about_the_thread():
    sub = {"thread_summary": "the interview tomorrow"}
    text = pending._template_utterance({"speech_act": "relate"}, sub)
    assert "interview tomorrow" in text           # a real hook, never an empty "hey"
    assert text.strip()


def test_relate_prompt_grounds_in_hook_and_forbids_dark_patterns():
    sub = {"thread_summary": "the interview tomorrow", "warmth": 0.8,
           "intimacy_level": 0.1, "persona": "a warm, dry-witted mentor"}
    p = pending._relate_prompt({"speech_act": "relate"}, "plain", sub, recipient_name="Alex")
    assert "interview tomorrow" in p              # grounded in the remembered thread
    assert "Alex" in p
    assert "a warm, dry-witted mentor" in p       # composed in the agent's ONE persona voice (§3)
    assert "do NOT invent shared history" in p    # honesty-about-AI invariant
    assert "guilt" in p and "urgency" in p        # dark-pattern floor
    assert "not close yet" in p                   # low closeness → low-pressure/no-over-share clause


def test_relate_prompt_deepens_disclosure_gate_with_closeness():
    close = {"thread_summary": "x", "intimacy_level": 0.8}   # established closeness
    far = {"thread_summary": "x", "intimacy_level": 0.05}    # barely acquainted
    assert "not close yet" not in pending._relate_prompt({}, "t", close)
    assert "not close yet" in pending._relate_prompt({}, "t", far)


def test_relate_prompt_without_persona_is_generic_companion():
    p = pending._relate_prompt({}, "t", {"thread_summary": "x"})   # no persona configured
    assert "established voice/character" not in p                  # no empty persona line
    assert "AI companion" in p


def test_warmth_band_moves_with_the_knob():
    assert pending._warmth_band(0.9) != pending._warmth_band(0.1)
    assert "gushing" in pending._warmth_band(0.9)   # ...but never "gushing" (clamped in-persona)


def test_clamp01_keeps_manner_in_band():
    assert pending._clamp01(9.0, 0.5) == 1.0
    assert pending._clamp01(-9.0, 0.5) == 0.0
    assert pending._clamp01(None, 0.55) == 0.55


# ══════════════════════════════════════════════════════════════════════════════
# 2. consider_utterance — the relate arm (substance + addressing)
# ══════════════════════════════════════════════════════════════════════════════

class _InsertPool:
    """Records the pending INSERT so we can assert on the stored row."""
    def __init__(self):
        self.rows = []
        self._id = 0

    async def execute(self, sql, *a):
        return None

    async def fetchval(self, sql, *a):
        self._id += 1
        self.rows.append(a)
        return self._id


@pytest.mark.asyncio
async def test_consider_utterance_relate_arm(monkeypatch):
    monkeypatch.setattr(cfg.settings, "pending_utterance_min_relevance", 0.5)  # would drop a low tell
    pool = _InsertPool()
    payload = {
        "source": "checking in", "action_type": "relate",
        "person_ref": "alice", "thread_id": "t_abc", "thread_summary": "the interview tomorrow",
        "warmth": 0.8, "candor": 0.5, "intimacy": 0.3, "intimacy_level": 0.2,
    }
    res = await pending.consider_utterance(pool, payload, emit=False, speech_act="relate",
                                           recipient_kind="human", expects="none")
    assert res is not None
    assert res["speech_act"] == "relate"
    assert res["addressee"] == "alice"            # addressed to the person, not an interest match
    assert res["recipient_kind"] == "human"
    assert res["relevance"] == 1.0                # a need — not interest-gated
    assert res["stored"] is True                  # NOT dropped by the relevance gate (tell-only)
    assert "interview tomorrow" in res["text"]
    # thread hook + manner rode into the stored substance (survives delivery-time recompose)
    assert res["substance"]["thread_id"] == "t_abc"
    assert res["substance"]["warmth"] == 0.8


# ══════════════════════════════════════════════════════════════════════════════
# 3. Relationship open-thread helpers (note / resolve)
# ══════════════════════════════════════════════════════════════════════════════

class RelPool:
    """Models symbol_relationships upsert/get/all + the symbol_pending_utterances insert & relate
    dedup, so the projection and producer can be exercised end to end."""

    def __init__(self):
        self.rels: list[dict] = []
        self.pending: list[dict] = []
        self._pid = 0

    async def execute(self, sql, *a):
        # Model the C3b unreciprocated-streak metadata ops so the REAL relationships.start/clear
        # helpers can be exercised end-to-end (not just monkeypatched).
        if "jsonb_set" in sql and "unreciprocated_since" in sql:          # set-if-absent
            row = self._find(a[0], a[1])
            if row is not None:
                meta = row["metadata"]
                meta = json.loads(meta) if isinstance(meta, str) else dict(meta or {})
                if "unreciprocated_since" not in meta:
                    meta["unreciprocated_since"] = float(a[2])
                    row["metadata"] = json.dumps(meta)
            return None
        if "metadata - 'unreciprocated_since'" in sql:                    # clear
            row = self._find(a[0], a[1])
            if row is not None:
                meta = row["metadata"]
                meta = json.loads(meta) if isinstance(meta, str) else dict(meta or {})
                meta.pop("unreciprocated_since", None)
                row["metadata"] = json.dumps(meta)
            return None
        if "jsonb_set" in sql and "brake_efficacy" in sql:                # outcome-grounded brake learning
            row = self._find(a[0], a[1])
            if row is not None:                                           # clamp(prev + delta, floor, cap)
                cur = row.get("affect")
                cur = json.loads(cur) if isinstance(cur, str) else dict(cur or {})
                prev = float(cur.get("brake_efficacy", 1.0))
                cur["brake_efficacy"] = max(float(a[3]), min(float(a[4]), prev + float(a[2])))
                row["affect"] = json.dumps(cur)
            return None
        if "affect = affect ||" in sql:                                   # attunement affect merge
            row = self._find(a[0], a[1])
            if row is not None:                                           # UPDATE-ONLY (no-op if absent)
                cur = row.get("affect")
                cur = json.loads(cur) if isinstance(cur, str) else dict(cur or {})
                cur.update(json.loads(a[2]))                              # instant reading
                if "ewma_arousal" in sql:                                 # phase-2 variant: advance baseline
                    alpha, ar, va = float(a[3]), float(a[4]), float(a[5])
                    long_alpha = float(a[6]) if len(a) > 6 else 0.0
                    pa, pv = cur.get("ewma_arousal"), cur.get("ewma_valence")
                    pl = cur.get("ewma_valence_long")
                    cur["ewma_valence_prev"] = va if pv is None else pv    # baseline EXCLUDING this reading
                    cur["ewma_arousal"] = ar if pa is None else alpha * ar + (1 - alpha) * pa
                    cur["ewma_valence"] = va if pv is None else alpha * va + (1 - alpha) * pv
                    cur["ewma_valence_long"] = va if pl is None else long_alpha * va + (1 - long_alpha) * pl
                    cur["samples"] = int(cur.get("samples", 0)) + 1
                row["affect"] = json.dumps(cur)
            return None
        if "DELETE FROM symbol_relationships" in sql and "person_ref = ANY" in sql:  # forget_person
            owner, ks = a[0], set(a[1] or [])
            self.rels = [r for r in self.rels
                         if not (r["owner_agent"] == owner and r["person_ref"] in ks)]
            return None
        return None

    def _find(self, owner, pref):
        for r in self.rels:
            if r["owner_agent"] == owner and r["person_ref"] == pref:
                return r
        return None

    async def fetchval(self, sql, *a):
        # T083: model note_thread's atomic array upsert (update element by id, else append) — one
        # statement, matched by its unique "open_threads = CASE" fragment (distinct from any other
        # open_threads write). Faithful to the real UPDATE ... RETURNING TRUE.
        if "UPDATE symbol_relationships" in sql and "open_threads = CASE" in sql:
            owner, pref, tid, entry_json = a[0], a[1], a[2], a[3]
            row = self._find(owner, pref)
            if row is None:
                return None
            threads = row.get("open_threads")
            threads = json.loads(threads) if isinstance(threads, str) else list(threads or [])
            entry = json.loads(entry_json)
            for i, t in enumerate(threads):
                if t.get("id") == tid:
                    threads[i] = entry
                    break
            else:
                threads.append(entry)
            row["open_threads"] = json.dumps(threads)
            return True
        # T083: model resolve_thread's atomic status set — only when the status actually changes
        # (RETURNING TRUE iff a row matched the EXISTS guard; None otherwise).
        if "UPDATE symbol_relationships" in sql and "jsonb_set(e, '{status}'" in sql:
            owner, key, tid, status = a[0], a[1], a[2], a[3]
            row = self._find(owner, key)
            if row is None:
                return None
            threads = row.get("open_threads")
            threads = json.loads(threads) if isinstance(threads, str) else list(threads or [])
            changed = False
            for t in threads:
                if t.get("id") == tid and t.get("status") != status:
                    t["status"] = status
                    changed = True
            if changed:
                row["open_threads"] = json.dumps(threads)
            return True if changed else None
        if "ON CONFLICT (owner_agent, person_ref)" in sql:
            (owner, pref, lca, lra, cad, rec, threads, inti, cost, cost_at, temper, meta) = a
            existing = self._find(owner, pref)
            if existing is None:
                self.rels.append({
                    "owner_agent": owner, "person_ref": pref, "last_contact_at": lca,
                    "last_reciprocated_at": lra, "contact_cadence": cad or 0.0,
                    "reciprocation_ewma": rec or 0.0, "open_threads": threads or "[]",
                    "intimacy_level": inti or 0.0, "contact_cost": cost or 0.0,
                    "contact_cost_at": cost_at, "temperament": temper or "{}",
                    "created_at": 1, "updated_at": 1, "metadata": meta or "{}"})
                return True
            # faithful COALESCE update: a non-None arg overwrites; None leaves unchanged. temperament
            # ($10) is created-once (absent from the real DO UPDATE SET), so it is NOT updated here.
            for val, key in ((lca, "last_contact_at"), (lra, "last_reciprocated_at"),
                             (cad, "contact_cadence"), (rec, "reciprocation_ewma"),
                             (threads, "open_threads"), (inti, "intimacy_level"),
                             (cost, "contact_cost"), (cost_at, "contact_cost_at"),
                             (meta, "metadata")):
                if val is not None:
                    existing[key] = val
            return False
        if "INSERT INTO symbol_pending_utterances" in sql:
            self._pid += 1
            self.pending.append({"id": self._pid, "speech_act": a[12], "addressee": a[10],
                                 "text": a[8], "substance": a[15], "status": "pending"})
            return self._pid
        if "SELECT 1 FROM symbol_pending_utterances" in sql and "speech_act='relate'" in sql:
            tid = a[0]
            for row in self.pending:
                if row["speech_act"] == "relate" and row["status"] in ("pending", "delivered"):
                    if json.loads(row["substance"]).get("thread_id") == tid:
                        return 1
            return None
        return None

    async def fetchrow(self, sql, *a):
        return self._find(a[0], a[1])

    async def fetch(self, sql, *a):
        return [r for r in self.rels if r["owner_agent"] == a[0]]


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(cfg.settings, "companion_mode", True)
    monkeypatch.setattr(cfg.settings, "companion_outreach_enabled", True)
    monkeypatch.setattr(R, "_table_ready", False)


@pytest.mark.asyncio
async def test_note_thread_creates_relationship_and_thread(on):
    pool = RelPool()
    tid = await R.note_thread(pool, owner_agent="", person_ref="alice",
                              summary="the interview tomorrow", salience=0.7)
    assert tid and tid.startswith("t_")
    rel = await R.get_relationship(pool, owner_agent="", person_ref="alice")
    assert rel is not None
    assert len(rel.open_threads) == 1
    assert rel.open_threads[0]["summary"] == "the interview tomorrow"
    assert rel.open_threads[0]["status"] == "open"
    assert rel.temperament.get("preset")             # relationship born with a temperament snapshot


@pytest.mark.asyncio
async def test_note_thread_is_idempotent_per_summary(on):
    pool = RelPool()
    t1 = await R.note_thread(pool, owner_agent="", person_ref="a", summary="the move", salience=0.4)
    t2 = await R.note_thread(pool, owner_agent="", person_ref="a", summary="the move", salience=0.9)
    assert t1 == t2                                  # stable id → refresh, not duplicate
    rel = await R.get_relationship(pool, owner_agent="", person_ref="a")
    assert len(rel.open_threads) == 1
    assert rel.open_threads[0]["salience"] == 0.9    # refreshed


@pytest.mark.asyncio
async def test_resolve_thread_marks_addressed(on):
    pool = RelPool()
    tid = await R.note_thread(pool, owner_agent="", person_ref="a", summary="the move")
    assert await R.resolve_thread(pool, owner_agent="", person_ref="a", thread_id=tid) is True
    rel = await R.get_relationship(pool, owner_agent="", person_ref="a")
    assert rel.open_threads[0]["status"] == "addressed"
    # idempotent: already addressed → no further change
    assert await R.resolve_thread(pool, owner_agent="", person_ref="a", thread_id=tid) is False


@pytest.mark.asyncio
async def test_note_thread_is_failsoft_on_bad_inputs(on):
    """A bad salience/due_at must not raise into the host nor silently lose the whole write
    (a non-JSON due_at like a datetime would otherwise break json.dumps in the upsert)."""
    import datetime as _dt
    pool = RelPool()
    tid = await R.note_thread(pool, owner_agent="", person_ref="a", summary="the move",
                              salience=None, due_at=_dt.datetime(2026, 1, 1))
    assert tid is not None                           # the write still lands
    rel = await R.get_relationship(pool, owner_agent="", person_ref="a")
    assert rel.open_threads[0]["salience"] == 0.5    # coerced to the default
    assert rel.open_threads[0]["due_at"] is None      # unparseable → None (treated as due-now)


@pytest.mark.asyncio
async def test_thread_helpers_noop_when_companion_off(monkeypatch):
    monkeypatch.setattr(cfg.settings, "companion_mode", False)
    monkeypatch.setattr(R, "_table_ready", False)
    pool = RelPool()
    assert await R.note_thread(pool, owner_agent="", person_ref="a", summary="x") is None
    assert await R.resolve_thread(pool, owner_agent="", person_ref="a", thread_id="t") is False


# ══════════════════════════════════════════════════════════════════════════════
# 4. The follow-up projection (due threads → relational_thread concerns)
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
def bridge_on(monkeypatch, on):
    monkeypatch.setattr(cfg.settings, "concerns_enabled", True)
    monkeypatch.setattr(cfg.settings, "drives_relief_engine", True)
    # Pin the owner so note_thread (below, owner_agent="") and the projection's effective_owner()
    # agree — recall_agent_id can leak a non-empty value from another test on the shared singleton.
    monkeypatch.setattr(cfg.settings, "recall_agent_id", "", raising=False)
    b = SymbolBridge(make_mock_graph())
    b._agent_id = ""
    b._drives = DriveAccumulator()
    pool = RelPool()
    b._graph = SimpleNamespace(pool=pool, _embedder=None, vllm_backends=None, vllm_model=None)
    assert b.effective_owner() == ""
    return b, pool


def _social_thread_concerns(b):
    return [c for c in b._drives.concerns.all()
            if c.drive == "social" and c.target_kind == "relational_thread"]


@pytest.mark.asyncio
async def test_projection_mints_concern_for_due_thread(bridge_on):
    b, pool = bridge_on
    tid = await R.note_thread(pool, owner_agent="", person_ref="alice",
                              summary="the interview", salience=0.7)   # due_at None → due now
    await b._refresh_relational_threads()
    cons = _social_thread_concerns(b)
    assert len(cons) == 1
    assert cons[0].target_ref == {"thread_id": tid, "person_ref": "alice"}
    assert cons[0].pressure == pytest.approx(0.7)     # once due, pressure == salience (binary due-gate)
    assert cons[0].resolve_on_action is False         # sending won't relieve it (non-instrumentality)


@pytest.mark.asyncio
async def test_projection_skips_not_yet_due_thread(bridge_on):
    b, pool = bridge_on
    await R.note_thread(pool, owner_agent="", person_ref="alice",
                        summary="the interview", salience=0.7, due_at=9_999_999_999.0)  # far future
    await b._refresh_relational_threads()
    assert _social_thread_concerns(b) == []           # not due yet → no pressure (don't nag early)


@pytest.mark.asyncio
async def test_projection_resolves_addressed_thread(bridge_on):
    b, pool = bridge_on
    tid = await R.note_thread(pool, owner_agent="", person_ref="alice", summary="the interview")
    await b._refresh_relational_threads()
    assert len(_social_thread_concerns(b)) == 1
    await R.resolve_thread(pool, owner_agent="", person_ref="alice", thread_id=tid)
    await b._refresh_relational_threads()
    assert _social_thread_concerns(b) == []           # thread closed → concern resolved


# ══════════════════════════════════════════════════════════════════════════════
# 5. The producer (_maybe_mint_relate)
# ══════════════════════════════════════════════════════════════════════════════

def _thread_intent(thread_id="t_1", person_ref="alice", summary="the interview", pressure=0.9):
    # Mirror the arbiter: the fired target carries the concern's OWN pressure (≈ salience), while the
    # Intent's pressure is the aggregate winner total; here they match, but the C3 worth gate reads
    # the target pressure, so tests set it via `pressure`.
    return Intent(drive_name="social", action="socialize", pressure=pressure,
                  context={"target": {"kind": "relational_thread",
                                      "ref": {"thread_id": thread_id, "person_ref": person_ref},
                                      "pressure": pressure,
                                      "activation": summary, "description": summary}})


@pytest.mark.asyncio
async def test_maybe_mint_relate_mints_for_due_thread_concern(bridge_on):
    b, pool = bridge_on
    await R.note_thread(pool, owner_agent="", person_ref="alice", summary="the interview")
    await b._maybe_mint_relate(_thread_intent(summary="the interview"))
    relates = [r for r in pool.pending if r["speech_act"] == "relate"]
    assert len(relates) == 1
    assert relates[0]["addressee"] == "alice"
    sub = json.loads(relates[0]["substance"])
    assert sub["thread_id"] == "t_1" and sub["person_ref"] == "alice"
    assert "interview" in relates[0]["text"]


@pytest.mark.asyncio
async def test_maybe_mint_relate_noop_when_outreach_off(bridge_on, monkeypatch):
    b, pool = bridge_on
    monkeypatch.setattr(cfg.settings, "companion_outreach_enabled", False)
    await b._maybe_mint_relate(_thread_intent())
    assert [r for r in pool.pending if r["speech_act"] == "relate"] == []


@pytest.mark.asyncio
async def test_maybe_mint_relate_noop_for_diffuse_firing(bridge_on):
    b, pool = bridge_on
    diffuse = Intent(drive_name="social", action="socialize", pressure=0.9, context={})
    await b._maybe_mint_relate(diffuse)               # no thread target → substance-over-pinging
    assert [r for r in pool.pending if r["speech_act"] == "relate"] == []


@pytest.mark.asyncio
async def test_maybe_mint_relate_dedups_open_relate(bridge_on):
    b, pool = bridge_on
    await R.note_thread(pool, owner_agent="", person_ref="alice", summary="the interview")
    await b._maybe_mint_relate(_thread_intent())
    await b._maybe_mint_relate(_thread_intent())      # same thread, already outstanding
    assert len([r for r in pool.pending if r["speech_act"] == "relate"]) == 1
