"""Pending utterances — the "worth saying" consumer (Stage ②).

Proves the consumer from docs/design/desire-to-communicate.md: an `outcome.surprising`
payload becomes a rendered candidate utterance, gated on relevance, and stored in
`symbol_pending_utterances`. Includes an end-to-end check that a payload produced by the
real surprise generator (surprise.appraise_outcome) is consumed and stored.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym import pending, recipients
from nmem_sym.pending import render_utterance, consider_utterance
from nmem_sym.recipients import Recipient
from nmem_sym.surprise import appraise_outcome


@pytest.fixture(autouse=True)
def _clean_recipients():
    """Each test starts with an empty registry (best_match → permissive fallback) unless it
    registers its own recipient."""
    recipients.clear_recipients()
    yield
    recipients.clear_recipients()


# ── stateful fake pool ───────────────────────────────────────────

class FakePool:
    """Records inserted utterance rows so we can assert on them."""

    def __init__(self):
        self.rows: list[tuple] = []
        self._id = 0

    async def execute(self, sql, *args):
        pass  # CREATE TABLE IF NOT EXISTS — no-op

    async def fetchval(self, sql, *args):
        self._id += 1
        self.rows.append(args)     # the INSERT column values, in order
        return self._id


class SurpriseFakePool:
    """Minimal pool for surprise.appraise_outcome (holds the expectation row)."""

    def __init__(self):
        self.exp: dict[tuple[str, str], dict] = {}

    async def fetchrow(self, sql, *args):
        if "symbol_outcome_expectations" in sql and "SELECT" in sql:
            row = self.exp.get((args[0], args[1]))
            return dict(row) if row else None
        return None

    async def execute(self, sql, *args):
        if "INSERT INTO symbol_outcome_expectations" in sql:
            self.exp[(args[0], args[1])] = {
                "n": 1, "pred_ewma": args[2], "surprise_ewma": 0.0}
        elif "UPDATE symbol_outcome_expectations" in sql:
            row = self.exp.get((args[0], args[1]))
            if row:
                row["n"] += 1
                row["pred_ewma"] = args[2]
                row["surprise_ewma"] = args[3]


@pytest.fixture
def relevance_default(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "pending_utterance_min_relevance", 0.0)


def _payload(**over):
    p = {"source": "drive:competence", "action_type": "recall", "valence": "negative",
         "predicted": 0.9, "actual": 0.0, "delta": -0.9, "magnitude": 0.9,
         "proposal_id": "pX"}
    p.update(over)
    return p


# ── rendering (template) ─────────────────────────────────────────

@pytest.mark.asyncio
async def test_render_negative_names_drive_and_gap():
    text = await render_utterance(_payload(valence="negative"))
    assert "Heads-up" in text
    assert "recall" in text and "drive:competence" in text
    assert "Worse than usual" in text


@pytest.mark.asyncio
async def test_render_positive():
    text = await render_utterance(_payload(valence="positive", actual=0.95, predicted=0.2,
                                           delta=0.75))
    assert "better than I expected" in text
    assert "recall" in text


@pytest.mark.asyncio
async def test_render_neutral_fallback():
    text = await render_utterance(_payload(valence=""))
    assert "Noticed something" in text


# ── LLM phrasing (R1) ────────────────────────────────────────────

@pytest.mark.asyncio
async def test_llm_phrasing_used_when_enabled(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "pending_utterance_llm_phrasing", True)
    async def fake(payload, template, backends, model, substance=None, **kw):
        return "Huh — my recall just tanked, way below what I'm used to."
    monkeypatch.setattr(pending, "_llm_phrase", fake)
    text = await render_utterance(_payload(), llm=(["http://b"], "m"))
    assert text == "Huh — my recall just tanked, way below what I'm used to."


@pytest.mark.asyncio
async def test_llm_failure_falls_back_to_template(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "pending_utterance_llm_phrasing", True)
    async def fake(payload, template, backends, model, substance=None, **kw):
        return None                                # LLM errored / empty
    monkeypatch.setattr(pending, "_llm_phrase", fake)
    text = await render_utterance(_payload(valence="negative"), llm=(["http://b"], "m"))
    assert "Heads-up" in text                      # template fallback


@pytest.mark.asyncio
async def test_llm_off_uses_template(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "pending_utterance_llm_phrasing", False)
    called = []
    async def fake(*a, **k):
        called.append(1); return "should not be used"
    monkeypatch.setattr(pending, "_llm_phrase", fake)
    text = await render_utterance(_payload(valence="negative"), llm=(["http://b"], "m"))
    assert "Heads-up" in text
    assert called == []                            # LLM not called when flag off


@pytest.mark.asyncio
async def test_llm_empty_backends_uses_template(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "pending_utterance_llm_phrasing", True)
    text = await render_utterance(_payload(valence="negative"), llm=([], "m"))
    assert "Heads-up" in text                      # no backends → template


def test_sanitize_utterance_first_line_unquote_cap():
    from nmem_sym.pending import _sanitize_utterance
    assert _sanitize_utterance('"Huh, recall tanked."\nreasoning: ...') == "Huh, recall tanked."
    assert _sanitize_utterance("\n\n  Line one  \n line two") == "Line one"
    assert _sanitize_utterance("") == ""
    assert len(_sanitize_utterance("a" * 500)) == 300


@pytest.mark.asyncio
async def test_llm_output_is_sanitized_before_use(monkeypatch):
    # Exercises _llm_phrase → semaphore → _llm_post (faked) → _sanitize: a multi-line,
    # quoted model response becomes a single clean spoken line.
    monkeypatch.setattr(sym_config.settings, "pending_utterance_llm_phrasing", True)
    async def fake_post(payload, template, backends, model, substance=None, **kw):
        return '"Huh — my recall just tanked."\nHere is my reasoning: blah blah.'
    monkeypatch.setattr(pending, "_llm_post", fake_post)
    text = await render_utterance(_payload(), llm=(["http://b"], "m"))
    assert text == "Huh — my recall just tanked."


# ── mint_moltbook_reply (T124 reply half) ────────────────────────

@pytest.mark.asyncio
async def test_mint_moltbook_reply_shape():
    import json
    from nmem_sym.pending import mint_moltbook_reply
    pool = FakePool()
    uid = await mint_moltbook_reply(pool, peer_name="Scout42", text="Good point.", post_id="p9")
    assert uid == 1 and len(pool.rows) == 1
    text, addressee, substance = pool.rows[0]      # INSERT $1,$2,$3 (rest are SQL literals)
    assert text == "Good point."
    assert addressee == "moltbook:scout42"         # case-folded handle key
    sub = json.loads(substance)
    assert sub == {"moltbook_peer": "Scout42", "moltbook_post_id": "p9"}


@pytest.mark.asyncio
async def test_mint_moltbook_reply_broadcast_and_guards():
    import json
    from nmem_sym.pending import mint_moltbook_reply
    pool = FakePool()
    # broadcast (no post_id) → row with moltbook_broadcast in substance
    uid = await mint_moltbook_reply(pool, peer_name="", text="hello feed", broadcast=True,
                                    submolt="ai-agents")
    assert uid == 1
    sub = json.loads(pool.rows[0][2])
    assert sub["moltbook_broadcast"] is True and sub["moltbook_submolt"] == "ai-agents"
    # guards: empty text, and no target (no post_id + not broadcast) → None, nothing written
    assert await mint_moltbook_reply(pool, peer_name="x", text="  ", post_id="p1") is None
    assert await mint_moltbook_reply(pool, peer_name="x", text="hi") is None
    assert len(pool.rows) == 1


# ── find_delivered_moltbook_reply (T124 reciprocation return-loop) ─────────

@pytest.mark.asyncio
async def test_find_delivered_moltbook_reply_matches_post_and_peer():
    # PEER match (codex): a response from Scout42 finds OUR reply to Scout42, never our reply to Bob
    # on the same post. A fake that models the WHERE post + peer filter the query encodes.
    import json

    from nmem_sym import pending
    from nmem_sym.pending import find_delivered_moltbook_reply
    pending._table_ready = True

    class _Pool:
        # a padded stored handle (" Scout42 ") must still match — mirrors lower(trim(stored)) (codex P3)
        delivered = [(7, "p9", " Scout42 "), (8, "p9", "bob")]   # two of our replies on ONE post
        async def execute(self, sql, *a):
            return None
        async def fetchrow(self, sql, *a):
            assert "action_type = 'moltbook_reply'" in sql and "status = 'delivered'" in sql
            assert "trim(" in sql                              # both sides normalized
            post, peer_lc, _iref = a[0], a[1], a[2]
            for rid, p, pl in self.delivered:
                if p == post and (peer_lc == "" or pl.strip().lower() == peer_lc):
                    return {"id": rid,
                            "substance": json.dumps({"moltbook_peer": pl, "moltbook_post_id": p})}
            return None

    pool = _Pool()
    assert (await find_delivered_moltbook_reply(pool, post_id="p9", peer_name="Scout42"))["id"] == 7
    assert (await find_delivered_moltbook_reply(pool, post_id="p9", peer_name="bob"))["id"] == 8
    # a peer we never replied to on this post → None (a cold contact)
    assert await find_delivered_moltbook_reply(pool, post_id="p9", peer_name="stranger") is None
    # empty post_id → None (no query attempted)
    assert await find_delivered_moltbook_reply(pool, post_id="") is None


@pytest.mark.asyncio
async def test_find_delivered_moltbook_reply_passes_interaction_ref_for_idempotency():
    # The interaction_ref threads into the query (the NOT EXISTS de-dupe against substance.response_ref);
    # verify it reaches the SQL so a replayed interaction can be excluded server-side.
    from nmem_sym import pending
    from nmem_sym.pending import find_delivered_moltbook_reply
    pending._table_ready = True
    seen = {}

    class _Pool:
        async def execute(self, sql, *a):
            return None
        async def fetchrow(self, sql, *a):
            seen["args"] = a
            assert "response_ref" in sql                 # idempotency guard is in the query
            return None

    await find_delivered_moltbook_reply(pool := _Pool(), post_id="p1", peer_name="X",
                                        interaction_ref="c42")
    assert seen["args"] == ("p1", "x", "c42")            # post, case-folded peer, interaction_ref


@pytest.mark.asyncio
async def test_mark_moltbook_reply_response_stamps_ref():
    from nmem_sym import pending
    from nmem_sym.pending import mark_moltbook_reply_response
    calls = []

    class _Pool:
        async def execute(self, sql, *a):
            calls.append((sql, a))

    await mark_moltbook_reply_response(_Pool(), 7, "c42")
    assert calls and "response_ref" in calls[0][0] and calls[0][1] == (7, "c42")
    # empty ref → no write (nothing to de-dupe on)
    calls.clear()
    await mark_moltbook_reply_response(_Pool(), 7, "")
    assert calls == []


# ── consider_utterance (store) ───────────────────────────────────

@pytest.mark.asyncio
async def test_consider_stores_pending_row(relevance_default):
    # Empty registry (autouse) → permissive fallback: relevance 1.0, no addressee.
    pool = FakePool()
    r = await consider_utterance(pool, _payload())
    assert r["stored"] is True
    assert r["id"] == 1
    assert r["valence"] == "negative"
    assert "Heads-up" in r["text"]
    assert r["addressee"] == ""            # no recipient registered
    assert len(pool.rows) == 1
    # column order: source, action_type, valence, predicted, actual, delta, magnitude,
    #               proposal_id, text, relevance, addressee
    args = pool.rows[0]
    assert args[0] == "drive:competence"
    assert args[1] == "recall"
    assert args[2] == "negative"
    assert args[7] == "pX"                 # proposal_id provenance carried through
    assert args[9] == pytest.approx(1.0)   # relevance (permissive fallback)
    assert args[10] == ""                  # addressee


@pytest.mark.asyncio
async def test_below_min_relevance_is_dropped_not_stored(monkeypatch):
    # Gate above the permissive fallback 1.0 → nothing worth saying → not written.
    monkeypatch.setattr(sym_config.settings, "pending_utterance_min_relevance", 1.5)
    pool = FakePool()
    r = await consider_utterance(pool, _payload())
    assert r["stored"] is False
    assert r["id"] is None
    assert pool.rows == []                 # dropped, not recorded


@pytest.mark.asyncio
async def test_irrelevant_to_recipient_is_dropped(monkeypatch):
    # A real recipient who cares about nothing in this surprise → relevance 0 → dropped.
    monkeypatch.setattr(sym_config.settings, "pending_utterance_min_relevance", 0.5)
    recipients.register_recipient(Recipient(id="dj", interests=["marketing", "sales"]))
    pool = FakePool()
    r = await consider_utterance(pool, _payload())   # about recall/competence — no overlap
    assert r["stored"] is False
    assert pool.rows == []


@pytest.mark.asyncio
async def test_relevant_to_recipient_is_addressed(monkeypatch):
    # A recipient who cares about recall → relevance clears the gate → stored, addressed.
    monkeypatch.setattr(sym_config.settings, "pending_utterance_min_relevance", 0.5)
    recipients.register_recipient(Recipient(id="dj", interests=["recall", "memory"]))
    pool = FakePool()
    r = await consider_utterance(pool, _payload(action_type="recall"))
    assert r["stored"] is True
    assert r["addressee"] == "dj"
    assert r["relevance"] >= 0.5
    assert pool.rows[0][10] == "dj"        # addressee column persisted


@pytest.mark.asyncio
async def test_insert_failure_returns_none(relevance_default):
    class BadPool(FakePool):
        async def fetchval(self, sql, *args):
            raise RuntimeError("db down")
    r = await consider_utterance(BadPool(), _payload())
    assert r is None


# ── Part II: communicative-intent dimensions + substance hydration ───

class HydratePool(FakePool):
    """FakePool that also answers the `hydrate_substance` episode lookup (fetchrow)."""

    def __init__(self, episode: dict | None = None):
        super().__init__()
        self._episode = episode

    async def fetchrow(self, sql, *args):
        if "symbol_episodes" in sql:
            return self._episode
        return None


@pytest.mark.asyncio
async def test_speech_act_defaults_tell_human_none(relevance_default):
    pool = FakePool()
    r = await consider_utterance(pool, _payload())
    assert r["speech_act"] == "tell"
    assert r["recipient_kind"] == "human"
    assert r["expects"] == "none"
    # persisted columns (appended after trigger_embedding): speech_act, recipient_kind,
    # expects, substance-json.
    args = pool.rows[0]
    assert args[12] == "tell"
    assert args[13] == "human"
    assert args[14] == "none"
    assert args[15] == "{}"                 # empty substance (FakePool has no episode)


@pytest.mark.asyncio
async def test_explicit_speech_act_is_stored(relevance_default):
    # speech_act + expects persist verbatim; recipient_kind for an ASK is RESOLVED (§6A) — here a
    # peer that can_answer the subject ("recall") → the stored kind is 'peer'.
    recipients.register_recipient(Recipient(id="p", kind="peer", can_answer=["recall"]))
    pool = FakePool()
    r = await consider_utterance(pool, _payload(), speech_act="ask",
                                 recipient_kind="peer", expects="answer")
    assert r["speech_act"] == "ask"
    assert r["recipient_kind"] == "peer"
    assert r["expects"] == "answer"
    args = pool.rows[0]
    assert (args[12], args[13], args[14]) == ("ask", "peer", "answer")


@pytest.mark.asyncio
async def test_invalid_dimensions_coerced_to_defaults(relevance_default):
    pool = FakePool()
    r = await consider_utterance(pool, _payload(), speech_act="shout",
                                 recipient_kind="alien", expects="everything")
    assert (r["speech_act"], r["recipient_kind"], r["expects"]) == ("tell", "human", "none")


@pytest.mark.asyncio
async def test_hydrate_substance_from_episode(relevance_default):
    episode = {"status": "failure", "goal_id": 42, "predicted_outcome": "clean verify",
               "actual_outcome": "three edges contradicted", "lessons": "check schema first",
               "attempted_strategy": "", "error_text": None, "outcome_status": "blocked"}
    pool = HydratePool(episode)
    r = await consider_utterance(pool, _payload(proposal_id="pReal"))
    # Only non-empty descriptive fields are carried; empties/None are dropped.
    assert r["substance"]["actual_outcome"] == "three edges contradicted"
    assert r["substance"]["goal_id"] == 42
    assert r["substance"]["outcome_status"] == "blocked"
    assert "attempted_strategy" not in r["substance"]   # empty dropped
    assert "error_text" not in r["substance"]           # None dropped
    # substance persisted as JSON in the last INSERT arg
    import json as _json
    assert _json.loads(pool.rows[0][15])["actual_outcome"] == "three edges contradicted"


@pytest.mark.asyncio
async def test_template_grounds_in_substance():
    # 2a: even the no-LLM template appends what actually happened when substance is present.
    text = await render_utterance(_payload(valence="negative"),
                                  substance={"actual_outcome": "three edges contradicted"})
    assert "Heads-up" in text                        # telemetry base kept
    assert "Specifically: three edges contradicted" in text   # grounded clause appended


@pytest.mark.asyncio
async def test_template_unchanged_without_substance():
    text = await render_utterance(_payload(valence="negative"))
    assert "Specifically:" not in text               # no substance → no grounding clause


def test_phrasing_prompt_includes_substance_facts():
    from nmem_sym.pending import _phrasing_prompt
    prompt = _phrasing_prompt(_payload(), "a plain version",
                              {"actual_outcome": "3 edges contradicted", "lessons": "check schema",
                               "error_text": None, "attempted_strategy": ""})
    assert "what actually happened: 3 edges contradicted" in prompt
    assert "the lesson: check schema" in prompt
    assert "attempted_strategy" not in prompt         # empty dropped
    # Substance-forward, machinery-HIDDEN instruction (the conversant-voice rewrite: convey what matters
    # to the person, never the drive/goal/metric names).
    assert "why it might matter to them" in prompt
    assert "NEVER mention your internal drives" in prompt


def test_phrasing_prompt_falls_back_without_substance():
    from nmem_sym.pending import _phrasing_prompt
    prompt = _phrasing_prompt(_payload(), "a plain version", None)
    # No substance → a natural, non-telemetry line (not the old "rephrase the raw template").
    assert "nothing concrete to report" in prompt
    assert "One natural sentence:" in prompt


@pytest.mark.asyncio
async def test_composed_text_grounded_end_to_end(relevance_default):
    # Substance hydrated from the episode flows into the stored text (LLM off → template path).
    episode = {"status": "failure", "actual_outcome": "graph verify hit 3 bad edges",
               "goal_id": None, "predicted_outcome": "", "lessons": "",
               "attempted_strategy": "", "error_text": None, "outcome_status": ""}
    pool = HydratePool(episode)
    r = await consider_utterance(pool, _payload(proposal_id="pReal"))
    assert "graph verify hit 3 bad edges" in r["text"]     # message conveys real content
    assert pool.rows[0][8] == r["text"]                     # stored text column matches


@pytest.mark.asyncio
async def test_hydrate_substance_clips_unbounded_fields(relevance_default):
    from nmem_sym.pending import _MAX_SUBSTANCE_FIELD_CHARS
    big = "x" * 5000                       # e.g. a stack-trace error_text
    episode = {"status": "error", "error_text": big, "actual_outcome": big,
               "goal_id": 7, "predicted_outcome": "", "lessons": "",
               "attempted_strategy": "", "outcome_status": ""}
    pool = HydratePool(episode)
    r = await consider_utterance(pool, _payload(proposal_id="pBig"))
    assert len(r["substance"]["error_text"]) == _MAX_SUBSTANCE_FIELD_CHARS
    assert len(r["substance"]["actual_outcome"]) == _MAX_SUBSTANCE_FIELD_CHARS
    assert r["substance"]["goal_id"] == 7   # non-str untouched


@pytest.mark.asyncio
async def test_hydrate_substance_absent_when_no_proposal_id(relevance_default):
    pool = HydratePool({"status": "success", "actual_outcome": "x"})
    r = await consider_utterance(pool, _payload(proposal_id=""))
    assert r["substance"] == {}          # no proposal_id → no lookup


@pytest.mark.asyncio
async def test_hydrate_substance_absent_when_episode_missing(relevance_default):
    pool = HydratePool(None)             # lookup returns no row
    r = await consider_utterance(pool, _payload(proposal_id="pMissing"))
    assert r["substance"] == {}


# ── end-to-end: real surprise payload → stored utterance ─────────

@pytest.mark.asyncio
async def test_real_surprise_payload_becomes_stored_utterance(monkeypatch, relevance_default):
    """Drive the actual generator to emit a surprise, then feed that exact payload to the
    consumer — proving the producer→consumer contract on real event data."""
    monkeypatch.setattr(sym_config.settings, "outcome_surprise_enabled", True)
    monkeypatch.setattr(sym_config.settings, "outcome_surprise_min_samples", 3)
    monkeypatch.setattr(sym_config.settings, "outcome_surprise_floor", 0.15)
    monkeypatch.setattr(sym_config.settings, "outcome_surprise_z", 2.0)
    monkeypatch.setattr(sym_config.settings, "outcome_surprise_alpha", 0.3)

    src, act = "drive:coherence", "verify"
    spool = SurpriseFakePool()
    # Build a settled expectation around 0.9, then a letdown that fires surprise.
    for _ in range(5):
        await appraise_outcome(spool, source=src, action_type=act, actual_strength=0.9,
                               emit=False)
    fired = await appraise_outcome(spool, source=src, action_type=act, actual_strength=0.0,
                                   emit=False)
    assert fired["surprising"] is True

    # The generator's emit payload (surprise.py) has exactly these keys:
    payload = {"source": src, "action_type": act, "proposal_id": "p-real",
               "predicted": fired["predicted"], "actual": fired["actual"],
               "delta": fired["signed"], "magnitude": fired["magnitude"],
               "valence": fired["valence"]}

    upool = FakePool()
    r = await consider_utterance(upool, payload)
    assert r["stored"] is True
    assert r["valence"] == "negative"
    assert "verify" in r["text"] and "drive:coherence" in r["text"]
    assert len(upool.rows) == 1


# ── Slice 3a (ASK-human): compose a real question, store the plan ─────────

def _ask_payload(**over):
    p = {"source": "how the billing cutover handles refunds", "action_type": "ask",
         "gap": "how the billing cutover handles refunds", "curiosity_signal_id": 71,
         "speech_act": "ask"}
    p.update(over)
    return p


@pytest.mark.asyncio
async def test_ask_template_is_a_question_about_the_gap():
    """An ASK renders a question about the gap, not a surprise report."""
    text = await render_utterance(_ask_payload())
    assert "how the billing cutover handles refunds" in text
    assert "?" in text
    assert "Δ" not in text and "versus" not in text   # not the TELL telemetry shape


@pytest.mark.asyncio
async def test_ask_substance_from_gap_not_episode():
    """ASK grounds from the gap substance (not proposal_id → episode)."""
    text = await render_utterance(
        _ask_payload(gap=""), substance={"gap": "which retry policy the ingest queue uses"})
    assert "which retry policy the ingest queue uses" in text


def test_ask_prompt_seeks_an_answer():
    from nmem_sym.pending import _phrasing_prompt
    prompt = _phrasing_prompt(_ask_payload(), "a plain version",
                              {"gap": "how the billing cutover handles refunds"})
    assert "ASK" in prompt
    assert "how the billing cutover handles refunds" in prompt
    assert "Ask it naturally" in prompt
    assert "surprised you" not in prompt        # not the TELL prompt


def test_tell_composer_unaffected_by_ask_branch():
    """Regression guard: a TELL payload never routes through the ASK template/prompt."""
    from nmem_sym.pending import _template_utterance, _phrasing_prompt
    assert "?" not in _template_utterance(_payload(valence="negative"))
    assert "ASK" not in _phrasing_prompt(_payload(), "plain", None)


@pytest.mark.asyncio
async def test_consider_ask_stores_signal_id_in_substance(relevance_default):
    """The originating curiosity_signal_id rides the ASK substance — the slice-3b provenance."""
    pool = FakePool()
    r = await consider_utterance(pool, _ask_payload(), speech_act="ask",
                                 recipient_kind="human", expects="answer")
    assert r["stored"] is True
    assert r["speech_act"] == "ask" and r["expects"] == "answer"
    assert r["substance"]["curiosity_signal_id"] == 71
    assert r["substance"]["gap"] == "how the billing cutover handles refunds"
    assert "?" in r["text"]
    import json as _json
    assert _json.loads(pool.rows[0][15])["curiosity_signal_id"] == 71


@pytest.mark.asyncio
async def test_ask_not_dropped_on_low_interest_relevance(monkeypatch):
    """The relevance drop is a TELL 'worth interrupting' gate; an ASK is a need — never dropped
    for low interest-relevance (who can best answer is the deferred §6A directory problem)."""
    monkeypatch.setattr(sym_config.settings, "pending_utterance_min_relevance", 1.5)
    pool = FakePool()
    tell = await consider_utterance(pool, _payload())
    assert tell["stored"] is False                # TELL below the gate → dropped
    ask = await consider_utterance(pool, _ask_payload(), speech_act="ask", expects="answer")
    assert ask["stored"] is True                  # ASK survives the same gate


def _req_payload(**over):
    p = {"source": "drive:competence", "action_type": "request_action",
         "capability": "provision_staging_db", "task_type": "provision_staging_db",
         "payload": {"capability": "provision_staging_db", "goal_id": 5}}
    p.update(over)
    return p


@pytest.mark.asyncio
async def test_request_action_addresses_peer_that_can_do(relevance_default):
    """§5b/§6A: a REQUEST-ACTION is addressed to the PEER that can DO the task_type; substance
    carries task_type + payload for the delegation seam (5a); text is a non-empty summary."""
    recipients.register_recipient(Recipient(id="ops", kind="peer", can_do=["provision_staging_db"]))
    pool = FakePool()
    r = await consider_utterance(pool, _req_payload(), speech_act="request_action",
                                 recipient_kind="peer", expects="completion")
    assert r["stored"] is True
    assert r["addressee"] == "ops" and r["recipient_kind"] == "peer"
    assert r["substance"]["task_type"] == "provision_staging_db"
    assert r["substance"]["payload"]["goal_id"] == 5
    assert r["text"] and "?" not in r["text"]                       # non-empty, not a question
    assert (pool.rows[0][12], pool.rows[0][13], pool.rows[0][14]) == \
        ("request_action", "peer", "completion")


@pytest.mark.asyncio
async def test_request_action_holds_when_no_peer_can_do(relevance_default):
    # No peer can_do it and no default → addressee '' → the row holds at the delegation seam (5a),
    # never mis-delivered as chat.
    pool = FakePool()
    r = await consider_utterance(pool, _req_payload(), speech_act="request_action",
                                 recipient_kind="peer", expects="completion")
    assert r["stored"] is True and r["addressee"] == ""


@pytest.mark.asyncio
async def test_ask_addresses_peer_that_can_answer(relevance_default):
    """§6A: an ASK is routed to whoever can ANSWER it — a peer with a matching can_answer tag →
    recipient_kind='peer' + that peer as addressee (delivered via the peer sink, slice 4)."""
    recipients.register_recipient(Recipient(id="fin", kind="peer", can_answer=["billing", "refunds"]))
    pool = FakePool()
    r = await consider_utterance(pool, _ask_payload(gap="how billing refunds clear"),
                                 speech_act="ask", recipient_kind="human", expects="answer")
    assert r["stored"] is True
    assert r["addressee"] == "fin"                  # resolved by capability, not interest
    assert r["recipient_kind"] == "peer"            # overridden from the passed 'human'
    assert pool.rows[0][13] == "peer"               # persisted recipient_kind column


@pytest.mark.asyncio
async def test_ask_substance_clips_long_gap(relevance_default):
    from nmem_sym.pending import _MAX_SUBSTANCE_FIELD_CHARS
    big = "y" * 5000
    pool = FakePool()
    r = await consider_utterance(pool, _ask_payload(gap=big, source="x"),
                                 speech_act="ask", expects="answer")
    assert len(r["substance"]["gap"]) == _MAX_SUBSTANCE_FIELD_CHARS
    assert r["substance"]["curiosity_signal_id"] == 71   # non-str untouched
