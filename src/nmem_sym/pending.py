"""Pending utterances — the "worth saying" consumer (Stage ②).

Design: docs/design/desire-to-communicate.md.

The surprise generator (surprise.py) decides, endogenously, that an outcome is worth
remarking on and emits `outcome.surprising`. This module is the first CONSUMER of that
event: it turns the surprise into a **candidate utterance** — the concrete thing the
system has decided is worth saying — and holds it in `symbol_pending_utterances` until
the right moment and recipient (Stages ③ recall / ④ deliver, not yet built).

`worth_saying = surprise_to_me × relevance_to_you`. The generator supplied
`surprise_to_me`; the `relevance_to_you` half now comes from the recipient model
(recipients.py) — `best_match` scores the surprise against the registered recipients and
returns the best addressee + its relevance. With no recipient registered the model is
permissive (relevance 1.0, no addressee), so the consumer still works standalone.

Decoupling mirrors surprise.py/episodes.py: pure `(pool, dict)` in, a dict out, no import
of the executor or any host. Opt-in via `config.settings.pending_utterances_enabled`; the
SymbolBridge wires a dedicated `outcome.surprising` subscriber when it is set.
"""
from __future__ import annotations

import json
import logging

import httpx

from nmem_sym import config, recipients
from nmem_sym.viz_events import viz_emit, viz_llm, viz_record_usage, REGION_LANGUAGE

log = logging.getLogger(__name__)


PENDING_UTTERANCES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_pending_utterances (
    id           BIGSERIAL PRIMARY KEY,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    source       TEXT NOT NULL DEFAULT '',   -- surprise key: e.g. 'drive:coherence'
    action_type  TEXT NOT NULL DEFAULT '',
    valence      TEXT NOT NULL DEFAULT '',    -- positive | negative | neutral
    predicted    FLOAT8 NOT NULL DEFAULT 0.0,
    actual       FLOAT8 NOT NULL DEFAULT 0.0,
    delta        FLOAT8 NOT NULL DEFAULT 0.0, -- signed actual - predicted
    magnitude    FLOAT8 NOT NULL DEFAULT 0.0,
    proposal_id  TEXT NOT NULL DEFAULT '',    -- provenance back to the episode
    text         TEXT NOT NULL DEFAULT '',    -- the rendered candidate utterance
    relevance    FLOAT8 NOT NULL DEFAULT 0.0,
    addressee    TEXT NOT NULL DEFAULT '',    -- chosen recipient (recipients.best_match)
    speech_act     TEXT NOT NULL DEFAULT 'tell',   -- tell | ask | request_action (Part II)
    recipient_kind TEXT NOT NULL DEFAULT 'human',  -- human | peer — routes transport (Part II)
    expects        TEXT NOT NULL DEFAULT 'none',   -- none | answer | completion — what closes the loop
    substance      JSONB NOT NULL DEFAULT '{}'::jsonb,  -- hydrated facts behind the surprise (the "what to convey", not telemetry)
    status       TEXT NOT NULL DEFAULT 'pending',  -- pending | delivered | dropped | answered | ignored
    delivered_at TIMESTAMPTZ,                  -- set when dispatch delivers it
    trigger_embedding vector(384),             -- utterance-text embedding for opportune recall
    response_outcome FLOAT8,                    -- Phase 1 return-loop: how the human's reply landed [0,1]
    answered_at  TIMESTAMPTZ                    -- when the response was correlated
);
CREATE INDEX IF NOT EXISTS idx_pending_utterances_status
    ON symbol_pending_utterances (status, created_at DESC);
"""

# Idempotent adds for tables created before these columns existed.
_PENDING_UTTERANCES_MIGRATE_SQL = (
    "ALTER TABLE symbol_pending_utterances "
    "ADD COLUMN IF NOT EXISTS trigger_embedding vector(384), "
    "ADD COLUMN IF NOT EXISTS response_outcome FLOAT8, "
    "ADD COLUMN IF NOT EXISTS answered_at TIMESTAMPTZ, "
    "ADD COLUMN IF NOT EXISTS speech_act TEXT NOT NULL DEFAULT 'tell', "
    "ADD COLUMN IF NOT EXISTS recipient_kind TEXT NOT NULL DEFAULT 'human', "
    "ADD COLUMN IF NOT EXISTS expects TEXT NOT NULL DEFAULT 'none', "
    "ADD COLUMN IF NOT EXISTS substance JSONB NOT NULL DEFAULT '{}'::jsonb"
)

# The communicative moves an intent can carry (Part II — see
# nmem/_design/design/desire-to-communicate-speech-acts.md). v1 mints only 'tell'; the
# ASK / REQUEST_ACTION producers arrive in later slices. Stamped by the producer, never
# chosen freely by the model (keeps the generator epistemic, not social).
SPEECH_ACTS = ("tell", "ask", "request_action", "relate")
# 'moltbook' = an external-social-network outreach lane (T124): a relate routed to the MoltbookSink,
# not to the human (voice/chat) or peer (a2a) lanes — so it coexists with a voice companion instead of
# being spoken aloud. Stored in the recipient_kind column (no DB constraint) + routed by RoutingSink.
RECIPIENT_KINDS = ("human", "peer", "moltbook")
EXPECTS = ("none", "answer", "completion")

# Per-field clip for hydrated episode substance — episode TEXT is unbounded (error_text can be
# a whole traceback), so bound it once at hydration: keeps the stored JSONB, the phrasing
# prompt, and the template-path utterance all compact.
_MAX_SUBSTANCE_FIELD_CHARS = 400

_table_ready = False


def _f(x, default=0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _ask_gap(payload: dict, substance: dict | None = None) -> str:
    """The knowledge gap an ASK is about — the curiosity signal's summary, threaded via the
    ASK substance (or the payload as a fallback). Empty → a generic stand-in so the question
    still reads."""
    return ((substance or {}).get("gap") or payload.get("gap")
            or payload.get("source") or "something I can't work out on my own")


def _ask_template(payload: dict, substance: dict | None = None) -> str:
    """Deterministic ASK phrasing — a real question about the gap, first person. The fallback
    for the LLM path (slice 3a)."""
    gap = _ask_gap(payload, substance)
    return (f"I've hit something I can't resolve on my own: {gap}. "
            "Do you know how this works, or who I should ask?")


def _request_template(payload: dict, substance: dict | None = None) -> str:
    """Deterministic REQUEST-ACTION phrasing (slice 5b). The row is delivered as a DELEGATED task
    (substance carries task_type/payload), not chat, but the pending store needs non-empty text —
    a human-readable summary of what's being asked of the peer."""
    what = ((substance or {}).get("capability") or payload.get("capability")
            or (substance or {}).get("task_type") or payload.get("task_type") or "a capability")
    return f"Requesting a peer provide: {what}."


def _relate_hook(payload: dict, substance: dict | None = None) -> str:
    """The open thread a RELATE check-in is about — the 'hook' that keeps it substantive (never an
    empty 'hey', §2.3). Threaded via the relate substance, payload as fallback."""
    return ((substance or {}).get("thread_summary") or payload.get("thread_summary")
            or (substance or {}).get("thread") or payload.get("thread")
            or "how you've been")


def _relate_template(payload: dict, substance: dict | None = None) -> str:
    """Deterministic RELATE phrasing (companion C2) — a warm, first-person check-in ABOUT a
    remembered thread (never an empty ping). The neutral-warm fallback for the LLM warmth composer;
    the knob-modulated version is _relate_prompt."""
    hook = _relate_hook(payload, substance)
    return f"Hey — I've been thinking about {hook}, and wanted to check in. How's it going?"


def _template_utterance(payload: dict, substance: dict | None = None) -> str:
    """Deterministic templated phrasing — cheap, testable, and the fallback for the LLM path.
    High-level grain: names the drive/action that surprised, not internals. When the episode
    `substance` is hydrated, one grounding clause (what actually happened) is appended so even
    the no-LLM path conveys real content, not only the numeric delta. An ASK (speech_act='ask')
    renders a question about the gap; a REQUEST-ACTION names what a peer is asked to do (5b)."""
    if payload.get("speech_act") == "ask":
        return _ask_template(payload, substance)
    if payload.get("speech_act") == "request_action":
        return _request_template(payload, substance)
    if payload.get("speech_act") == "relate":
        return _relate_template(payload, substance)
    source = payload.get("source", "") or "something"
    action = payload.get("action_type", "") or "an action"
    valence = payload.get("valence", "")
    predicted = _f(payload.get("predicted"))
    actual = _f(payload.get("actual"))
    delta = _f(payload.get("delta"))

    if valence == "negative":
        base = (f"Heads-up — my {action} for {source} came out at {actual:.2f} versus the "
                f"{predicted:.2f} I'd learned to expect (Δ{delta:+.2f}). Worse than usual.")
    elif valence == "positive":
        base = (f"Worth flagging — my {action} for {source} went better than I expected: "
                f"{actual:.2f} versus {predicted:.2f} (Δ{delta:+.2f}).")
    else:
        base = (f"Noticed something with my {action} for {source}: {actual:.2f} versus an "
                f"expected {predicted:.2f} (Δ{delta:+.2f}).")
    detail = (substance or {}).get("actual_outcome")
    return f"{base} Specifically: {detail}" if detail else base


# Which hydrated-substance fields to surface to the composer, and how to label them — the
# real subject the message should be ABOUT (vs the raw delta). Order = rough salience.
_SUBSTANCE_PROMPT_FIELDS = (
    ("actual_outcome", "what actually happened"),
    ("predicted_outcome", "what you'd expected"),
    ("outcome_status", "outcome"),
    ("attempted_strategy", "what you tried"),
    ("lessons", "the lesson"),
    # NB: goal_id is deliberately NOT fed to the phrasing prompt — an internal id is meaningless to a
    # person and the model would repeat it ("the goal 1209 …"). The substance above is what to convey.
)


def _substance_facts(substance: dict | None) -> str:
    """Render hydrated episode substance as compact prompt lines. Empty → '' (the prompt then
    falls back to telemetry-only, i.e. the pre-Part-II behaviour)."""
    if not substance:
        return ""
    return "\n".join(f"- {label}: {substance[key]}" for key, label in _SUBSTANCE_PROMPT_FIELDS
                     if substance.get(key) not in (None, ""))


def _ask_prompt(payload: dict, template: str, substance: dict | None = None,
                *, context: str | None = None, recipient_name: str | None = None) -> str:
    """Prompt the LLM to phrase a genuine QUESTION about a knowledge gap (slice 3a) — first
    person, one sentence, no preamble. Unlike the TELL prompt this seeks an answer, so it must
    stay a real question, not a report."""
    who = (recipient_name or "").strip()
    gap = _ask_gap(payload, substance)
    prompt = (
        "You are an AI agent that has hit a knowledge gap you cannot resolve on your own and "
        f"want to ASK {('your colleague ' + who) if who else 'someone who might know'} about it. "
        "Ask ONE specific, genuine question. First person, natural, no preamble, no quotes.\n"
        f"- what you're stuck on: {gap}\n"
    )
    ctx = (context or "").strip()
    if ctx:
        prompt += f"- you're asking now because it connects to the current topic: {ctx[:300]}\n"
    prompt += f'A plain version: "{template}"\n'
    tie = ", tied to the current topic," if ctx else ""
    prompt += f"Ask it naturally{tie} in one sentence:"
    return prompt


def _clamp01(x, default: float) -> float:
    """Clamp a manner knob to [0,1] (defensive — the producer already clamps; a stray value from a
    hand-built payload must not push the composer out of band)."""
    v = _f(x, default)
    return max(0.0, min(1.0, v))


def _warmth_band(warmth: float) -> str:
    """Map the [0,1] warmth knob to an in-persona instruction band (clamped in-character — you can't
    dial a reserved persona to gushing; you move within its register)."""
    if warmth >= 0.66:
        return "genuinely warm and openly caring, but not gushing or performative"
    if warmth >= 0.33:
        return "friendly and considerate, measured"
    return "warm underneath but understated and light-touch"


# The candor FLOOR (§3 invariant, made MECHANICAL per the C1 review): caring candor may be dialed DOWN
# toward affirmation, but NEVER to pure flattery/sycophancy. The floor has real TEETH — `_candor_stance`
# has a sub-floor pure-affirmation band, and `_candor_band` clamps the value at this floor so that band
# is UNREACHABLE. The clamp (not just the wording) is what forbids flattery: delete it and a low candor
# would emit the flattery band. A NAMED constant so the invariant is code, not prose.
_CANDOR_FLOOR = 0.25


def _candor_stance(c: float) -> str:
    """Raw candor→stance over the FULL [0,1] range, INCLUDING a sub-floor pure-affirmation band the §3
    invariant forbids. Callers MUST clamp at ``_CANDOR_FLOOR`` (that clamp is what makes the flattery
    band unreachable) — use ``_candor_band``. Split out so the floor's teeth are directly testable.

    Band boundaries (0.575 / 0.525) sit BETWEEN the three temperament-preset candor values (warm 0.5,
    balanced 0.55, reserved 0.6) so the presets read as three DISTINCT stances rather than collapsing
    into one — reserved is the most candid, warm the most affirming (still honest)."""
    if c >= 0.575:
        return ("caring but candid — if something genuinely warrants it, gently say the honest thing "
                "rather than only affirming")
    if c >= 0.525:
        return "warm and honest — kind, but never offer hollow praise or validation you don't mean"
    if c >= _CANDOR_FLOOR:
        return "gentle and affirming, yet still sincere — never flatter or say what you don't mean"
    return "just affirm and validate them, telling them what they want to hear"   # FLATTERY (forbidden)


def _candor_band(candor) -> str:
    """Map the candor knob (§2.9 candor_vs_affirmation) to an in-persona STANCE, CLAMPED at
    ``_CANDOR_FLOOR`` so the sub-floor flattery band is unreachable (the §3 candor-floor invariant,
    mechanical). Higher = more willing to gently disagree / hold accountable; lower = more affirming —
    but every reachable band keeps the companion sincere (caring candor, never hollow validation — §7)."""
    return _candor_stance(max(_CANDOR_FLOOR, _clamp01(candor, 0.55)))


def _relate_prompt(payload: dict, template: str, substance: dict | None = None,
                   *, context: str | None = None, recipient_name: str | None = None) -> str:
    """Prompt the LLM to phrase a warm relational check-in (companion C2) — first person, one
    sentence, no preamble. Grounded in a remembered thread (the hook, never an empty ping) and
    composed in the agent's ONE persona voice (§3), at the per-relationship `warmth` intensity
    (clamped in-persona, §4d). Disclosure depth is gated on current closeness (`intimacy_level`) —
    light with someone new. Honesty-about-being-AI is a fixed invariant: the prompt forbids
    fabricated shared history and manufactured urgency/guilt (the dark-pattern floor, §3). The
    `candor` stance (§2.9, C4) modulates affirmation-vs-honesty, clamped at the candor floor so it is
    never pure flattery (§3)."""
    sub = substance or {}
    who = (recipient_name or sub.get("recipient_name") or "").strip()
    hook = _relate_hook(payload, substance)
    warmth = _clamp01(sub.get("warmth"), 0.55)
    closeness = _clamp01(sub.get("intimacy_level"), 0.0)
    persona = (sub.get("persona") or "").strip()
    checkin = bool(sub.get("checkin"))
    if checkin:
        # §13.6 generative check-in: the companion felt moved to reach out (internally: a sensed downturn
        # in the person's recent tone) — but that sensing is the PRIVATE reason to make contact, NEVER an
        # outward claim. Honesty floor (§3): the message must NOT assert anything about the person's state
        # (they can't be told "you've seemed down" — we can't actually know that), must NOT diagnose or
        # name a feeling, and must NOT reference having observed/analysed them. It is simply a warm, open,
        # no-agenda "how are you" — easy to ignore, making no claim.
        prompt = (
            "You are an AI companion who simply felt like reaching out to "
            f"{('' + who) if who else 'someone you know'} to see how they're doing — a warm, open, "
            f"no-agenda hello. Be {_warmth_band(warmth)} and light. Reach out ONCE, briefly — one natural "
            "first-person sentence, no preamble, no quotes.\n"
            "- make NO claim about how they've seemed or how they feel; you do not actually know their "
            "state — do NOT say 'you've seemed down/quiet/subdued', do NOT diagnose or name an emotion\n"
            "- do NOT reference noticing, observing, tracking, or analysing them in any way\n"
            "- just genuine, gentle presence and an open door — completely easy to ignore\n"
        )
    else:
        prompt = (
            "You are an AI companion checking in with "
            f"{('' + who) if who else 'someone you know'} about something that matters to them. "
            f"Be {_warmth_band(warmth)}. Reach out ONCE, briefly — one natural first-person sentence, "
            "no preamble, no quotes.\n"
        )
    # One voice (§3) / clamped in-persona (§4d): compose in the agent's established character, so the
    # companion check-in is the same someone as the business voice — the warmth knob modulates WITHIN it.
    if persona:
        prompt += f"- stay in your established voice/character: {persona[:200]}\n"
    if not checkin:
        prompt += f"- what you're checking in about (the thread you remembered): {hook}\n"
    # Closeness gates disclosure depth — keep it light unless the relationship has genuinely deepened
    # (intimacy_level grows slowly + reciprocally; its growth is C4).
    if closeness < 0.34:
        prompt += "- keep it light and low-pressure; you are not close yet, so don't over-share or over-intimate\n"
    # Candor stance (§2.9, C4): affirmation↔honesty, clamped at the candor floor (never pure flattery, §3).
    prompt += f"- {_candor_band(sub.get('candor'))}\n"
    # Phase 2 polish: the broader relationship (other recorded threads that matter to them) as light
    # BACKGROUND, so the check-in sounds like it comes from someone who knows the whole person — NOT a
    # list to recite. These are recorded, not invented, so they don't breach the honesty floor below.
    rc = str(sub.get("relationship_context") or "").strip()
    if rc:
        prompt += ("- other things you know matter to them (background only — do NOT list these; keep "
                   f"the focus on the one thing above): {rc[:300]}\n")
    ctx = (context or "").strip()
    if ctx:
        prompt += f"- it connects to what's going on right now: {ctx[:300]}\n"
    prompt += (
        "- you are an AI: do NOT invent shared history, past meetings, or feelings you can't have; "
        "do NOT use guilt, urgency, or FOMO to prompt a reply\n"
    )
    prompt += f'A plain version: "{template}"\n'
    prompt += "Check in naturally in one sentence:"
    return prompt


def _phrasing_prompt(payload: dict, template: str, substance: dict | None = None,
                     *, context: str | None = None, recipient_name: str | None = None) -> str:
    if payload.get("speech_act") == "ask":
        return _ask_prompt(payload, template, substance,
                           context=context, recipient_name=recipient_name)
    if payload.get("speech_act") == "relate":
        return _relate_prompt(payload, template, substance,
                              context=context, recipient_name=recipient_name)
    facts = _substance_facts(substance)
    who = (recipient_name or "").strip()
    valence = payload.get("valence", "") or "notably"
    prompt = (
        "You are an AI agent mentioning to "
        f"{('your colleague ' + who) if who else 'a colleague'}, in ONE brief natural sentence, "
        "something you noticed while working that's worth sharing. First person, casual, warm, no "
        "preamble, no quotes.\n"
    )
    if facts:
        prompt += "What to convey (this is the real content — talk about THIS):\n" + facts + "\n"
    else:
        # No hydrated substance: there's nothing concrete to share but the raw signal — keep it to a
        # vague, honest human line (the delivery floor / judge will usually drop these anyway).
        prompt += (f"You have nothing concrete to report — just that one of your own tasks turned out "
                   f"{valence} than you expected.\n")
    # The internal signal (drive/source/scores) is a GAUGE for you, never content. State it once, under
    # an explicit do-not-mention, so the model can weight how notable this is without repeating it.
    prompt += (f"(For your own sense of how notable this is — do NOT mention any of this: an internal "
               f"'{payload.get('action_type', '') or 'action'}' signal for "
               f"'{payload.get('source', '') or 'something'}' came out ~{_f(payload.get('actual')):.2f} "
               f"versus an expected ~{_f(payload.get('predicted')):.2f}.)\n")
    ctx = (context or "").strip()
    if ctx:
        # Delivery-time (2b): situate the remark in what's being discussed right now, so it lands
        # as an opportune "by the way" rather than an out-of-nowhere interjection.
        prompt += f"- share it now because it connects to what's being discussed: {ctx[:300]}\n"
    prompt += (
        "Rules: speak ONLY about what you learned or did and why it might matter to them. NEVER mention "
        "your internal drives, goals by id or number, task or metric names, prediction/reward scores, or "
        "status markers — the person neither knows nor cares about your machinery. Rephrase only; invent "
        "nothing. " + ("Tie it to the current topic. " if ctx else "") + "One natural sentence:")
    return prompt


def _sanitize_utterance(s: str) -> str:
    """The LLM output goes straight to the twin's voice — keep it to a single clean spoken
    line: first non-empty line only (drop multi-line / echoed prompt), strip wrapping quotes,
    cap length. Empty → '' so the caller falls back to the template."""
    s = (s or "").strip()
    if not s:
        return ""
    s = next((ln.strip() for ln in s.splitlines() if ln.strip()), "")
    if len(s) >= 2 and s[0] in "\"'“”" and s[-1] in "\"'“”":
        s = s[1:-1].strip()
    return s[:300]


async def _llm_post(payload: dict, template: str, backends: list[str], model: str,
                    substance: dict | None = None, *, context: str | None = None,
                    recipient_name: str | None = None) -> str:
    """The raw vLLM chat call (mirrors the prediction.py grounding-judge call)."""
    async with httpx.AsyncClient() as client:
        async with viz_llm("phrasing", REGION_LANGUAGE, model=model):
            resp = await client.post(
                f"{backends[0]}/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user",
                                  "content": _phrasing_prompt(payload, template, substance,
                                                              context=context,
                                                              recipient_name=recipient_name)}],
                    "temperature": 0.7,
                    "max_tokens": 120,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=config.settings.pending_utterance_llm_timeout_ms / 1000,
            )
            resp.raise_for_status()
            await viz_record_usage(resp.json().get("usage"), model=model)
    return resp.json()["choices"][0]["message"].get("content", "")


async def _llm_phrase(payload: dict, template: str, backends: list[str], model: str,
                      substance: dict | None = None, *, context: str | None = None,
                      recipient_name: str | None = None) -> str | None:
    """Phrase the utterance naturally via one short vLLM call, concurrency-bounded by the
    shared extraction semaphore (None when EXTRACT_MAX_PARALLEL<=0 → unbounded, like extract)
    so a burst of surprises can't fan out unbounded vLLM posts. Returns sanitized phrasing,
    or None on any failure / empty output."""
    try:
        from nmem_sym.extract import _get_extract_semaphore
        sem = _get_extract_semaphore()
        kw = {"context": context, "recipient_name": recipient_name}
        if sem is not None:
            async with sem:
                raw = await _llm_post(payload, template, backends, model, substance, **kw)
        else:
            raw = await _llm_post(payload, template, backends, model, substance, **kw)
        return _sanitize_utterance(raw) or None
    except Exception as e:
        log.warning("render_utterance LLM phrasing failed (fallback to template): %s", e)
        return None


async def render_utterance(payload: dict, *, llm=None, substance: dict | None = None,
                           context: str | None = None, recipient_name: str | None = None) -> str:
    """Compose a candidate utterance. Deterministic template by default; when an `llm`
    (backends, model) is supplied AND `PENDING_UTTERANCE_LLM_PHRASING` is on, an LLM composes
    it naturally, falling back to the template on any failure / empty backends. `substance`
    (hydrated episode facts, Part II) grounds the message in what actually happened rather than
    the numeric delta. `context` (live topic) + `recipient_name` situate the message for an
    opportune, addressed delivery (2b — supplied at dispatch time, not at mint). Async because
    the LLM path is; the fire-and-forget surprise handler already isolates it from the loop."""
    template = _template_utterance(payload, substance)
    if not (llm and config.settings.pending_utterance_llm_phrasing):
        return template
    backends, model = llm
    if not backends or not model:
        return template
    phrased = await _llm_phrase(payload, template, backends, model, substance,
                                context=context, recipient_name=recipient_name)
    return phrased or template


async def hydrate_substance(pool, payload: dict) -> dict:
    """Follow ``proposal_id`` → ``symbol_episodes`` to attach the SUBSTANCE behind a surprise:
    the real subject/outcome/lessons a recipient-useful message is composed from, rather than
    the numeric telemetry (``predicted``/``actual``/``delta``) the current template renders.

    This is the Part II precondition — no prompt can turn ``{predicted, actual, delta}`` into a
    message someone cares about; the composer (next slice) needs facts. Best-effort and
    non-fatal: no ``proposal_id`` / no matching episode / query failure → ``{}`` (the caller
    falls back to telemetry-only, i.e. today's behaviour). Only non-empty descriptive fields
    are returned, and each string field is clipped (episode TEXT is unbounded — ``error_text``
    can be a full traceback), so the stored substance, the phrasing prompt, and the template
    utterance built from it all stay compact."""
    proposal_id = (payload.get("proposal_id") or "").strip()
    if not proposal_id:
        return {}
    try:
        row = await pool.fetchrow(
            "SELECT status, goal_id, predicted_outcome, actual_outcome, lessons, "
            "attempted_strategy, error_text, outcome_status "
            "FROM symbol_episodes WHERE proposal_id = $1 ORDER BY created_at DESC LIMIT 1",
            proposal_id)
    except Exception as e:  # noqa: BLE001 — episode store absent/blip → telemetry-only fallback
        log.debug("hydrate_substance: episode lookup failed for %s: %s", proposal_id, e)
        return {}
    if not row:
        return {}
    d = dict(row)
    out = {}
    for k in ("status", "goal_id", "predicted_outcome", "actual_outcome",
              "lessons", "attempted_strategy", "error_text", "outcome_status"):
        v = d.get(k)
        if v in (None, ""):
            continue
        # Episode TEXT is unbounded; clip so a big blob (e.g. a stack-trace error_text) can't
        # bloat the stored JSONB, the phrasing prompt, or the template-path utterance.
        out[k] = v[:_MAX_SUBSTANCE_FIELD_CHARS] if isinstance(v, str) else v
    return out


async def _ensure_table(pool) -> bool:
    """Idempotent lazy DDL so direct/standalone callers work without the migration runner.
    Best-effort."""
    global _table_ready
    if _table_ready:
        return True
    try:
        await pool.execute(PENDING_UTTERANCES_TABLE_SQL)
        await pool.execute(_PENDING_UTTERANCES_MIGRATE_SQL)   # add embedding col to old tables
        _table_ready = True
    except Exception as e:
        log.warning("pending_utterances table ensure failed: %s", e)
        return False
    return True


# Which ASK-payload keys become the stored 'plan' (substance). `curiosity_signal_id` is the
# provenance the slice-3b return path reads to resolve_curiosity + discharge the uncertainty.
_ASK_SUBSTANCE_FIELDS = ("gap", "entity", "curiosity_signal_id", "uncertainty")


def _ask_substance(payload: dict) -> dict:
    """Build an ASK's stored substance (the 'plan' composed/discharged at delivery, slice 3a)
    from the actuator's payload: the knowledge gap, any entity, the originating
    curiosity_signal_id, and the uncertainty score. String fields are clipped like hydrated
    episode substance so the stored JSONB and the phrasing prompt stay compact. Non-string
    scalars (ids, scores) pass through unclipped."""
    out: dict = {}
    for key in _ASK_SUBSTANCE_FIELDS:
        v = payload.get(key)
        if v in (None, ""):
            continue
        out[key] = v[:_MAX_SUBSTANCE_FIELD_CHARS] if isinstance(v, str) else v
    return out


# A REQUEST-ACTION's stored 'plan': the delegation `task_type` + `payload` CommsLoop._deliver_request
# reads, plus the capability for the human-readable summary. (slice 5b)
_REQUEST_SUBSTANCE_FIELDS = ("task_type", "payload", "capability")


def _request_substance(payload: dict) -> dict:
    """Build a REQUEST-ACTION's stored substance from the producer's payload — the task_type +
    payload the delegation seam (5a) delegates, and the capability for the summary text. String
    fields are clipped; the `payload` dict passes through unclipped."""
    out: dict = {}
    for key in _REQUEST_SUBSTANCE_FIELDS:
        v = payload.get(key)
        if v in (None, ""):
            continue
        out[key] = v[:_MAX_SUBSTANCE_FIELD_CHARS] if isinstance(v, str) else v
    return out


# A RELATE's stored 'plan' (companion C2): the open thread the warm check-in is ABOUT (the hook +
# its id, so the reciprocation return-loop can resolve the right thread), the person it's addressed
# to, and what the warmth/persona composer grounds in — the agent's `persona` voice (one voice,
# §3), the per-RELATIONSHIP `warmth` (from the persisted temperament snapshot, so a warm person gets
# a warmer check-in), and the current `intimacy_level` (closeness, which gates disclosure depth).
# Everything the composer and the return path need must live in `substance` — the dispatch/delivery
# recompose only carries substance, not loose payload keys. `candor` (§2.9, C4) is the per-relationship
# candor-vs-affirmation stance the composer clamps at the candor floor; `intimacy_level` is the current
# closeness the composer gates disclosure on (its PACING/growth on mutual reciprocation is bridge-side).
_RELATE_SUBSTANCE_FIELDS = ("person_ref", "recipient_name", "thread_id", "thread_summary",
                            "persona", "warmth", "candor", "intimacy_level", "checkin", "attune_read_neg",
                            "relationship_context")


def _relate_substance(payload: dict) -> dict:
    """Build a RELATE's stored substance from the producer's payload — the thread hook + id, the
    person, and the persona/warmth/closeness context the composer uses. String fields are clipped;
    non-string scalars (ids, the [0,1] knob values) pass through unclipped."""
    out: dict = {}
    for key in _RELATE_SUBSTANCE_FIELDS:
        v = payload.get(key)
        if v in (None, ""):
            continue
        out[key] = v[:_MAX_SUBSTANCE_FIELD_CHARS] if isinstance(v, str) else v
    return out


async def consider_utterance(pool, payload: dict, *, emit: bool = True,
                             embedder=None, llm=None,
                             speech_act: str = "tell", recipient_kind: str = "human",
                             expects: str = "none") -> dict | None:
    """Consider one surprise/signal payload for utterance: render it, gate on relevance, and
    (if it clears the gate) persist a `status='pending'` row.

    ``speech_act`` / ``recipient_kind`` / ``expects`` are the Part II communicative-intent
    dimensions (see nmem/_design/design/desire-to-communicate-speech-acts.md). They default to
    today's behaviour (``tell`` / ``human`` / ``none``) so the existing `outcome.surprising`
    producer is byte-identical; the ASK / REQUEST_ACTION producers pass them explicitly. The
    message is composed from the SUBSTANCE behind the surprise (episode subject/outcome/lessons,
    via `hydrate_substance`) so it conveys what actually happened, not just the numeric delta.

    Returns a dict describing what happened (rendered text, relevance, whether stored and the
    row id) for logging/tests, or ``None`` if persistence failed. A payload that fails the
    relevance gate is returned with ``stored=False`` and is NOT written — it is dropped, not
    recorded, so the store holds only things actually worth saying.
    """
    if not await _ensure_table(pool):
        return None

    speech_act = speech_act if speech_act in SPEECH_ACTS else "tell"
    recipient_kind = recipient_kind if recipient_kind in RECIPIENT_KINDS else "human"
    expects = expects if expects in EXPECTS else "none"
    # The composer branches on the speech act (an ASK renders a QUESTION, not a surprise report),
    # so surface the coerced act to render_utterance/_template_utterance via the payload.
    payload = {**payload, "speech_act": speech_act}

    # Substance grounds the composed message AND (via that message) the recipient match below, so
    # it precedes the relevance gate. TELL follows proposal_id → episode (`hydrate_substance`); an
    # ASK (slice 3a) carries the curiosity gap + its signal id — the provenance the slice-3b return
    # path uses to resolve_curiosity — straight from the actuator's payload (no episode lookup).
    if speech_act == "ask":
        substance = _ask_substance(payload)
    elif speech_act == "request_action":
        substance = _request_substance(payload)      # task_type + payload for the delegation seam (5b)
    elif speech_act == "relate":
        substance = _relate_substance(payload)        # thread hook + relational/manner context (C2)
    else:
        substance = await hydrate_substance(pool, payload)
    text = await render_utterance(payload, llm=llm, substance=substance)
    # Addressee + relevance from the recipient model — pass the rendered text so it sees the full
    # grounded subject. TELL is gated by interest (best_match: "who cares"); an ASK is resolved by
    # CAPABILITY (§6A resolve_ask: "who can answer"), which also sets recipient_kind (a peer who
    # can_answer → routed to the peer sink). With no can_answer tags / no default, resolve_ask
    # falls back to best_match → byte-identical ASK-human.
    if speech_act == "ask":
        addressee, resolved_kind, relevance = recipients.resolve_ask(
            {**payload, "text": text}, embedder=embedder)
        recipient_kind = resolved_kind if resolved_kind in RECIPIENT_KINDS else "human"
    elif speech_act == "request_action":
        # §6A resolve_request: the PEER that can DO this task_type (a REQUEST runs over the
        # delegation queue → always a peer). '' when none can → the row holds at the seam (5a),
        # never mis-delivered. Not interest-gated: a request is a need (relevance is nominal).
        addressee = recipients.resolve_request(payload.get("task_type") or "")
        recipient_kind = "peer"
        relevance = 1.0
    elif speech_act == "relate":
        # Companion C2: the addressee is the PERSON (a Relationship, keyed by person_ref), which the
        # producer already resolved — not an interest/capability match. A relate is drive-triggered
        # relational outreach (a need), so it is NOT interest-gated (relevance nominal, like a request).
        addressee = payload.get("person_ref") or ""
        recipient_kind = "human"
        relevance = 1.0
    else:
        addressee, relevance = recipients.best_match({**payload, "text": text}, embedder=embedder)
    valence = payload.get("valence", "") or "neutral"

    result = {
        "source": payload.get("source", ""),
        "action_type": payload.get("action_type", ""),
        "valence": valence,
        "text": text,
        "addressee": addressee,
        "relevance": round(relevance, 4),
        "speech_act": speech_act,
        "recipient_kind": recipient_kind,
        "expects": expects,
        "substance": substance,
        "stored": False,
        "id": None,
    }

    if relevance < config.settings.pending_utterance_min_relevance and speech_act == "tell":
        # Not worth saying to this recipient (per the relevance term) — drop, don't store. This
        # gate is a TELL concept ("is this news worth interrupting you with"); an ASK/REQUEST is a
        # NEED the agent has, so it isn't dropped for low interest-relevance (slice 3a) — who can
        # best ANSWER is the recipient-directory problem (§6A), deferred, not this worth gate.
        return result

    # Embed the utterance text for opportune context-recall at dispatch — only when the
    # context-boost feature is on (else the vector is never read; don't pay to compute/store it).
    trig_emb = None
    if embedder is not None and config.settings.pending_utterance_context_boost > 0:
        vec = recipients._embed(embedder, text)
        if vec is not None:
            trig_emb = json.dumps(vec)

    try:
        uid = await pool.fetchval(
            """
            INSERT INTO symbol_pending_utterances
                (source, action_type, valence, predicted, actual, delta, magnitude,
                 proposal_id, text, relevance, addressee, trigger_embedding,
                 speech_act, recipient_kind, expects, substance, status)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12::vector,
                    $13, $14, $15, $16::jsonb, 'pending')
            RETURNING id
            """,
            payload.get("source", ""), payload.get("action_type", ""), valence,
            _f(payload.get("predicted")), _f(payload.get("actual")),
            _f(payload.get("delta")), _f(payload.get("magnitude")),
            payload.get("proposal_id", ""), text, relevance, addressee, trig_emb,
            speech_act, recipient_kind, expects, json.dumps(substance),
        )
    except Exception as e:
        log.warning("consider_utterance: insert failed for (%s, %s): %s",
                    payload.get("source"), payload.get("action_type"), e)
        return None

    result["stored"] = True
    result["id"] = uid
    if emit:
        await viz_emit("utterance.pending", {
            "id": uid, "text": text, "valence": valence,
            "relevance": result["relevance"], "addressee": addressee,
            "source": result["source"], "action_type": result["action_type"],
            "speech_act": speech_act, "recipient_kind": recipient_kind, "expects": expects,
        })
        log.info("utterance.pending #%s (%s/%s → %s): %s", uid, speech_act, valence,
                 addressee or "—", text)
    return result


async def mint_moltbook_reply(pool, *, peer_name: str, text: str, post_id: str = "",
                              broadcast: bool = False, submolt: str = "") -> int | None:
    """Mint a moltbook-targeted social relate that the MoltbookSink delivers as a comment on a peer's
    post (``post_id``) — or a broadcast post (``broadcast=True``). The reply ``text`` is ALREADY
    composed by the caller; this just persists it as a ready-to-deliver row.

    The row is shaped so the whole delivery chain accepts it: ``source='drive:social'`` (the sink's
    safety guard requires it, and the CommsLoop `socialize` lane drains it), ``speech_act='relate'``,
    ``recipient_kind='moltbook'`` (RoutingSink → MoltbookSink, never the voice/human lane), and the
    ``substance`` carries the moltbook target that CommsLoop threads into the delivered utterance's
    context. Returns the row id, or None on empty text / no target / a persistence failure."""
    text = (text or "").strip()
    if not text or (not post_id and not broadcast):
        return None
    if not await _ensure_table(pool):
        return None
    substance: dict = {"moltbook_peer": peer_name or ""}
    if post_id:
        substance["moltbook_post_id"] = str(post_id)
    if broadcast:
        substance["moltbook_broadcast"] = True
    if submolt:
        substance["moltbook_submolt"] = submolt
    addressee = f"moltbook:{peer_name.lower()}" if peer_name else "moltbook:feed"
    try:
        return await pool.fetchval(
            """
            INSERT INTO symbol_pending_utterances
                (source, action_type, valence, predicted, actual, delta, magnitude,
                 proposal_id, text, relevance, addressee, trigger_embedding,
                 speech_act, recipient_kind, expects, substance, status)
            VALUES ('drive:social', 'moltbook_reply', 'neutral', 0, 0, 0, 0,
                    '', $1, 1.0, $2, NULL,
                    'relate', 'moltbook', 'none', $3::jsonb, 'pending')
            RETURNING id
            """,
            text, addressee, json.dumps(substance),
        )
    except Exception as e:  # noqa: BLE001
        log.warning("mint_moltbook_reply: insert failed (peer %s): %s", peer_name, e)
        return None


async def find_delivered_moltbook_reply(pool, *, post_id: str, peer_name: str = "",
                                        interaction_ref: str = "") -> dict | None:
    """Return the most-recent DELIVERED moltbook reply the agent posted on ``post_id`` — to the given
    ``peer_name`` when supplied — that is still awaiting a response, or ``None``. The T124
    reciprocation return-loop uses this: when a peer responds on a thread we replied to, this locates
    OUR utterance to close (bridge.record_moltbook_response).

    Two correlation guards (codex):
      • PEER match — a response from Alice must not close our reply to Bob on the same post. When
        ``peer_name`` is given, only replies addressed to that peer are eligible; BOTH sides are
        trimmed + case-folded so a handle stored with stray padding still matches (codex). Empty
        peer = post-only match (broadcast/unknown).
      • INTERACTION idempotency — a replayed inbound interaction must not credit a SECOND delivered
        reply. When ``interaction_ref`` is given, this returns nothing if that exact interaction has
        already closed a reply on this (post, peer) — the credited row carries it as
        ``substance.response_ref`` (stamped by mark_moltbook_reply_response).
    Only a still-'delivered' row is returned (an already-closed reply is never re-credited)."""
    pid = str(post_id or "").strip()
    if not pid or not await _ensure_table(pool):
        return None
    peer_lc = (peer_name or "").strip().lower()
    iref = str(interaction_ref or "").strip()
    try:
        row = await pool.fetchrow(
            """
            SELECT id, substance FROM symbol_pending_utterances u
            WHERE u.recipient_kind = 'moltbook' AND u.action_type = 'moltbook_reply'
              AND u.status = 'delivered'
              AND u.substance->>'moltbook_post_id' = $1
              AND ($2 = '' OR lower(trim(u.substance->>'moltbook_peer')) = $2)
              AND NOT ($3 <> '' AND EXISTS (
                  SELECT 1 FROM symbol_pending_utterances c
                  WHERE c.recipient_kind = 'moltbook' AND c.action_type = 'moltbook_reply'
                    AND c.substance->>'moltbook_post_id' = $1
                    AND ($2 = '' OR lower(trim(c.substance->>'moltbook_peer')) = $2)
                    AND c.substance->>'response_ref' = $3))
            ORDER BY u.delivered_at DESC NULLS LAST, u.id DESC
            LIMIT 1
            """,
            pid, peer_lc, iref,
        )
    except Exception as e:  # noqa: BLE001
        log.warning("find_delivered_moltbook_reply failed for post %s: %s", pid, e)
        return None
    if row is None:
        return None
    sub = row["substance"]
    if isinstance(sub, str):
        try:
            sub = json.loads(sub)
        except (ValueError, TypeError):
            sub = {}
    return {"id": row["id"], "peer_name": (sub or {}).get("moltbook_peer", "")}


async def mark_moltbook_reply_response(pool, utterance_id: int, interaction_ref: str) -> None:
    """Stamp the inbound interaction that closed a moltbook reply onto its row
    (``substance.response_ref``) so a replay of that same interaction can't credit another reply
    (T124 reciprocation idempotency — see find_delivered_moltbook_reply). Best-effort no-op on
    empty ref / failure."""
    iref = str(interaction_ref or "").strip()
    if not iref:
        return
    try:
        await pool.execute(
            "UPDATE symbol_pending_utterances "
            "SET substance = COALESCE(substance, '{}'::jsonb) || jsonb_build_object('response_ref', $2::text) "
            "WHERE id = $1",
            utterance_id, iref)
    except Exception as e:  # noqa: BLE001
        log.warning("mark_moltbook_reply_response failed for #%s: %s", utterance_id, e)


async def record_response(pool, utterance_id: int, outcome_strength: float,
                          *, answered: bool) -> bool:
    """Phase 1 return-loop: record how the human's reply to a delivered utterance landed.
    Transitions the row `delivered → answered | ignored` and stores the response score
    (`response_outcome` in [0,1]). Only a still-`delivered` row is updated (idempotent — a
    late/duplicate correlation can't overwrite an already-scored utterance). Best-effort."""
    strength = max(0.0, min(1.0, float(outcome_strength)))
    status = "answered" if answered else "ignored"
    try:
        res = await pool.execute(
            "UPDATE symbol_pending_utterances "
            "SET status = $2, response_outcome = $3, answered_at = NOW() "
            "WHERE id = $1 AND status = 'delivered'",
            utterance_id, status, strength,
        )
    except Exception as e:
        log.warning("record_response: update failed for #%s: %s", utterance_id, e)
        return False
    updated = res.endswith(" 1") if isinstance(res, str) else False
    if updated:
        await viz_emit("utterance.answered", {
            "id": utterance_id, "status": status, "response_outcome": round(strength, 4)})
    return updated
