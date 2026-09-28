# T131 — Peer social-drive fixation loop (undischarged `socialize` → goal-degrade → peer re-send spam)

**Status:** open · **Sev:** P1 · **Filed:** 2026-09-28 · **Reporter:** founder-observed (live Timmy↔Michelle)

> Standalone finding — fold into `findings-tracker.md` (§ Drives/concerns and § Relational/comms) as
> T131 when the in-flight tracker edit settles. The agent_core half is already fixed; the rest is for
> the drives / give-up workstream.

## Symptom (live)
Over ~30h, Timmy sent Michelle **121 `challenge`s** on `dm:michelle:timmy` (~every 15 min), each a
freshly-worded variant of *"I will no longer send configuration requests, and I will proceed using only
the information you have already provided."* Michelle answered each 1:1 (120 `response`s). The founder
saw "multiple varying responses to the same request."

**The exchange is NOT at fault** — transport is 1:1, deduped, acked (`pending=0` on all groups);
Michelle replies exactly once per challenge (`in_reply_to` fan-out = 0). The loop is Timmy's cognition.

## Root cause (evidenced)
1. No agent config carries a `comms:` block — the wizard (`nmem` `config_writer.render_agent_yaml`)
   never emits one. So `comms.channel` is empty on every agent.
2. `PeerExchange.__init__` only built `comms_sink` when `comms_channel` was truthy → `comms_sink=None`
   → `runtime._wire_comms` (gated on `comms_sink is not None`) **never wired `CommsLoop`**.
3. So the `social` drive's `socialize` intent had **no handler** (bridge logs *"Drive socialize: no
   built-in handler (C1)"*) and **degraded into a goal** (`DRIVES_CREATE_GOALS` → "send DM to Michelle").
4. Goal pursuit sent it via the **`ask_peer` tool** (a READ_ONLY consult) — puts a `challenge` on the
   wire, gets Michelle's reply as a tool result, marks the goal **achieved**. This path **never calls
   `record_comms_response`**, so the `social` drive / relational-thread concern **never discharges** →
   re-fires next cycle → re-mints the send → spam.

Evidence: Timmy goal ledger — send goals `304→309→321→331` all *achieved* and re-minted (333 pending),
interleaved with *failed* "verify delivery status of the DM" goals (`305/306/310/315/320/330`; Timmy
can't read a delivery log → ungroundable verify). Concerns: `social:relational_thread:…` (pressure
0.37–0.44, `suspended_until=0`) re-firing; `uncertainty:speculation:hypothesis_id=11/15/19` (pressure
3.0) about "Michelle's operational envelope" re-arming every few hours.

**Why every armed guard missed it:** the send *succeeds* (no thrash/failure → GIVEUP_THRASH /
STRUCTURAL_OVERRIDE inert); Michelle *reciprocates* (CONTRACT_SOCIAL only backs off *unreciprocated*
streaks); each goal *completes cleanly* (no frame inversion; dedup only blocks *concurrent* duplicates).
All of `GIVEUP_V2 / THRASH / STRUCTURAL_OVERRIDE / CONTRACT_SOCIAL / CONTRACT_UNCERTAINTY /
HONEST_DISCHARGE / GOAL_FRAME_REGROUNDING / UNDERTAKING_GIVEUP` were ON on Timmy and did not stop it.

## ① agent_core fix — LANDED (nmem commit `b0065f1`)
`PeerExchange.__init__` now **always** creates `comms_sink` when the exchange is live (a peer-addressed
relate routes to canonical `dm:<lo>:<hi>` on its own; no `comms_channel` needed). `CommsLoop` is now
wired → `socialize` is *handled* (returns 0.0) instead of degrading to a goal → **no more goal-degrade
peer spam**. `PeerExchangeSink.deliver` holds (returns False) on an empty channel (never publishes to
""). Safe on running agents (an undeliverable relate is *held*, not delivered — no burst).

## ②④ — LANDED (nmem-sym `6efb9c4`, deployed Timmy+Michelle 2026-09-28; default-off)
Live re-diagnosis after ① showed ① NECESSARY BUT NOT SUFFICIENT: ①'s CommsLoop wiring fixed the
relational RELATE path, but the live spam is research-`socialize` (the social drive fires on
`matter:`/`undertook:` relational_thread concerns whose objectives enrich into web-fetch/research
tasks) — which has no relate to deliver, so it fell through to the goal-degrade. §4c bars ③ (a
research fetch can't reciprocate, so a forced discharge fights the design) → the fix is **gate +
backoff**, not discharge:
- **② `drives_comms_intent_no_goal`:** `_maybe_create_goal_from_intent` early-returns for
  socialize/communicate (comms lane owns them). Removes ONLY the goal fallback — relate delivery
  (CommsLoop drains pending relates) is untouched, so genuine peer outreach still lands.
- **④ `drives_social_thread_cooldown_hours`(=6 on Timmy/Michelle):** after the social drive acts on a
  relational_thread concern, suspend it (`suspended_until`) for the cooldown so it re-arms at a sane
  cadence instead of every ~15min; reciprocation still clears it immediately; concern preserved.
- Codex clean (off-path byte-identical; relate delivery intact; suspended concerns excluded from
  arbiter top()/aggregate; reciprocation resolves via concerns.all(); cooldown range-bounded). 6 tests
  + full sym suite 2987 green. **LIVE-VERIFIED on Timmy:** socialize still fires (not silenced), but 0
  new social goals in 5min + "T131: suspended relational_thread concern 6.0h". ③ (discharge) DROPPED —
  superseded by ④ per §4c.

## Remaining — for the drives / give-up workstream (P1)
- **② drive-gate (defence in depth):** an *unhandled* `communicate`/`socialize` intent must not
  auto-become an undischarging goal. Gate the social/companion drive on comms-actuator availability
  (the A8 maintain-drive pattern), so if no comms path is wired the drive no-ops outward rather than
  spawning a tool-send goal. Fix loc: `bridge._handle_drive_intent` / `DRIVES_CREATE_GOALS`.
- **③ tag + discharge the peer social path:** peer social outreach must be minted
  `recipient_kind='peer'` with the peer `addressee` (today the relational-thread relate is minted
  `recipient_kind='human'` even for a peer target like `djai` — so it routes to the empty comms_channel
  and can't deliver). AND a goal/`ask_peer`-mediated social act must discharge the originating concern
  on completion (extend the T051 `discharge_drive(goal_id=)` resolve-from-`source_ref` pattern) /
  route the reply through `record_comms_response`. Fix loc: sym relate producer (`bridge` ~`consider_utterance`), `nmem` `peer_tools.ask_peer`, host actuation.
- **Finding-1 starvation (coupled to ③):** a bare `PeerExchangeSink` (no voice/moltbook — the common
  profile) has no lane scoping in `CommsLoop.on_intent` (scoping is gated on `scopes_by_listener`, a
  voice-only attr). An undeliverable `recipient_kind='human'` relate then sits at the queue head and
  starves peer-addressed relates (TTL-bounded, 14d). Clean fix needs ③'s `recipient_kind='peer'`
  tagging first, then peer-lane selection scoping (`_select_pending(peer_only=True)` in nmem
  `agent_core/comms.py`) — or drop-on-undeliverable like the existing `_mark_undeliverable` REQUEST path.
- **④ guard loopholes:**
  - **CONTRACT_SOCIAL:** back off a *reciprocated-but-non-progressing* streak (same thread/objective
    re-acted N× in a window), not only unreciprocated (reciprocation currently resets the streak).
  - **Achieved-goal re-mint cooldown:** suppress re-minting a social objective *achieved* within a
    cooldown (dedup only blocks concurrent OPEN duplicates today).
  - **Capability-gap stop:** ungroundable `uncertainty:speculation` verifies ("did the DM land / read
    Michelle's config", and a separate live `web_fetch`/404 cluster) re-arm every few hours —
    CONTRACT_UNCERTAINTY should *escalate* backoff and SHELVE via GIVEUP past a capability boundary.

## Live mitigation applied (reversible band-aid on Timmy — 2026-09-28)
6 driver concerns `suspended_until = now+7d`; 8 open Michelle goals (333,209,217,220,203,189,160,145)
set `abandoned`. Verified: no new `challenge` on the stream since. Backups: `symbol_concerns` /
`symbol_goals` originals captured; `capabilities.env.bak-pre-merge-*` in the volume. **Will re-arise in
~7 days** (or on other agents) until ②③④ land.
