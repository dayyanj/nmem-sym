# 23 — Host-side loop-closure synthesis (Round 4 capstone)

The recurring conclusion of Rounds 1–3 was "this nmem-sym loop closes **only if the host calls X**."
This doc answers, definitively and in one place: **for each host-must-call hook nmem-sym exposes, does
the production host (`AgentRuntime`) actually call it?** Verified by grepping the entire `nmem` repo for
each call-site.

## The scorecard

| nmem-sym hook (what it would close) | Host call-sites | Status | Ref |
|---|---|---|---|
| `record_action_outcome` (competence, procedure reward, world-model, failure, transitions) | ✅ actuation sink | **CLOSED** (always-on) | doc 24 |
| `discharge_drive` (host-actuated drive relief) | ✅ actuation sink | **CLOSED** (always-on) | doc 24 |
| `record_surfacing_outcome` (surfacing-echo → credit plasticity) | ✅ but **goal/action turns only** | **PARTIAL** — converse turns never graded (R3-5) | doc 24 |
| `record_comms_response` (comms return-loop / learned comms-value + reciprocation) | ✅ ×3 (comms.py) | **CALLED but its trained EWMA is only read by the bypassed `dispatch.py`** — open loop on the host path (R4 H3) | doc 25 |
| `note_self_undertaking` (relational bootstrap thread) | ✅ ×1 (self_undertaking.py) | **wired but GATED OFF** (`companion_self_undertaking_enabled` default off) | — |
| `update_cached_stats` (learned accuracy → valence/appraisal) | **0** | **DEAD** — confirms R1 #1 (the biggest finding) host-side | doc 04 |
| `record_approval_interaction` (deference / `self_defers_to`) | **0** | **DEAD** — confirms R1 #18 | doc 08 |
| `record_delegation_outcome` (`self_collaborates_with`) | **0** (delegation.py never calls it) | **DEAD** — confirms R1 #20 | doc 08 |
| `confirm_prediction` / `refute_prediction` | **0** | **DEAD** — predictions resolve only via dreamstate scan | doc 15 |
| `confirm_hypothesis` / `refute_hypothesis` | **0** | **DEAD** — explicit grading unused | doc 15 |
| `observe_hypothesis_evidence` (host-fed evidence) | **0** direct (reachable only via the MCP tool) | host never feeds it programmatically | doc 15 |
| `report_useful` / `report_unused` (host-driven LTP/LTD) | **0** | **DEAD** — no host plasticity feedback | doc 15 |
| `scope_node_id` in the control context (scoped competence) | **0** | **DEAD** — confirms R2 #6 | doc 05 |
| metacog actuators beyond `reasoning_effort` | only `["reasoning_effort"]` requested | others **DEAD** — confirms R2 #10 | doc 02 |

## The one-line conclusion

**nmem-sym exposes ~14 host-integration hooks; the production host wires ~5, and 2 of those are behind
opt-in gates that are off by default.** Everything else — most importantly the self-model→emotion
bridge (`update_cached_stats`), the deference/delegation relational producers, and every *explicit*
prediction/hypothesis grading + plasticity-feedback API — is **dead in production because the host
never calls it.** These are not nmem-sym bugs; they are **host-integration gaps**, and every one of
them is a small, well-scoped change in the `nmem` repo.

## Priority fixes (all host-side, ranked by leverage)

1. **`update_cached_stats`** — one call after each `collect_stats`/dreamstate refresh unblocks R1 #1
   (learned prediction-accuracy / hypothesis-hit-rate → valence + appraisal) *and* the entire
   hypothesis Phase-0 honesty-metric suite (R1 doc 03). Highest leverage single line in the whole audit.
2. **`record_surfacing_outcome` for converse turns** — grade conversation turns (even coarsely) so the
   surfacing-echo → credit plasticity loop isn't dark for chat-only deployments (R3-5).
3. **deference + delegation producers** — call `record_approval_interaction` /
   `record_delegation_outcome` at the governance / hand-off sites so the relational self learns about
   *people*, not just ecological engagement (R1 #18/#20).
4. **Consolidate the two bridge wirings** (doc 22) so MCP-server and agent-runtime deployments don't
   silently differ in which loops are live.

## Caveat (learned in R3)
The repo is under active development. `update_cached_stats` had **0 callers as of this audit's HEAD** —
re-run this grep before acting; if a `update_cached_stats(` call has since appeared in `nmem`, R1 #1 is
closed. The scorecard is a snapshot, not a permanent truth.
