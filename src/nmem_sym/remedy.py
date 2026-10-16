"""Phase B.2 — remedy execution (mutates goals).

Stage A distils a failure and classifies a remedy (Phase B.1, recorded in
``symbol_failures.remedy``). This module ACTS on that remedy by mutating the goal the
failure was about:

- ``abandon``          — a goal_ill_posed goal that has already exhausted its plain retries
  (``status='failed'``) is resolved ``abandoned`` (honest termination; the lesson persists
  in symbol_failures). Guarded on ``status='failed'`` so a single classification can't kill
  a goal still legitimately retrying.
- ``retry_differently``— a failed goal is REOPENED for a lesson-informed re-plan
  (``status='pending'``, ``plan_state='assessing'``, ``attempts=0``, ``resolved_at=NULL``)
  with the distilled preventative_rule/recovery_action stashed in ``source_ref.postmortem``
  so the planner sees it. Bounded by ``postmortem_replan_max`` (a re-plan counter in
  source_ref) so distill→reopen→fail→distill can't loop. A goal that isn't terminal yet just
  gets the lesson stashed (its existing planned-store retries continue).
- ``capability_gap``   — first try a WORKAROUND: an LLM checks whether an alternative OWNED
  capability could achieve the objective; if so, emit a workaround sub-goal bound to it.
  Otherwise it stays a capability_gap (deferred to Phase C acquisition — no acquisition here).
- ``respect_policy``   — a governance denial: surface only, NEVER mutate toward acquiring
  around the guardrail.

Gated by ``NMEM_SYM_POSTMORTEM_REMEDY_GOALS`` (default off; coerces active + goals_enabled).
Best-effort: every action swallows its own errors and returns a short outcome string; a
remedy failure never breaks the distillation pass.
"""
from __future__ import annotations

import json
import logging
import re

from nmem_sym import config

log = logging.getLogger(__name__)

RETRY = "retry_differently"
WORKAROUND = "workaround"
CAPABILITY_GAP = "capability_gap"
ABANDON = "abandon"
RESPECT_POLICY = "respect_policy"

# T123 lever B (a) — capability-boundary give-up. A coarse, STABLE tag for the boundary a
# capability_gap failure hit, so repeated failures against ONE wall (GitHub 403 / outside readable
# roots / no token) accrue on ONE counter regardless of how the objective is worded. Coarse is the
# point: it collapses a cluster of re-phrased goals. Deterministic → unit-testable. The two-key
# design is self-protecting: the boundary counter may over-merge, but the PRODUCER suppression is
# gated separately on topic-embedding similarity (giveup.is_topic_given_up), so a coarse boundary
# merge never suppresses an unrelated topic.
_BOUNDARY_SERVICES = ("github", "gitlab", "bitbucket", "linkedin", "twitter", "slack",
                      "google", "notion", "jira", "confluence")
_AUTH_MARKERS = ("403", "401", "forbidden", "unauthorized", "unauthenticated", "authentication",
                 "credential", "no token", "api key", "api token", "access token",
                 "not authorized", "permission to access", "login required", "requires auth")
_FS_MARKERS = ("outside", "project root", "readable root", "allowed root", "not readable",
               "permission denied", "not permitted to read", "outside the allowed")
_NET_MARKERS = ("connection refused", "timed out", "timeout", "unreachable", "network is",
                "dns", "name resolution", "could not resolve", "no route to host")
_MISSING_MARKERS = ("not found", "does not exist", "no such", "404", "could not find",
                    "missing repository", "missing file")

# T132: internal tools that reach NO external credentialed service, NO public network, and NO
# filesystem outside the sandbox — so an auth:/net:/fs: STRUCTURAL boundary on one of them is ALWAYS
# a misclassification (a not-found goal_id / empty search / bad arg the LLM distilled with confabulated
# "needs a credential/token/permission" language). Bucketing those as auth:<tool> durably suppressed
# the tool's topic AND seeded a "I lack an access token" confabulation into the symbol graph (live
# reference deployments, 2026-09-29). A genuinely-ABSENT tool (e.g. pursue_knowledge not wired) is still a
# real capability gap — it stays missing:/cap:, which does NOT carry the credential framing — so this
# only strips the auth/net/fs FAMILIES, never the missing-capability path. Not exhaustive by design:
# an unknown tool is treated as auth-capable (conservative — only KNOWN-internal tools are exempted).
_NO_AUTH_TOOLS = frozenset({
    # memory + own-graph introspection
    "memory_search", "memory_get", "graph_neighbors", "graph_path", "graph_missing_links",
    # symbolic-memory verbs (nmem-sym MCP surface)
    "memory_augment", "memory_hypothesize", "memory_hypothesis_list", "memory_hypothesis_stats",
    "memory_hypothesis_explain", "memory_hypothesis_evaluate", "memory_symbol_stats",
    "memory_drive_state",
    # local project source (sandbox-confined; a forbidden path is a bad-arg, not a durable wall)
    "project_list_roots", "project_find_files", "project_grep", "project_read_file",
    "project_map", "project_dependencies",
    # general toolkit
    "current_time", "calculator", "convert_units", "find_tools",
    # peer / fleet exchange (the durable queue, not an external credentialed API)
    "list_peers", "ask_peer", "agent_search", "agent_profile", "delegate_to_peer",
    "check_delegations",
    # own goals
    "my_goals", "manage_goal",
    # computer-use sandbox: genuine ABSENCE is a missing: gap (untouched); it never hits an auth wall
    "pursue_knowledge",
})


def _norm_action(action_type: str) -> str:
    return (action_type or "unknown").strip().lower().replace(" ", "_") or "unknown"


def _is_no_auth_tool(action_type: str) -> bool:
    """True when the acting tool has no external-credential / network / outside-roots dimension, so an
    auth:/net:/fs: structural boundary on it is a misclassification (T132). Pure; unit-tested."""
    return _norm_action(action_type) in _NO_AUTH_TOOLS


# An owner/repo (or path-like) TARGET in the failure text — the STABLE specifier for a
# repo/resource boundary, so every workaround ACTION aimed at the same target (repo_find_files,
# repo_search_code, web_fetch, …) collapses to ONE boundary instead of fragmenting by action_type
# (the live Spwig/nmem fixation hopped across ~6 actions, each a distinct `missing:<action>` key that
# never accrued). Matches "Spwig/nmem", "org/repo.git", etc.
_REPO_TARGET = re.compile(r"\b([A-Za-z][\w.-]*/[A-Za-z][\w.-]*)\b")
# Common English/technical slash-pairs that LOOK like owner/repo but aren't — else e.g. "lacks
# read/write access to Spwig/nmem" would key on `read/write` (both re-fragmenting the real target AND
# over-merging unrelated failures onto one prose token).
_TARGET_STOPSET = frozenset({
    "read/write", "and/or", "n/a", "i/o", "tcp/ip", "he/she", "him/her", "his/her",
    "input/output", "yes/no", "on/off", "either/or", "km/h", "w/o", "s/n", "ca/",
})


def _target_specifier(text: str, service: str | None) -> str:
    """The most stable specifier for a boundary: the first repo/owner-path token that is a plausible
    TARGET — skipping prose slash-pairs (read/write) and URL hosts (api.github.com/repos, whose owner
    segment carries a dot) — else the service, else 'unknown'. Lowercased for a stable key."""
    for cand in _REPO_TARGET.findall(text):
        c = cand.lower().removesuffix(".git")
        if c in _TARGET_STOPSET:
            continue
        owner = c.split("/", 1)[0]
        if "." in owner:            # URL host (api.github.com/…) — not a repo owner
            continue
        return c
    return service or "unknown"


def _boundary_key(lesson: dict, action_type: str) -> str:
    """Map a distilled capability_gap failure to a coarse, stable capability-boundary tag — stable
    across the DIFFERENT workaround actions the agent hops between for one wall.
    Vocabulary: ``auth:<target>`` | ``fs:outside-roots`` | ``net:unreachable`` |
    ``missing:<target>`` | ``cap:<target|action>``. Pure — no I/O, unit-tested."""
    text = f"{lesson.get('reason_failed', '')} {lesson.get('preventative_rule', '')}".lower()
    service = next((s for s in _BOUNDARY_SERVICES if s in text), None)
    # T132: a no-auth internal tool cannot hit an auth/net/fs wall — the LLM-distilled lesson just
    # confabulated "needs a credential/permission" over a not-found/bad-arg. Skip the structural
    # families for it; fall through to missing:/cap: (a genuinely-absent tool still gives up honestly,
    # without the credential framing that seeds the confabulation).
    no_auth = _is_no_auth_tool(action_type)
    if not no_auth and any(m in text for m in _AUTH_MARKERS):
        return f"auth:{_target_specifier(text, service)}"
    if not no_auth and any(m in text for m in _FS_MARKERS):
        return "fs:outside-roots"
    if not no_auth and any(m in text for m in _NET_MARKERS):
        return "net:unreachable"
    if any(m in text for m in _MISSING_MARKERS):
        return f"missing:{_target_specifier(text, service)}"
    # No recognised boundary marker: prefer a repo/service target over the (action-fragmenting)
    # action_type so a target hit by many actions still collapses to one boundary.
    spec = _target_specifier(text, service)
    return f"cap:{spec}" if spec != "unknown" else f"cap:{_norm_action(action_type)}"


def _structural_boundary(lesson: dict) -> bool:
    """T123 v2 slice 2: does this failure carry a HARD structural boundary signal (auth/permission,
    network, outside-roots) — a wall where retrying the same way cannot help — REGARDLESS of how the
    LLM classifier bucketed it? MISSING (404/not-found) is deliberately EXCLUDED (ambiguous: the thing
    may have moved / a different path may work). Pure; unit-tested."""
    text = f"{lesson.get('reason_failed', '')} {lesson.get('preventative_rule', '')}".lower()
    return (any(m in text for m in _AUTH_MARKERS)
            or any(m in text for m in _NET_MARKERS)
            or any(m in text for m in _FS_MARKERS))


# Baseline cap on how many of a goal's recent failure episodes the thrash check scans. The effective
# scan is max(this, giveup_thrash_attempts) so a threshold above the baseline can still be reached.
_THRASH_EPISODE_SCAN = 20
_THRASH_WS = re.compile(r"\s+")
_THRASH_FIELD_SEP = "\x1f"


def _normalize_reason(text: str) -> str:
    """Normalize ONE failure-reason field for same-way grouping: lowercase + whitespace collapsed +
    stripped. Deliberately does NOT drop digits or truncate — an ``HTTP 401`` vs ``404``, an exit code,
    or a distinguishing suffix must stay DISTINCT so two genuinely-different failures never merge into a
    false 'same way'. Under-merging is the safe direction for a give-up trigger (keep trying rather than
    wrongly abandon). Pure; unit-tested. Blank → ''."""
    return _THRASH_WS.sub(" ", (text or "").lower()).strip()


def _episode_reason_key(error_text, verification_reason, actual_outcome) -> str:
    """Compose a failure episode's identity for same-way grouping from its diagnostic fields, each
    normalized and joined so a DIFFERENCE in ANY field keeps episodes DISTINCT — e.g. a distinct
    ``verification_reason`` behind an identical generic ``actual_outcome='Task completed'`` must not be
    merged. All-blank → '' (cannot establish sameness → ignored). Pure; unit-tested."""
    parts = [_normalize_reason(error_text), _normalize_reason(verification_reason),
             _normalize_reason(actual_outcome)]
    return _THRASH_FIELD_SEP.join(parts) if any(parts) else ""


def _leading_same_run(keys) -> int:
    """How many of the MOST-RECENT failures (``keys`` newest-first) share the newest failure's reason —
    the length of the leading run of identical keys. This asks 'is the goal stuck the same way RIGHT
    NOW', not 'did it ever fail the same way N times in the window': a more recent DIFFERENT failure (the
    goal trying something new) breaks the run, so a goal that thrashed then diversified is not flagged.
    A blank newest key → 0 (cannot establish sameness). Pure; unit-tested."""
    head = None
    n = 0
    for k in keys:
        if head is None:
            if not k:
                return 0            # newest failure carries no usable reason
            head = k
        if k == head:
            n += 1
        else:
            break                   # a different (or blank) more-recent-than-this key breaks the run
    return n


async def _is_thrashing(pool, agent_id: str, goal_id) -> bool:
    """T123 v2 slice 3 (corrected 2026-10): is this goal THRASHING — repeatedly failing the SAME way
    (not merely failing OFTEN)?

    Reads the goal's FAILURE EPISODES from ``symbol_episodes`` newest-first and asks whether the LEADING
    RUN of episodes sharing the newest failure's composite reason key (error_text + verification_reason +
    actual_outcome, each normalized) reaches ``giveup_thrash_attempts`` — counting only failures SINCE
    the goal's most recent SUCCESS (an intervening success breaks the run; the cutoff is the success's
    ``(created_at, id)`` so failures sharing its timestamp still count). The old implementation clustered
    ``symbol_failures`` by signature embedding — but that aggregate keys on ``action_type|goal_id`` and
    OVERWRITES the signature on every recurrence while bumping a lifetime ``seen_count``
    (failures.py:108-140); in practice a goal has exactly one such row, so the 'cluster' was the single
    row matching itself and the check reduced to ``seen_count ≥ N`` — failure VOLUME, blind to sameness.
    It therefore fired on three DIFFERENT failures (legitimate strategy diversity) as readily as on three
    identical ones (a live audit measured ~61% of trips on distinct-reason goals). Episodes retain the
    per-attempt reasons the aggregate discards, so they are the correct substrate.

    Intentionally CONSERVATIVE: any differing diagnostic field — or a more-recent different failure, or an
    intervening success — keeps the goal from tripping (keep trying rather than wrongly abandon). Fails
    OPEN to False (no history / missing table → normal remedy)."""
    attempts = int(config.settings.giveup_thrash_attempts)
    scan = max(int(_THRASH_EPISODE_SCAN), attempts)   # ensure a high threshold is still reachable
    try:
        rows = await pool.fetch(
            """
            WITH last_success AS (
                SELECT created_at, id FROM symbol_episodes
                WHERE goal_id = $1 AND ($2::text = '' OR owner_agent = $2)
                  AND status = 'success'
                ORDER BY created_at DESC, id DESC LIMIT 1)
            SELECT e.error_text, e.verification_reason, e.actual_outcome
            FROM symbol_episodes e LEFT JOIN last_success s ON TRUE
            WHERE e.goal_id = $1 AND ($2::text = '' OR e.owner_agent = $2)
              AND e.status IN ('failure', 'error')
              AND (s.created_at IS NULL OR (e.created_at, e.id) > (s.created_at, s.id))
            ORDER BY e.created_at DESC, e.id DESC
            LIMIT $3
            """,
            goal_id, agent_id or "", int(scan))
    except Exception:  # noqa: BLE001 — fail open: no history / missing table → not thrashing
        return False
    keys = [_episode_reason_key(r["error_text"], r["verification_reason"], r["actual_outcome"])
            for r in rows]
    return _leading_same_run(keys) >= attempts


async def _give_up_or_shelve(pool, agent_id: str, goal_id, boundary_key: str, lesson: dict) -> str:
    """Boundary exhausted → v2 SHELVE (reversible, scout-reopenable) if giveup_v2_enabled, else v1
    ABANDON (terminal). Single dispatch point so every give-up trigger shares the action choice."""
    if config.settings.giveup_v2_enabled:
        return await _shelve_boundary(pool, agent_id, goal_id, boundary_key, lesson)
    return await _give_up_boundary(pool, agent_id, goal_id, boundary_key, lesson)


async def _record_boundary_topic(pool, agent_id: str, goal_id, boundary_key: str) -> str:
    """Read the failing goal's STABLE topic anchor + record it for producer suppression (shared by
    the v1 abandon path and the v2 shelf path). Returns the objective (for logging). Best-effort."""
    from . import giveup
    topic_emb, objective = None, ""
    try:
        grow = await pool.fetchrow(
            "SELECT source_ref, objective FROM symbol_goals "
            "WHERE id=$1 AND ($2::text='' OR owner_agent=$2)", goal_id, agent_id or "")
        if grow is not None:
            sr = grow["source_ref"]
            if isinstance(sr, str):
                sr = json.loads(sr) if sr else {}
            topic_emb = (sr or {}).get("target_emb")
            objective = grow["objective"] or ""
    except Exception as e:  # noqa: BLE001
        log.debug("give-up: could not read goal %s topic anchor: %s", goal_id, e)
    if topic_emb:
        await giveup.record_giveup_topic(
            pool, owner=agent_id, boundary_key=boundary_key, topic_emb=topic_emb,
            objective=objective, ttl_days=int(config.settings.capability_giveup_ttl_days),
            dedup_similarity=float(config.settings.capability_giveup_topic_similarity),
            per_boundary_cap=int(config.settings.capability_giveup_topics_per_boundary))
    return objective


async def _shelve_boundary(pool, agent_id: str, goal_id, boundary_key: str, lesson: dict) -> str:
    """T123 v2: boundary exhausted → SHELVE (reversible) instead of abandon. Record the topic for
    producer suppression, then park the goal at plan_state='shelved' (non-eligible but reversible),
    stamping the boundary + the registry generation at shelve-time so the scout can detect a later
    environment change. NOT terminal — the scout un-shelves it when a new capability appears; a
    success then fully clears the boundary. Best-effort; never raises."""
    from .viz_events import viz_emit
    await _record_boundary_topic(pool, agent_id, goal_id, boundary_key)
    try:
        from . import planning
        gen = await planning.registry_generation(pool, agent_id or None)
    except Exception:  # noqa: BLE001
        gen = 0
    try:
        # Park a still-live goal (not achieved/abandoned/in-flight) — parking a 'failed' goal too, so
        # the wrong-strategy reopen can't re-dispatch it into the churn.
        await pool.execute(
            "UPDATE symbol_goals SET plan_state='shelved', "
            "source_ref = COALESCE(source_ref,'{}'::jsonb) || jsonb_build_object("
            "  'shelved_boundary', $3::text, 'shelved_at_gen', $4::int, 'shelved_at', to_jsonb(NOW())), "
            "updated_at=NOW() "
            "WHERE id=$1 AND ($2::text='' OR owner_agent=$2) "
            "  AND status IN ('pending','active','decomposed','failed')",
            goal_id, agent_id or "", boundary_key, int(gen))
    except Exception as e:  # noqa: BLE001
        log.debug("give-up: goal %s shelve failed: %s", goal_id, e)
    log.info("give-up v2: capability boundary %r exhausted — topic suppressed, goal %s SHELVED "
             "(reversible; scout reopens on env change) (T123)", boundary_key, goal_id)
    try:
        await viz_emit("goal.boundary_shelved", {"goal_id": goal_id, "boundary": boundary_key})
    except Exception:  # noqa: BLE001
        pass
    return f"boundary_shelved:{boundary_key}"


async def _give_up_boundary(pool, agent_id: str, goal_id, boundary_key: str, lesson: dict) -> str:
    """v1: Boundary exhausted → record the topic, stamp + ABANDON the goal (terminal, only if already
    failed — mirrors ``_abandon``'s retry-exhaustion guard), surface once. Best-effort; never raises.
    (v2's `_shelve_boundary` supersedes this on the auto path when giveup_v2_enabled.)"""
    from .viz_events import viz_emit
    await _record_boundary_topic(pool, agent_id, goal_id, boundary_key)
    try:
        await pool.execute(
            "UPDATE symbol_goals SET source_ref = COALESCE(source_ref,'{}'::jsonb) || "
            "jsonb_build_object('exhausted_boundary', $3::text), updated_at=NOW() "
            "WHERE id=$1 AND ($2::text='' OR owner_agent=$2)", goal_id, agent_id or "", boundary_key)
        abrow = await pool.fetchrow(
            "UPDATE symbol_goals SET status='abandoned', resolved_at=NOW(), updated_at=NOW() "
            "WHERE id=$1 AND status='failed' AND ($2::text='' OR owner_agent=$2) RETURNING id",
            goal_id, agent_id or "")
        if abrow is not None:
            from .goals import resolve_goal
            # Already 'abandoned' (atomic UPDATE above); resolve_goal is only for viz + parent
            # propagation. require_status=('abandoned',) bypasses the T070 terminal guard (T070 fix).
            await resolve_goal(pool, goal_id, "abandoned", owner_agent=(agent_id or None),
                               credit_procedures=False, require_status=("abandoned",))
    except Exception as e:  # noqa: BLE001
        log.debug("give-up: goal %s abandon/stamp failed: %s", goal_id, e)
    log.info("give-up: capability boundary %r exhausted — topic suppressed, goal %s terminated (T123)",
             boundary_key, goal_id)
    try:
        await viz_emit("goal.boundary_giveup", {"goal_id": goal_id, "boundary": boundary_key})
    except Exception:  # noqa: BLE001 — a viz hiccup must not mask the give-up as an error
        pass
    return f"boundary_exhausted:{boundary_key}"


class RemedyLLMUnavailable(Exception):
    """A remedy-path LLM call failed at transport/parse level (timeout, connection, HTTP error, or a
    malformed/non-object response) — i.e. NO usable answer came back. This is NOT a substantive
    'no workaround / no plan' result, so a caller must surface it as ``error`` (a non-attempt), NEVER
    record it as a ``capability_gap``. Both ``apply_remedy`` and ``apply_capability_remedy`` wrap their
    body in ``except Exception → "error"``, so raising this from the LLM helpers routes a transient
    outage to ``error``. That matters for the §6.4 competence drive: its backoff treats ``error`` as a
    non-attempt (I5) and ``capability_gap`` as a real attempt, so misclassifying an LLM blip as a gap
    would accrue exponential futility and suppress a capability's improvement for hours."""

_WORKAROUND_SCHEMA = {
    "type": "object",
    "properties": {
        "has_workaround": {"type": "boolean"},
        "capability": {"type": "string"},
        "objective": {"type": "string"},
    },
    "required": ["has_workaround"],
}


async def apply_remedy(
    pool, embedder, *, backends, model, agent_id: str, goal_id, action_type: str,
    failure_class: str, remedy: str, lesson: dict, timeout_s: float = 8.0,
    boundary_key: str | None = None,
) -> str:
    """Act on ``remedy`` for ``goal_id``. Returns a short outcome tag. Never raises.

    ``boundary_key`` (optional): when the caller already holds the unified boundary tag (the execution
    kernel's ``blocker.reason_class``, made byte-identical to ``_boundary_key`` via the injected
    boundary classifier), pass it so the give-up counter + producer suppression key on EXACTLY that tag
    instead of re-deriving it from the lesson text. Omitted → the existing ``_boundary_key(lesson,
    action_type)`` derivation (byte-identical to today for every current caller)."""
    if not config.settings.postmortem_remedy_goals:
        return "disabled"
    # Defense-in-depth (codex P1): a governance/policy block is NEVER a capability gap to
    # acquire around — regardless of the `remedy` passed. Stage A forces failure_class=
    # policy_blocked; guard again here so a direct caller can't reach workaround/acquisition
    # by passing remedy='capability_gap' with a governance class.
    if failure_class == "policy_blocked":
        return "surfaced"
    if goal_id is None:
        return "no_goal"          # drive-sourced episode — no goal to mutate
    try:
        # T123 lever B (a)+v2(slice 2): BOUNDARY FUTILITY, counted on ENTRY, INDEPENDENT of the
        # classifier's remedy. Every capability_gap remedy is a real failure against a boundary
        # (apply_remedy only runs on a FAILED episode; a successful workaround never re-enters); and
        # (giveup_structural_override) ANY failure whose reason carries a HARD structural signal
        # (403/401/token/DNS/outside-roots) is ALSO a boundary — even one the LLM mislabeled
        # retry_differently ('look elsewhere'), the token-as-capability zombie loop. The live fixation
        # never dead-ends (it hops workarounds web_fetch→repo_search→…), so counting only dead-end
        # OUTCOMES never accrued. Past capability_giveup_attempts → give up (shelve v2 / abandon v1),
        # OVERRIDING the classifier's remedy, instead of minting the next futile attempt.
        giveup_on = config.settings.capability_giveup_enabled
        giveup_limit = int(config.settings.capability_giveup_attempts)
        if giveup_on and giveup_limit > 0:
            # RESPECT_POLICY is a governance denial — surface only, NEVER give up / acquire around it,
            # even if its text carries auth markers ("forbidden"/"not authorized"). policy_blocked is
            # already short-circuited above; this keeps a mislabeled governance remedy out too.
            # A caller-SUPPLIED structural boundary_key (auth/fs/net — the execution kernel's unified
            # blocker tag) counts as structural even when the lesson TEXT lacks the marker phrase (e.g. a
            # net:unreachable blocker whose raw_lesson is just "exited with code 1", DNS only in evidence)
            # — else the boundary would never accrue and never shelve (codex). Respects the same gate.
            _bk_fam = (boundary_key or "").split(":", 1)[0]
            _struct_fam = _bk_fam in ("auth", "fs", "net")
            # T132: a no-auth internal tool (my_goals, memory_search, …) cannot hit an auth/net/fs
            # wall. If the kernel's fallback classifier (or a confabulated lesson) tagged one as such,
            # DROP that structural signal so it never accrues a boundary counter or suppresses the
            # tool's topic under a phantom "credential" wall. A genuine missing-capability gap is
            # untouched (its key is missing:/cap:, and remedy==CAPABILITY_GAP still gives up honestly).
            _struct_signal = _structural_boundary(lesson)
            if _is_no_auth_tool(action_type) and (_struct_fam or _struct_signal):
                boundary_key = None       # re-derive a benign key downstream (never auth:/fs:/net:)
                _struct_fam = _struct_signal = False
            is_boundary = remedy != RESPECT_POLICY and (
                remedy == CAPABILITY_GAP
                or (config.settings.giveup_structural_override
                    and (_struct_signal or _struct_fam)))
            # T123 v2 slice 3: THRASHING — a retry_differently that isn't structural but is the SAME
            # failure repeated ('new param ≠ new strategy'). Only checked when not already a boundary
            # (avoids the query on the common path) and only for a goal with history.
            via_thrash = False
            if (not is_boundary and remedy != RESPECT_POLICY and goal_id is not None
                    and config.settings.giveup_thrash_detect
                    and await _is_thrashing(pool, agent_id, goal_id)):
                is_boundary = via_thrash = True
            if is_boundary:
                from . import giveup
                # A thrash give-up has no stable CAPABILITY target (the agent hops action_types), so a
                # _boundary_key would fragment to a different cap:<action> each hop and never accrue —
                # key it on the GOAL instead. A capability/structural boundary keeps its derived key.
                bkey = (f"thrash:{goal_id}" if via_thrash
                        else (boundary_key or _boundary_key(lesson, action_type)))
                try:
                    count = await giveup.record_boundary_failure(
                        pool, owner=agent_id, boundary_key=bkey)
                except Exception:  # noqa: BLE001 — fail open: give-up must never break the pass
                    count = 0
                if count >= giveup_limit:
                    return await _give_up_or_shelve(pool, agent_id, goal_id, bkey, lesson)
        if remedy == ABANDON:
            return await _abandon(pool, goal_id, agent_id)
        if remedy == RETRY:
            return await _retry_differently(pool, goal_id, agent_id, lesson)
        if remedy == CAPABILITY_GAP:
            # Below the give-up threshold: try to sidestep the gap (boundary already counted above).
            wa = await _maybe_workaround(
                pool, embedder, backends=backends, model=model, agent_id=agent_id,
                goal_id=goal_id, lesson=lesson, timeout_s=timeout_s)
            # No owned workaround → Phase C: reason the acquisition chain (worth-it gated,
            # inert). Self-gates on capability_acquisition_enabled (off → recorded gap only).
            if wa == "capability_gap" and config.settings.capability_acquisition_enabled:
                wa = await _acquire_capability(
                    pool, embedder, backends=backends, model=model, agent_id=agent_id,
                    goal_id=goal_id, lesson=lesson, timeout_s=timeout_s)
            return wa
        return "surfaced" if remedy == RESPECT_POLICY else "noop"
    except RemedyLLMUnavailable as e:
        # TRANSIENT (timeout/transport/parse) — a non-attempt, not a real 'nothing to do'. Distinct
        # from a deterministic failure so the postmortem caller can RETRY the (unchanged) episode
        # without looping forever on a poison row (T073 / review Finding 1). apply_capability_remedy
        # keeps its own "error" contract (competence backoff) — a separate function, untouched.
        log.info("apply_remedy(%s) transient LLM outage for goal %s: %s", remedy, goal_id, e)
        return "transient_error"
    except Exception as e:  # noqa: BLE001 — a remedy must never break the distillation pass
        # DETERMINISTIC failure (a bug/poison row): surface as "error" but let the caller RETIRE the
        # episode (stamp) so it can't re-distill+re-remedy every cycle unboundedly (review Finding 1).
        log.warning("apply_remedy(%s) failed for goal %s: %s", remedy, goal_id, e)
        return "error"


# ── in-moment blocker remedy (execution-kernel terminal Blocker → the SAME remedy, at resolution) ────
# blocker.reason_class family → the postmortem failure_class (remedy is then REMEDY_FOR_CLASS[fc], so the
# in-moment path and the offline distiller dispatch IDENTICALLY). `missing:`/`capability-gap` →
# missing_capability; auth/fs → external_precondition; net → transient_infra; thrash/unverified →
# wrong_strategy. A governance block short-circuits to policy_blocked upstream (block_kind).
_BLOCKER_CLASS = {
    "auth": "external_precondition",
    "fs": "external_precondition",
    "net": "transient_infra",
    "missing": "missing_capability",
    "cap": "missing_capability",           # _boundary_key emits cap:<target|action> for an unowned capability
    "capability-gap": "missing_capability",
    "thrash": "wrong_strategy",
    "unverified": "wrong_strategy",
}


def _blocker_lesson(blocker: dict) -> dict:
    what = str((blocker or {}).get("what_would_unblock") or "")
    raw = str((blocker or {}).get("raw_lesson") or "")
    rc = str((blocker or {}).get("reason_class") or "")
    return {"reason_failed": (raw or what or rc)[:300],
            "preventative_rule": what[:300], "recovery_action": what[:300]}


def blocker_to_remedy(blocker: dict, block_kind: str | None = None) -> tuple[str, str, dict]:
    """Map an execution-kernel terminal ``Blocker`` (dict) → ``(failure_class, remedy, lesson)`` for
    ``apply_remedy``. Pure + deterministic (unit-testable, no I/O). Reuses ``REMEDY_FOR_CLASS`` (the
    offline distiller's table) so the in-moment and offline paths choose the SAME remedy for a class.
    A governance block is forced to ``policy_blocked``/``respect_policy`` regardless of reason_class."""
    from .postmortem import REMEDY_FOR_CLASS
    blocker = blocker or {}
    lesson = _blocker_lesson(blocker)
    # Governance provenance: EITHER input identifying governance forces respect_policy, so a DENIED
    # action is surfaced (never acquired around) — a non-governance arg must not mask the blocker's own
    # governance block_kind, nor vice-versa (codex).
    if block_kind == "governance" or blocker.get("block_kind") == "governance":
        return "policy_blocked", RESPECT_POLICY, lesson
    rc = str(blocker.get("reason_class") or "")
    fam = rc.split(":", 1)[0] if ":" in rc else rc
    fc = _BLOCKER_CLASS.get(fam, "wrong_strategy")
    return fc, REMEDY_FOR_CLASS.get(fc, RETRY), lesson


async def apply_blocker_remedy(pool, embedder, *, backends, model, agent_id: str, goal_id,
                               blocker: dict, action_type: str, block_kind: str | None = None,
                               episode_id: int | None = None,
                               write_lesson: bool = True) -> tuple[str, bool]:
    """In-moment counterpart to the offline distiller for a terminal execution-kernel Blocker: map the
    blocker → remedy, (optionally) persist the DETERMINISTIC failure lesson so learning parity holds
    without the offline LLM pass (the blocker's ``what_would_unblock`` IS a distilled preventative
    rule), then ``apply_remedy`` keyed on the blocker's already-unified ``reason_class``.

    Returns ``(tag, lesson_persisted)``: ``tag`` is apply_remedy's outcome (a ``boundary_shelved:``
    prefix means a give-up fired — the caller may then partially discharge the drive); ``lesson_persisted``
    is True when the distilled lesson was written OR there was nothing to write (write_lesson off /
    failure memory off), and False when a write was ATTEMPTED but failed — so the caller can leave the
    episode un-retired for the offline path (matching the distiller's persist-before-stamp rule).
    ``episode_id`` is threaded into ``record_failure`` so a new distilled lesson can supersede an older
    one (``_UPSERT_SQL`` establishes recency by episode id). Never raises."""
    lesson_persisted = True
    try:
        # Honor the postmortem MODE exactly as the offline distiller does: only 'active' writes lessons
        # + applies remedies ('off' = no-op; 'canary' = observe-only, no write). Do nothing and signal
        # no-persist so the caller does NOT retire the episode — leaving it for a later active cycle (codex).
        if config.settings.postmortem_mode != "active":
            return "disabled_mode", False
        fc, rem, lesson = blocker_to_remedy(blocker, block_kind)
        # Only forward a TARGET-QUALIFIED boundary tag (e.g. auth:github, net:unreachable, cap:render).
        # A GENERIC class like "capability-gap" (no target) would merge UNRELATED failures onto one
        # owner-wide counter and shelve a new capability's first failure prematurely — pass None so
        # apply_remedy derives an action/target-qualified key via _boundary_key instead (codex).
        _rc = str((blocker or {}).get("reason_class") or "")
        bkey = _rc if (":" in _rc and _rc.split(":", 1)[1].strip()) else None
        if write_lesson and config.settings.failure_memory_enabled:
            lesson_persisted = False
            try:
                from . import failures
                lesson_persisted = bool(await failures.record_failure(
                    pool, embedder, action_type=action_type, goal_id=goal_id,
                    # The signature is EMBEDDED for analogical retrieval (find_analogous_failures) and the
                    # upsert replaces the raw outcome signature — so carry the substantive explanation
                    # (reason_failed = raw_lesson/what_would_unblock), not just the coarse boundary key,
                    # or retrieval loses the evidence that distinguishes failures (codex).
                    failure_signature=(f"{action_type} for goal {goal_id}: "
                                       f"{lesson['reason_failed'][:160] or bkey or fc}"),
                    reason_failed=lesson["reason_failed"], recovery_action=lesson["recovery_action"],
                    preventative_rule=lesson["preventative_rule"], failure_class=fc, remedy=rem,
                    episode_id=episode_id, agent_id=agent_id or "", distilled=True, bump_seen=False))
            except Exception as e:  # noqa: BLE001 — lesson write is best-effort
                log.debug("apply_blocker_remedy: lesson write failed for goal %s: %s", goal_id, e)
                lesson_persisted = False
        tag = await apply_remedy(
            pool, embedder, backends=backends, model=model, agent_id=agent_id, goal_id=goal_id,
            action_type=action_type, failure_class=fc, remedy=rem, lesson=lesson, boundary_key=bkey)
        return tag, lesson_persisted
    except Exception as e:  # noqa: BLE001 — a remedy must never break the outcome path
        log.warning("apply_blocker_remedy failed for goal %s: %s", goal_id, e)
        return "error", lesson_persisted


async def _goal_status(pool, goal_id, agent_id: str) -> str | None:
    row = await pool.fetchrow(
        "SELECT status FROM symbol_goals WHERE id=$1 AND ($2::text='' OR owner_agent=$2)",
        goal_id, agent_id or "")
    return row["status"] if row else None


async def _abandon(pool, goal_id, agent_id: str) -> str:
    """Abandon ONLY a goal that already failed its plain retries — the retry exhaustion is the
    corroboration, so one 'goal_ill_posed' classification can't prematurely kill a live goal.
    ATOMIC (codex P2, no TOCTOU): flip status in one UPDATE gated on status='failed' so a
    concurrent reopen can't be clobbered; then re-affirm via resolve_goal (idempotent — already
    'abandoned', and a reopen requires 'failed', so nothing can intervene) for its viz + parent
    progress propagation."""
    row = await pool.fetchrow(
        "UPDATE symbol_goals SET status='abandoned', resolved_at=NOW(), updated_at=NOW() "
        "WHERE id=$1 AND status='failed' AND plan_state <> 'shelved' "
        "AND ($2::text='' OR owner_agent=$2) RETURNING id",
        goal_id, agent_id or "")
    if row is None:
        return "abandon_deferred"     # gone, not-failed, shelved (T123 v2), or concurrently changed
    from .goals import resolve_goal
    # This goal is ALREADY 'abandoned' (our atomic UPDATE above); resolve_goal is called ONLY for its
    # viz emit + parent-progress propagation. Pass require_status=('abandoned',) so it bypasses the
    # T070 unconditional terminal guard (which would otherwise no-op the notify on the terminal row).
    await resolve_goal(pool, goal_id, "abandoned", owner_agent=(agent_id or None),
                       credit_procedures=False, require_status=("abandoned",))
    log.info("remedy: abandoned goal %s (goal_ill_posed, retries exhausted)", goal_id)
    return "abandoned"


# Merge a re-plan counter + the distilled lesson into source_ref.postmortem, atomically, and
# reopen the goal — only while under the re-plan cap and only for a FAILED goal.
# LANE-PRESERVING (B.3): a drive-dispatched goal (plan_state 'none') reopens back to (pending, none)
# so it re-enters the SAME dispatchable lane it was pursued in; a planned goal (plan_state 'failed',
# i.e. it was 'executing') reopens to (active, assessing) for a re-plan. Forcing everything to
# 'assessing' would strand drive goals in a planning lane they may have no registry for.
# T034: the status MUST match the lane. assess_and_defer_goals (the only re-plan driver) selects
# status IN ('active','decomposed','pursuing'), so the planned lane reopens to 'active' — reopening
# it to 'pending' produced (pending, assessing), a state NO selector admits (decompose wants
# plan_state='none'; assess wants an active-set status), stranding every re-planned goal forever.
_REOPEN_SQL = """
UPDATE symbol_goals
SET status = CASE WHEN plan_state = 'none' THEN 'pending' ELSE 'active' END,
    plan_state = CASE WHEN plan_state = 'none' THEN 'none' ELSE 'assessing' END,
    attempts = 0, resolved_at = NULL,
    source_ref = COALESCE(source_ref, '{}'::jsonb) || jsonb_build_object(
        'postmortem', COALESCE(source_ref->'postmortem', '{}'::jsonb) || jsonb_build_object(
            'replan_count', COALESCE((source_ref->'postmortem'->>'replan_count')::int, 0) + 1,
            'preventative_rule', $3::text, 'recovery_action', $4::text)),
    updated_at = NOW()
WHERE id = $1 AND ($2::text = '' OR owner_agent = $2) AND status = 'failed'
  AND plan_state <> 'shelved'                 -- T123 v2: never un-shelve a deliberately-parked goal
  AND COALESCE((source_ref->'postmortem'->>'replan_count')::int, 0) < $5
RETURNING id
"""

# Non-terminal goal: just stash the lesson so the planner's NEXT attempt sees it (no reopen).
_STASH_LESSON_SQL = """
UPDATE symbol_goals
SET source_ref = COALESCE(source_ref, '{}'::jsonb) || jsonb_build_object(
        'postmortem', COALESCE(source_ref->'postmortem', '{}'::jsonb) || jsonb_build_object(
            'preventative_rule', $3::text, 'recovery_action', $4::text)),
    updated_at = NOW()
WHERE id = $1 AND ($2::text = '' OR owner_agent = $2) AND status <> 'failed'
RETURNING id
"""


async def _retry_differently(pool, goal_id, agent_id: str, lesson: dict) -> str:
    status = await _goal_status(pool, goal_id, agent_id)
    if status is None:
        return "goal_gone"
    prev = lesson.get("preventative_rule", "") or ""
    rec = lesson.get("recovery_action", "") or ""
    cap = int(config.settings.postmortem_replan_max)
    if status == "failed":
        row = await pool.fetchrow(_REOPEN_SQL, goal_id, agent_id or "", prev, rec, cap)
        if row is not None:
            log.info("remedy: reopened failed goal %s for lesson-informed re-plan", goal_id)
            return "reopened"
        return "retry_exhausted"      # failed AND at the re-plan cap → stays failed
    await pool.execute(_STASH_LESSON_SQL, goal_id, agent_id or "", prev, rec)
    return "lesson_stashed"           # still live — its existing retries carry the lesson


async def _maybe_workaround(
    pool, embedder, *, backends, model, agent_id: str, goal_id, lesson: dict,
    timeout_s: float,
) -> str:
    """Try to sidestep a capability gap with an alternative OWNED capability (LLM-judged).
    Emits a workaround sub-goal if one exists; else leaves it a capability_gap (Phase C)."""
    from .planning import live_descriptors
    descriptors = await live_descriptors(pool, agent_id or None)
    if not descriptors:
        return "capability_gap"       # nothing owned to work around with → real gap
    grow = await pool.fetchrow(
        "SELECT objective FROM symbol_goals WHERE id=$1 AND ($2::text='' OR owner_agent=$2)",
        goal_id, agent_id or "")
    if grow is None:
        return "goal_gone"
    objective = grow["objective"]
    caps = ", ".join(str(d.get("name") or "") for d in descriptors if d.get("name"))
    proposal = await _workaround_llm(
        objective, lesson, caps, backends=backends, model=model, timeout_s=timeout_s)
    if not proposal or not proposal.get("has_workaround"):
        return "capability_gap"
    cap_name = (proposal.get("capability") or "").strip()
    new_obj = (proposal.get("objective") or "").strip() or objective
    if not cap_name or cap_name not in caps.split(", "):
        return "capability_gap"       # empty (codex P2) or unowned capability → not a real workaround
    from .goals import create_goal
    sub = await create_goal(
        pool, embedder, objective=new_obj, priority=0.5, parent_id=goal_id,
        source_type="workaround",
        source_ref={"capability": cap_name, "from_goal": goal_id,
                    "reason": lesson.get("reason_failed", "")[:200]},
        owner_agent=(agent_id or None))
    if sub == -1:
        return "workaround_depth_capped"
    log.info("remedy: workaround sub-goal %s for goal %s via owned capability '%s'",
             sub, goal_id, cap_name)
    return f"workaround:{cap_name}"


# ── Phase C — capability acquisition (Stage C emit + Stage D worth-it) ───────────

_ACQUIRE_SCHEMA = {
    "type": "object",
    "properties": {
        "missing_capability": {"type": "string"},
        "chain": {"type": "array", "items": {"type": "object", "properties": {
            "capability": {"type": "string"},
            "method": {"type": "string", "enum": ["compose", "learn", "request-owner", "self-install"]},
            "risk": {"type": "string", "enum": ["read_only", "mutating", "high_risk"]},
            "spends_money": {"type": "boolean"},
        }, "required": ["capability"]}},
    },
    "required": ["missing_capability"],
}

_RISK_FACTOR = {"high_risk": 3.0, "mutating": 2.0, "read_only": 1.0}


def _auto_execute_ok(steps: list) -> bool:
    """Phase C.2 auto-execute contract (§8) — a chain may release to a dispatchable state
    (skipping per-instance approval) ONLY if ALL hold: auto_execute is on, the allowlist is
    non-empty, EVERY step's capability is on it, EVERY step is <= MUTATING (no high_risk), and
    NO step spends money. Fail any → the whole chain stays awaiting_approval. Chain-level, not
    per-step: you never auto-run half a chain that ends in a gated step. NOTE even a released
    goal's actual actuator still rides the autonomy gate (READ_ONLY default) — this is the
    FIRST of two gates, not the only one."""
    if not config.settings.capability_acquisition_auto_execute:
        return False
    allow = {x.strip() for x in (config.settings.capability_acquisition_allowlist or "").split(",")
             if x.strip()}
    if not allow:
        return False
    for s in steps:
        if (s.get("capability") or "").strip() not in allow:
            return False
        if (s.get("risk") or "high_risk") not in ("read_only", "mutating"):
            return False
        if s.get("spends_money"):
            return False
    return True


async def _acquire_capability(
    pool, embedder, *, backends, model, agent_id: str, goal_id, lesson: dict, timeout_s: float,
) -> str:
    """Stage C+D: name the missing capability + its prerequisite chain, worth-it gate it, and
    emit the chain as INERT acquisition sub-goals (plan_state='awaiting_approval'). Nothing here
    executes an acquisition — that rides the autonomy gate + allowlist (Phase C.2). Re-emit
    guarded (a goal with a live acquisition child doesn't re-emit)."""
    # Re-emit guard (codex P2): only a LIVE acquisition child suppresses re-emission — a
    # terminal (achieved/failed/abandoned) child must NOT permanently block a fresh attempt.
    existing = await pool.fetchval(
        "SELECT 1 FROM symbol_goals WHERE parent_id=$1 AND source_type='acquisition' "
        "AND status IN ('pending','active','decomposed','pursuing') "
        "AND ($2::text='' OR owner_agent=$2) LIMIT 1",
        goal_id, agent_id or "")
    if existing:
        return "acquisition_pending"
    grow = await pool.fetchrow(
        "SELECT objective, priority FROM symbol_goals WHERE id=$1 AND ($2::text='' OR owner_agent=$2)",
        goal_id, agent_id or "")
    if grow is None:
        return "goal_gone"
    plan = await _acquire_llm(grow["objective"], lesson, backends=backends, model=model,
                             timeout_s=timeout_s)
    if not plan or not (plan.get("missing_capability") or "").strip():
        return "capability_gap"
    cap = plan["missing_capability"].strip()
    # Phase C.3: collapse near-duplicate names so the Stage-D benefit aggregates across a recurring
    # need (no-op unless capability_acquisition_canonicalize). Used for the tag, benefit, and emit.
    from . import capability_canon
    cap = await capability_canon.canonicalize(pool, embedder, cap, agent_id=agent_id,
                                              backends=backends, model=model, timeout_s=timeout_s)
    chain = [c for c in (plan.get("chain") or [])
             if isinstance(c, dict) and (c.get("capability") or "").strip()]
    chain = chain[:int(config.settings.capability_acquisition_max_depth)]
    # Tag the originating goal so the Stage-D benefit count can see it (source_ref merge).
    await pool.execute(
        "UPDATE symbol_goals SET source_ref = COALESCE(source_ref,'{}'::jsonb) || "
        "jsonb_build_object('capability_needed', $3::text), updated_at=NOW() "
        "WHERE id=$1 AND ($2::text='' OR owner_agent=$2)", goal_id, agent_id or "", cap)
    worth, benefit, cost = await _worth_it(pool, agent_id, cap, chain)
    if not worth:
        log.info("remedy: capability %r NOT worth acquiring (benefit=%.2f / cost=%.2f < %.2f) for goal %s",
                 cap, benefit, cost, float(config.settings.capability_acquisition_cost_ceiling), goal_id)
        return f"not_worth_it:{cap}"
    return await _emit_acquisition_chain(
        pool, embedder, agent_id, cap, chain, priority=(grow["priority"] or 0.5),
        parent_id=goal_id, reason="capability_gap", benefit=benefit, cost=cost)


async def _emit_acquisition_chain(
    pool, embedder, agent_id: str, cap: str, chain: list, *, priority: float,
    parent_id, reason: str, benefit: float = 0.0, cost: float = 0.0,
) -> str:
    """Emit an acquisition chain as goals, applying the C.2 auto-execute contract to pick the
    plan_state (released → 'none', else 'awaiting_approval'). Shared by the goal-failure path
    (_acquire_capability, parent_id=goal) and the competence path (apply_capability_remedy,
    parent_id=None)."""
    from .goals import create_goal
    steps = chain or [{"capability": cap, "method": "request-owner", "risk": "high_risk"}]
    released = _auto_execute_ok(steps)
    ps = "none" if released else "awaiting_approval"
    parent, emitted = parent_id, 0
    for step in steps:
        c = step["capability"].strip()
        sub = await create_goal(
            pool, embedder, objective=f"Acquire capability: {c}",
            priority=priority, parent_id=parent, source_type="acquisition",
            source_ref={"capability": c, "method": step.get("method", "request-owner"),
                        "for_capability": cap, "risk": step.get("risk", "high_risk"),
                        "spends_money": bool(step.get("spends_money", False)),
                        "from_goal": parent_id, "reason": reason, "auto_executed": released},
            owner_agent=(agent_id or None), plan_state=ps)
        if sub == -1:                                   # goal_max_depth hit
            break
        parent, emitted = sub, emitted + 1
    # §5b REQUEST-ACTION: an acquisition parked at awaiting_approval because it needs an EXTERNAL
    # actor (a 'request-owner' step) is exactly a REQUEST — give the otherwise-dead goal an outward
    # voice. Mint a request_action so CommsLoop delegates the capability to a peer that can_do it
    # (§6A resolve_request) and the peer's result discharges competence (5a). Gated + best-effort;
    # inert when off, when the chain auto-released, or when no step needs the owner.
    if (emitted and not released and config.settings.request_action_enabled
            and any((s.get("method") or "") == "request-owner" for s in steps)):
        await _maybe_mint_request(pool, embedder, agent_id, cap, parent_id, reason)
    tag = "released" if released else "emitted"
    log.info("remedy: %s %d acquisition goal(s) for %r (plan_state=%s; reason=%s; benefit=%.2f/cost=%.2f) — parent %s",
             tag, emitted, cap, ps, reason, benefit, cost, parent_id)
    return f"acquisition_{tag}:{cap}:{emitted}"


async def _maybe_mint_request(pool, embedder, agent_id, cap: str, parent_id, reason: str) -> None:
    """Mint a REQUEST-ACTION for a capability the agent can't acquire alone (a 'request-owner'
    acquisition step, slice 5b). The peer that can_do it is resolved in consider_utterance (§6A
    resolve_request) and delivered by the delegation seam (5a); the TaskResult discharges the
    competence pressure. Best-effort — a mint failure never affects the acquisition emit."""
    try:
        from .pending import consider_utterance
        payload = {
            "source": "drive:competence",      # the pressure discharged on task completion (5a)
            "action_type": "request_action",
            "capability": cap,
            "task_type": cap,                   # v1: the capability name is the delegated task_type
            "payload": {"capability": cap, "goal_id": parent_id, "reason": reason},
        }
        await consider_utterance(pool, payload, embedder=embedder,
                                 speech_act="request_action", recipient_kind="peer",
                                 expects="completion")
        log.info("remedy: minted request_action for capability %r (parent %s)", cap, parent_id)
    except Exception as e:  # noqa: BLE001
        log.debug("remedy: request_action mint failed for %r: %s", cap, e)


async def apply_capability_remedy(
    pool, embedder, *, backends, model, agent_id: str, capability: str,
    reason: str = "competence", benefit_floor: float = 0.0, timeout_s: float = 8.0,
) -> str:
    """Capability-first remedy entry point (competence-drive coordination handoff, 2026-09-13).

    The failure-triggered ``apply_remedy`` acts on a FAILED GOAL. This acts on a NAMED CAPABILITY
    (e.g. a competence concern for a weak/low-success capability): improve it WITHOUT a triggering
    goal failure — workaround first (an owned alternative), then acquisition (a prerequisite chain,
    worth-it gated, inert). The drive owns pressure/outcome/backoff (their 4-tuple §2); this owns
    only the convergent ACTION and returns what it did.

    Returns a short outcome tag from the shared vocabulary:
      ``disabled`` | ``pending`` (a live acquisition/workaround for this capability already exists) |
      ``workaround:<cap>`` | ``acquisition_emitted:<cap>:<n>`` | ``acquisition_released:<cap>:<n>`` |
      ``not_worth_it:<cap>`` | ``capability_gap`` (no workaround, acquisition off/none) | ``error``.

    SAFETY: identical gates to the goal path — worth-it (Stage D), the C.2 auto-execute contract,
    and the autonomy gate on any actual actuator. Emits are goal-agnostic (parent_id=None) and
    tagged ``source_ref.reason``. Best-effort; never raises into the drive loop."""
    if not config.settings.postmortem_remedy_goals:
        return "disabled"
    cap = (capability or "").strip()
    if not cap:
        return "no_capability"
    try:
        # Re-emit guard: a live acquisition/workaround already targeting this capability.
        existing = await pool.fetchval(
            "SELECT 1 FROM symbol_goals WHERE source_type IN ('acquisition','workaround') "
            "AND status IN ('pending','active','decomposed','pursuing') "
            "AND ($2::text='' OR owner_agent=$2) "
            "AND (source_ref->>'for_capability' = $1 OR source_ref->>'capability' = $1) LIMIT 1",
            cap, agent_id or "")
        if existing:
            return "pending"
        objective = f"reliably perform the '{cap}' capability"
        lesson = {"reason_failed": f"the '{cap}' capability is unreliable (low success rate); "
                                   f"triggered by {reason}"}
        # 1) Workaround: an owned alternative that does this capability's job.
        from .planning import live_descriptors
        descriptors = await live_descriptors(pool, agent_id or None)
        if descriptors:
            caps = ", ".join(str(d.get("name") or "") for d in descriptors if d.get("name"))
            wa = await _workaround_llm(objective, lesson, caps, backends=backends,
                                       model=model, timeout_s=timeout_s)
            if wa and wa.get("has_workaround"):
                alt = (wa.get("capability") or "").strip()
                if alt and alt in caps.split(", "):
                    from .goals import create_goal
                    sub = await create_goal(
                        pool, embedder, objective=(wa.get("objective") or objective).strip(),
                        priority=0.5, source_type="workaround",
                        source_ref={"capability": alt, "for_capability": cap, "reason": reason},
                        owner_agent=(agent_id or None))
                    if sub != -1:
                        log.info("remedy[competence]: workaround for %r via owned %r (goal %s)",
                                 cap, alt, sub)
                        return f"workaround:{alt}"
        # 2) Acquisition (if enabled + worth it), inert unless the C.2 contract releases it.
        if not config.settings.capability_acquisition_enabled:
            return "capability_gap"
        plan = await _acquire_llm(objective, lesson, backends=backends, model=model,
                                  timeout_s=timeout_s)
        if not plan or not (plan.get("missing_capability") or "").strip():
            return "capability_gap"
        acq = plan["missing_capability"].strip()
        from . import capability_canon                     # Phase C.3: canonicalize (no-op unless on)
        acq = await capability_canon.canonicalize(pool, embedder, acq, agent_id=agent_id,
                                                  backends=backends, model=model, timeout_s=timeout_s)
        chain = [c for c in (plan.get("chain") or [])
                 if isinstance(c, dict) and (c.get("capability") or "").strip()]
        chain = chain[:int(config.settings.capability_acquisition_max_depth)]
        worth, benefit, cost = await _worth_it(pool, agent_id, acq, chain, benefit_floor=benefit_floor)
        if not worth:
            log.info("remedy[competence]: %r NOT worth acquiring (benefit=%.2f/cost=%.2f) for %r",
                     acq, benefit, cost, cap)
            return f"not_worth_it:{acq}"
        return await _emit_acquisition_chain(
            pool, embedder, agent_id, acq, chain, priority=0.5, parent_id=None,
            reason=reason, benefit=benefit, cost=cost)
    except Exception as e:  # noqa: BLE001 — never break the drive loop
        log.warning("apply_capability_remedy(%r) failed: %s", cap, e)
        return "error"


async def _worth_it(pool, agent_id: str, cap: str, chain: list,
                    benefit_floor: float = 0.0) -> tuple[bool, float, float]:
    """Stage D: priority-weighted benefit (active goals needing this capability) vs cost
    (chain depth x max risk x money). Never over-counts benefit (a lower bound), so it never
    over-justifies acquisition. ``benefit_floor`` lets a NON-goal caller (the competence drive,
    whose benefit signal is drive-side — mean_task_success/usage, not goal tags) inject its own
    benefit so acquisition can be justified without a goal-portfolio; the goal count still wins
    when higher."""
    from .goals import ACTIVE_STATUSES
    counted = await pool.fetchval(
        "SELECT COALESCE(SUM(GREATEST(priority, 0.1)), 0) FROM symbol_goals "
        "WHERE status = ANY($1::text[]) AND source_ref->>'capability_needed' = $2 "
        "AND ($3::text='' OR owner_agent=$3)",
        list(ACTIVE_STATUSES) + ["failed"], cap, agent_id or "") or 0.0
    benefit = max(float(counted), float(benefit_floor))
    depth = max(1, len(chain))
    risk = max((_RISK_FACTOR.get(c.get("risk") or "high_risk", 3.0) for c in chain), default=3.0)
    money = 2.0 if any(c.get("spends_money") for c in chain) else 1.0
    cost = depth * risk * money
    ceiling = float(config.settings.capability_acquisition_cost_ceiling)
    return (cost > 0 and (float(benefit) / cost) >= ceiling), float(benefit), float(cost)


async def _acquire_llm(objective, lesson, *, backends, model, timeout_s) -> dict:
    import httpx
    system = (
        "An action failed because the agent lacks a capability, and no owned tool works around it. "
        "Name the ONE missing capability, and the ordered PREREQUISITE CHAIN to obtain it — "
        "leaf-first (the deepest prerequisite the agent would need FIRST). Example: to get an "
        "authenticated-linkedin-session you first need a linkedin-account, which first needs an "
        "email-address. For each step give a method (compose|learn|request-owner|self-install), a "
        "risk (read_only|mutating|high_risk), and whether it spends_money. Be conservative and "
        "honest; keep the chain short. Output JSON only.")
    user = (f"Objective: {objective}\nWhy it failed (no workaround exists): "
            f"{lesson.get('reason_failed','')}\nName the missing capability + prerequisite chain.")
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{backends[0]}/chat/completions",
                json={"model": model,
                      "messages": [{"role": "system", "content": system},
                                   {"role": "user", "content": user}],
                      "temperature": 0.2, "max_tokens": 400,
                      "chat_template_kwargs": {"enable_thinking": False},
                      "response_format": {"type": "json_schema", "json_schema": {
                          "name": "acquisition_plan", "schema": _ACQUIRE_SCHEMA}}},
                timeout=timeout_s)
            resp.raise_for_status()
        content = resp.json()["choices"][0]["message"].get("content", "").strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:]
        data = json.loads(content)
        if not isinstance(data, dict):
            raise RemedyLLMUnavailable("acquisition response was not a JSON object")
        return data
    except RemedyLLMUnavailable:
        raise
    except Exception as e:  # noqa: BLE001 — transport/parse failure is NOT a real gap (I5): surface
        # it so the caller returns "error" (a non-attempt), never a capability_gap from a blip.
        log.warning("acquisition LLM call failed for %r: %s", objective[:60], e)
        raise RemedyLLMUnavailable(str(e)) from e


async def _workaround_llm(objective, lesson, caps, *, backends, model, timeout_s) -> dict:
    import httpx
    system = (
        "An action failed because a capability seemed missing. Decide if the agent can achieve "
        "the SAME objective a different way using ONLY the capabilities it already owns (listed). "
        "Only answer has_workaround=true if a listed capability genuinely applies — do NOT invent "
        "capabilities or assume acquiring new ones. If true, name the exact listed capability and "
        "a concrete objective for it. Output JSON only.")
    user = (f"Objective: {objective}\nWhy the last attempt failed: "
            f"{lesson.get('reason_failed','')}\nCapabilities the agent OWNS: {caps or '(none)'}\n"
            "Is there a workaround using only those?")
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{backends[0]}/chat/completions",
                json={"model": model,
                      "messages": [{"role": "system", "content": system},
                                   {"role": "user", "content": user}],
                      "temperature": 0.2, "max_tokens": 300,
                      "chat_template_kwargs": {"enable_thinking": False},
                      "response_format": {"type": "json_schema", "json_schema": {
                          "name": "workaround", "schema": _WORKAROUND_SCHEMA}}},
                timeout=timeout_s)
            resp.raise_for_status()
        content = resp.json()["choices"][0]["message"].get("content", "").strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:]
        data = json.loads(content)
        if not isinstance(data, dict):
            raise RemedyLLMUnavailable("workaround response was not a JSON object")
        return data
    except RemedyLLMUnavailable:
        raise
    except Exception as e:  # noqa: BLE001 — transport/parse failure is NOT a "no workaround" answer
        # (I5): surface it so the caller returns "error" (a non-attempt), never a capability_gap.
        log.warning("workaround LLM call failed for goal objective %r: %s", objective[:60], e)
        raise RemedyLLMUnavailable(str(e)) from e
