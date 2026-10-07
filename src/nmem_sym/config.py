"""
Central configuration for nmem-sym.

All env-driven configuration lives on a single ``pydantic-settings`` model,
``SymSettings``, exposed as the module-level ``settings`` singleton. Every flag
has ONE canonical name where the env var is exactly ``NMEM_SYM_`` + the field
name upper-cased (no aliases). Read config as ``config.settings.<field>``.

Hardcoded engine constants (activation defaults, plasticity increments, edge-type
sets) stay module-level — they are not env-tunable by design.
"""
import os
from typing import Annotated, Any

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


# ── vLLM backends (dynamic, indexed env) ─────────────────────
# Discovers all NMEM_SYM_VLLM_0, NMEM_SYM_VLLM_1, ... env vars dynamically.
# Kept as a module-level helper so it can seed the `vllm_backends` field's
# default_factory (and so external callers / benchmarks can reuse it).
def _discover_backends() -> list[str]:
    backends = []
    i = 0
    while True:
        url = os.environ.get(f"NMEM_SYM_VLLM_{i}")
        if url is None:
            break
        backends.append(url)
        i += 1
    return backends


# ── Temperament presets (seed the four personality axes) ─────
# A preset selected by `temperament` seeds the four axes; individual env vars
# (NMEM_SYM_CONSCIENTIOUSNESS, ...) override per-axis. See §8b of the 0.9.0 dev-note.
_TEMPERAMENT_PRESETS = {
    "detached":       {"conscientiousness": 0.2, "failure_valence_cost": 0.1, "failure_drive": 0.0,  "self_care_floor": 0.7},
    "conscientious":  {"conscientiousness": 0.8, "failure_valence_cost": 0.3, "failure_drive": 0.3,  "self_care_floor": 0.4},
    "anxious_pleaser":{"conscientiousness": 0.9, "failure_valence_cost": 0.8, "failure_drive": 1.0,  "self_care_floor": 0.1},
    "burnout_prone":  {"conscientiousness": 0.9, "failure_valence_cost": 0.9, "failure_drive": -0.8, "self_care_floor": 0.1},
}
_TEMPERAMENT_AXES = (
    "conscientiousness",
    "failure_valence_cost",
    "failure_drive",
    "self_care_floor",
)

# ── Companion social-drive temperament (C1) ──────────────────────────────────
# The opt-in relational lane (companion_mode) has its OWN temperament: a preset
# (reserved/balanced/warm) selected by `companion_temperament` seeds the full knob
# bundle, and per-knob env vars (NMEM_SYM_COMPANION_WARMTH_INTENSITY, …) override.
# Default preset = "balanced" — the "secure & lightly-present" companion (available
# and warm, never clingy), the healthiest baseline and the safest studio default.
# The knobs are the §2 principles-as-config: WHEN to reach out (initiative_balance,
# baseline_cadence, outreach_substance_threshold, followup_propensity), WHETHER now
# (attunement_sensitivity [deferred], contact_cost, cost_recovery_rate), HOW
# (warmth_intensity, intimacy_pacing, candor_vs_affirmation), NON-RESPONSE
# (backoff_steepness). Presets set the WHOLE bundle so a studio user tunes one dial;
# raw knobs are the advanced override (decision #2). All are [0,1] scalars; the
# consuming slice is noted per field (C1 only RESOLVES + persists them on the
# Relationship — the drive/composer/presence-budget wiring is C2-C4).
_COMPANION_TEMPERAMENT_PRESETS = {
    "reserved": {
        "companion_initiative_balance": 0.2, "companion_baseline_cadence": 0.2,
        "companion_outreach_substance_threshold": 0.7, "companion_followup_propensity": 0.4,
        "companion_attunement_sensitivity": 0.7, "companion_contact_cost": 0.6,
        "companion_cost_recovery_rate": 0.35, "companion_warmth_intensity": 0.3,
        "companion_intimacy_pacing": 0.2, "companion_candor_vs_affirmation": 0.6,
        "companion_backoff_steepness": 0.7,
    },
    "balanced": {  # secure & lightly-present — the default
        "companion_initiative_balance": 0.3, "companion_baseline_cadence": 0.35,
        "companion_outreach_substance_threshold": 0.6, "companion_followup_propensity": 0.6,
        "companion_attunement_sensitivity": 0.7, "companion_contact_cost": 0.4,
        "companion_cost_recovery_rate": 0.5, "companion_warmth_intensity": 0.55,
        "companion_intimacy_pacing": 0.35, "companion_candor_vs_affirmation": 0.55,
        "companion_backoff_steepness": 0.6,
    },
    "warm": {
        "companion_initiative_balance": 0.45, "companion_baseline_cadence": 0.55,
        "companion_outreach_substance_threshold": 0.45, "companion_followup_propensity": 0.8,
        "companion_attunement_sensitivity": 0.7, "companion_contact_cost": 0.25,
        "companion_cost_recovery_rate": 0.6, "companion_warmth_intensity": 0.8,
        "companion_intimacy_pacing": 0.5, "companion_candor_vs_affirmation": 0.5,
        "companion_backoff_steepness": 0.5,
    },
}
_COMPANION_KNOB_AXES = tuple(_COMPANION_TEMPERAMENT_PRESETS["balanced"].keys())


def _companion_preset_from_persona(descriptor: Any) -> str | None:
    """Seed a companion temperament preset from an ABSTRACT persona descriptor (decision #3).

    The descriptor is host-supplied and deliberately un-coupled to where the persona lives
    (a companion persona package): a free-text blurb, or a dict whose values
    are joined into one. A "warm mentor" persona → ``warm``; a "terse analyst" → ``reserved``;
    anything unclear → None (the caller falls back to ``balanced``). Pure keyword heuristic — no
    I/O, no coupling — so the model never depends on the persona's origin; a richer descriptor
    parser can replace this without touching the drive/relationship code.
    """
    if descriptor is None:
        return None
    if isinstance(descriptor, dict):
        text = " ".join(str(v) for v in descriptor.values())
    else:
        text = str(descriptor)
    text = text.lower().strip()
    if not text:
        return None
    warm_cues = ("warm", "mentor", "friend", "companion", "nurtur", "affection",
                 "caring", "playful", "supportive", "gentle")
    reserved_cues = ("terse", "analyst", "formal", "reserved", "professional", "clinical",
                     "concise", "detached", "cool", "matter-of-fact", "no-nonsense")
    if any(cue in text for cue in warm_cues):
        return "warm"
    if any(cue in text for cue in reserved_cues):
        return "reserved"
    return None


def companion_temperament_snapshot() -> dict:
    """The resolved companion temperament (preset name + full knob bundle) as a plain dict.

    This is the snapshot persisted PER-RELATIONSHIP (design §5) so a companion's manner toward a
    person is durable and stays stable even if the global default is later retuned. Reads the live
    ``settings`` at call time."""
    return {"preset": settings.companion_temperament,
            **{axis: getattr(settings, axis) for axis in _COMPANION_KNOB_AXES}}


class SymSettings(BaseSettings):
    """All env-tunable nmem-sym configuration. env var = NMEM_SYM_<FIELD_UPPER>."""

    model_config = SettingsConfigDict(
        env_prefix="NMEM_SYM_",
        extra="ignore",
        case_sensitive=False,
    )

    # ── Database ─────────────────────────────────────────────
    db_dsn: str | None = Field(default=None, description="Postgres DSN for the symbol graph; must be set by caller or env.")

    # ── vLLM triple extraction ───────────────────────────────
    vllm_backends: Annotated[list[str], NoDecode] = Field(
        default_factory=_discover_backends,
        description="Round-robin vLLM backend URLs, discovered from indexed NMEM_SYM_VLLM_0/1/... env vars.",
    )
    vllm_model: str = Field(default="", description="vLLM model name used for triple extraction.")

    # ── Embedding ────────────────────────────────────────────
    embed_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Sentence-transformer model used for node embeddings (384-d).",
    )

    # ── Activation / seed lookup ─────────────────────────────
    seed_candidate_mult: int = Field(default=5, description="find_seed_nodes pulls top_k * this many ANN candidates before re-ranking.")

    # ── Activation trace persistence ─────────────────────────
    trace_persist_enabled: bool = Field(default=True, description="Persist full spreading-activation traces to activation_traces (procedural/interoception/self-model read this).")
    trace_sample_rate: float = Field(default=1.0, description="Fraction of activate() runs whose trace is persisted.")

    # ── Entity resolution ────────────────────────────────────
    normalize_v2: bool = Field(default=False, description="Enable normalize_label v2 dedup key. MUST be enabled atomically with the backfill — see docs/investigation-dedup-analogy-waste.md.")
    cluster_full_rescan_every: int = Field(default=0, description="Every Nth full cycle, re-seed ALL nodes for clustering; 0 disables the periodic full rescan.")
    cluster_knn_k: int = Field(default=20, description="KNN neighbours examined per seed node in find_similar_pairs.")

    # ── Retention / pruning (nightly) ────────────────────────
    retention_enabled: bool = Field(default=True, description="Run nightly status/deadline-aware retention pruning of generative output.")
    retention_batch: int = Field(default=5000, description="Batch size for retention deletes (bounds lock time / WAL).")
    retention_speculative_ttl_days: int = Field(default=21, description="TTL for raw speculative hypotheses.")
    retention_superseded_ttl_days: int = Field(default=14, description="TTL for superseded/disputed hypotheses.")
    retention_grounded_ttl_days: int = Field(default=90, description="TTL for grounded hypotheses (kept long).")
    retention_prediction_resolved_ttl_days: int = Field(default=21, description="TTL for resolved predictions.")
    retention_prediction_pending_grace_days: int = Field(default=7, description="Grace after a pending prediction's deadline before pruning.")
    retention_prediction_pending_ttl_days: int = Field(default=30, description="Fallback created_at TTL for deadline-less pending predictions.")
    retention_analogy_ttl_days: int = Field(default=21, description="TTL for candidate analogies (confirmed kept).")
    retention_coact_stale_days: int = Field(default=30, description="TTL for stale sub-threshold coactivations.")
    retention_pending_utterance_ttl_days: int = Field(default=14, description="TTL before an undelivered candidate utterance is dropped.")
    retention_pending_utterance_delivered_ttl_days: int = Field(default=30, description="Hard-prune TTL for delivered/dropped utterance history.")
    retention_drive_history_ttl_days: int = Field(default=14, description="TTL for drive_history telemetry rows (append-only pressure snapshots, ~35k rows/day; pure viz/analysis, safe to prune).")
    goal_retention_enabled: bool = Field(default=True, description="T072: drain the symbol_goals backlog in nightly run_retention (run_retention prunes hypotheses/predictions/analogies but NEVER goals, so goals grow unbounded — measured 2306 in a reference deployment 2026-09-26, ~1300 terminal + ~1000 open incl. 369 near-dup pending acquisitions). Master flag for THREE additive drains, all gated here: (1) TTL-prune TERMINAL goals (achieved/failed/abandoned) older than retention_goals_ttl_days (batched _delete_batched; FK-safe — goal_plans ON DELETE CASCADE, parent_id ON DELETE SET NULL); (2) abandon_stale_acquisitions — pending awaiting_approval acquisition goals left unapproved past retention_acquisition_stale_days (inert, never auto-run, massively duplicated for one need) → abandoned so they age into (1); (3) collapse_duplicate_goals — merge existing OPEN duplicate goals that predate goal_dedup arming into one canonical survivor (create_goal now dedups NEW mints but the pre-arming backlog persists), abandon-with-provenance (source_ref.merged_into, children re-parented — NOT deleted, auditable/recoverable). The terminal TTL is kept comfortably above goal_dedup_terminal_cooldown_hours (24h) so pruning can't remove the cooldown rows the dedup relies on to suppress the runaway. GRADUATED default-on 2026-10-03: armed + healthy on all 3 reference agents (closure keeps up with minting, no runaway); only acts inside host-invoked run_retention, FK-safe + provenance-preserving.")
    goal_reap_orphaned_enabled: bool = Field(default=True, description="T128: REAP open sub-goals whose PARENT has already terminated (a 'reap gap' — resolve_goal propagates UP via T071 child→parent, and manage_goal cascades DOWN on manual invoke, but nothing auto-cascades DOWN when a parent terminates on its own). Observed in a reference deployment 2026-09-28: of 642 open decomposition/workaround children, 403 (63%) had an already-terminal parent (348 failed / 53 achieved / 2 abandoned) — plan-steps + remedy attempts that OUTLIVED their dead quest, 313 stuck plan_state='planned' (187 >3d old). Dominant backlog driver now that drive_intent minting is contained (lineage+admission gate). When ON (in nightly run_retention), abandon-with-provenance (source_ref.managed={action:reaped}) any OPEN child (status pending/active/decomposed — NOT in-flight 'pursuing') whose parent is terminal and has BEEN terminal for > goal_reap_grace_hours. Grace window because a 'failed' parent can still RECOVER via T071 (a reopened child later succeeds); a parent terminal past the window isn't recovering. EXCLUDES the protected set (source_ref.frame='PROTECT' / source_type='obligation'), same as manage_goal. Batched; owner-scoped; grandchildren drain over subsequent cycles (each level waits the grace, bounded by goal_max_depth). Requires goal_retention_enabled (master). GRADUATED default-on 2026-10-03: armed + healthy on all 3 reference agents (reaps children of terminal parents; grace-windowed, provenance-preserving).")
    goal_reap_grace_hours: int = Field(default=24, ge=1, description="T128: hours a parent goal must have BEEN terminal before reap_orphaned_children abandons its still-open children (keyed on COALESCE(parent.resolved_at, parent.updated_at)). Protects T071 RECOVERY — a 'failed' parent can be lifted back to 'achieved' if a reopened child later succeeds, so we don't reap a just-failed parent's children out from under a possible recovery; a parent terminal for a full day (default) is not recovering. Lower once recovery is confirmed rare. Gated by goal_reap_orphaned_enabled.")
    retention_goals_ttl_days: int = Field(default=7, ge=2, description="T072: TTL for TERMINAL goals (achieved/failed/abandoned) before nightly retention prunes them, keyed on COALESCE(resolved_at, updated_at). Failed-episode LESSONS are distilled into symbol_failures separately and procedure rewards are already applied on the terminal transition, so the goal row itself is just accounting after it ends. Must stay > goal_dedup_terminal_cooldown_hours (24h) — enforced by ge=2 — else pruning removes the recently-terminal rows dedup uses to suppress a re-mint runaway. 7 = keep a week of terminal history; drains the current (≤11d-old) backlog's ≥7d tail immediately then the rest ages out nightly. Gated by goal_retention_enabled.")
    retention_acquisition_stale_days: int = Field(default=7, ge=1, description="T072: days a pending awaiting_approval acquisition goal (source_type='acquisition') may sit unapproved before abandon_stale_acquisitions abandons it (approval-by-neglect — an acquisition surfaced for operator approval that goes unapproved for a week is effectively declined; it's inert either way, never auto-run). Keyed on updated_at, so a re-affirmed/re-surfaced acquisition survives. Gated by goal_retention_enabled.")
    goal_collapse_enabled: bool = Field(default=True, description="T072: SECOND gate for collapse_duplicate_goals specifically (requires goal_retention_enabled too). Split from the master so the two SAFEST drains — terminal-goal TTL prune + stale-acquisition abandon — can be armed and verified FIRST, then the OPEN-duplicate collapse (the highest-judgment drain, it merges live open goals) armed in a second step. GRADUATED default-on 2026-10-03: armed + healthy on all 3 reference agents (the staged second drain; both gates armed live).")
    goal_collapse_max_per_cycle: int = Field(default=200, ge=1, description="T072: max OPEN duplicate goals collapse_duplicate_goals merges per nightly cycle (shared across the exact-objective and embedding-similarity passes). Bounds the per-cycle work (the similarity pass issues one pgvector nearest-neighbor query per candidate); the rest collapse next cycle. 200 clears the measured backlog in a couple of nights. Gated by goal_retention_enabled AND goal_collapse_enabled.")

    # ── Curated plasticity: foundational guardrail + disuse decay (docs/integrated-agency-plasticity-design.md) ──
    foundational_guard_enabled: bool = Field(default=True, description="Curated plasticity: run the foundational-node derivation (foundational.recompute_foundational) in the dreamstate maintenance tail, marking identity/self-model (node_type ∈ SELF_NODE_TYPES) + explicitly-pinned (is_identity_anchor) nodes so the WEAKENING guards (apply_ltd / decay_salience / merge_nodes) exempt them. LTP/strengthening is never exempted. The guards are always-applied but read a column that stays FALSE everywhere until this arms → byte-identical OFF. GRADUATED default-on 2026-10-03: armed + healthy on all 3 reference agents (safety guard — off leaves identity/self nodes unprotected from weakening).")
    foundational_self_requires_anchor: bool = Field(default=False, description="Self-model mortality (depends on foundational_guard_enabled): when ON, DERIVED self-model nodes (node_type ∈ SELF_NODE_TYPES) are NO LONGER auto-foundational — the derivation collapses to `is_foundational = is_identity_anchor`, so an auto-generated self-assessment is protected only if the agent/operator explicitly pinned it (mark_foundational / set_identity_anchor). This makes capability/limitation/observation/coverage/trend assessments MORTAL: they decay (decay_salience, ×0.9/cycle after a 30-day idle grace, floored at 0.1 — below the 0.2 self-context surface gate — never deleted) and self-correct against fresh evidence instead of outliving it, while an actively re-emitted assessment is restored to confidence via GREATEST. Fixes stale/false self-beliefs persisting despite contradicting the live priors (e.g. a foundational 'my predictions are often wrong' surviving at high live accuracy) and the self-model's dominance of the activation/hypothesis-seed front. DEFAULT OFF → byte-identical (self nodes stay auto-foundational; the merge/LTD/decay guards already block them). Arm per-agent after canary.")
    disuse_decay_enabled: bool = Field(default=False, description="Curated plasticity Phase 2: autonomous LTD-by-DISUSE — weaken edges with traversal_count ≤ disuse_traversal_floor AND last_traversed older than disuse_min_idle_days, closing the 'recorded-but-never-acted-on' gap (traversal_count is bumped every activation but never fed into decay). Guardrail-respecting (rides the apply_ltd foundational exemption). DEFAULT OFF.")
    disuse_min_idle_days: int = Field(default=30, ge=1, description="Curated plasticity: an edge must be un-traversed at least this long (last_traversed NULL treated as eligible) before disuse decay weakens it. Gated by disuse_decay_enabled.")
    disuse_traversal_floor: int = Field(default=1, ge=0, description="Curated plasticity: only edges with traversal_count ≤ this are disuse-decayed (rarely-used paths). Gated by disuse_decay_enabled.")
    disuse_decay_max_per_cycle: int = Field(default=500, ge=1, description="Curated plasticity: max edges disuse-decayed per dreamstate cycle (bounds LTD write volume; the rest weaken next cycle). Gated by disuse_decay_enabled.")
    # Efficacy-driven Phase 2 (docs/integrated-agency-plasticity-design.md §7): the FUTILITY variant —
    # Modulate stops injecting a corrective strategy whose operational efficacy has proven persistently
    # HURT. Reads the corrective_efficacy_* rollup at decision time in modulate_for_decision; does NOT
    # mutate it (the 2.5 consolidation gate still sees the true history).
    reflection_modulate_efficacy_gate_enabled: bool = Field(default=False, description="Curated plasticity: at decision time, drop a corrective strategy whose efficacy rollup is persistently hurt (trials >= reflection_modulate_efficacy_min_trials AND score <= reflection_modulate_efficacy_floor) — 'this step keeps failing, stop offering it.' Applies to BOTH rungs: Modulate SKIPS the hunch; Guard drops the STEP but still fires STEPLESS (the pause-&-verify gate is independent of the how, and Guard supersedes Modulate for a well-established hunch so without this the step would bypass the gate). No rollup mutation. DEFAULT OFF → byte-identical until armed.")
    reflection_modulate_efficacy_min_trials: int = Field(default=3, ge=1, description="Curated plasticity: minimum counted efficacy trials (helped+neutral+hurt) before the efficacy gate may skip a strategy — don't retire on thin evidence. Gated by reflection_modulate_efficacy_gate_enabled.")
    reflection_modulate_efficacy_floor: float = Field(default=-2.0, description="Curated plasticity: efficacy-score threshold (Σ +1 helped / 0 neutral / -1 hurt) at/below which a strategy is treated as persistently hurt and skipped. -2.0 = net two-plus more hurts than helps. Gated by reflection_modulate_efficacy_gate_enabled.")

    # ── Hypothesis generation ────────────────────────────────
    hypothesis_min_hops: int = Field(default=3, description="Minimum path length consulted by hypothesis.find_novel_paths.")
    hypothesis_auto_ground: bool = Field(default=True, description="Scan pending hypotheses each dreamstate cycle and auto-transition to grounded on LTM evidence.")
    hypothesis_posterior_enabled: bool = Field(default=True, description="A4: re-normalise a competing hypothesis set's posterior on evidence change.")
    hypothesis_posterior_temperature: float = Field(default=1.0, description="Softmax temperature for the hypothesis posterior (>0; higher = flatter).")
    hypothesis_grounding_similarity: float = Field(default=0.6, description="Cosine threshold matching pending hypotheses to LTM entries.")
    hypothesis_grounding_min_age_hours: int = Field(default=24, description="Minimum age before a hypothesis is considered for auto-grounding.")
    hypothesis_grounding_ttl_hours: int = Field(default=168, description="Age past which the grounder stops searching for evidence.")
    hypothesis_grounding_llm_enabled: bool = Field(default=True, description="Use an LLM to judge whether LTM entries confirm/refute a speculative hypothesis. Broadens candidates beyond the strict cosine gate and — unlike the embedding-only path — can distinguish confirms/refutes/irrelevant, so autonomous 'disputed' becomes reachable. DEFAULT ON as of 2026-09-14: a live A/B turned a days-long flatline (0 grounded / 100 no-evidence per pass) into 9 grounded / 30 confirming in the first pass, with zero judge errors. Safe no-op where no vLLM backend is wired (falls back to embedding-only) and on any per-row judge failure. Set to 0 to force the pure embedding-only path.")
    hypothesis_grounding_llm_candidate_similarity: float = Field(default=0.25, description="Lower candidate-similarity floor for LLM-judged hypothesis grounding — the wide net the LLM then filters (abstract hypothesis claims rarely clear the strict 0.6 gate). Only used when hypothesis_grounding_llm_enabled.")
    hypothesis_grounding_llm_max_per_cycle: int = Field(default=20, description="Cost budget: max LLM grounding-judge calls per auto-grounding pass. Rows beyond the budget (or with no loose-floor candidates) fall through to the embedding-only path. Pairs with the fair-rotation queue (migration 029) so successive passes judge different rows.")
    hypothesis_grounding_exclude_self_authored: bool = Field(default=True, description="T009: exclude LTM rows that are the agent's OWN hypotheses (journal dual-write, entry_type='hypothesis', consolidated back into LTM) from counting as grounding evidence. Without this, a speculation comes back as its own confirmation — measured live in a reference deployment at 325/686 (47%) of provenanced LTM rows being self-authored, so grounding was structurally self-referential. Applies to every LTM evidence fetch (LLM-judge candidates, embedding tier, refute search, fuzzy fallback) and to edge-appearance source attributions. Set to 0 to restore the pre-T009 behaviour (byte-identical SQL) if grounding yield starves.")
    hypothesis_hub_degree_percentile: int = Field(default=99, description="Nodes above this degree percentile are excluded as path intermediates; 100 disables.")
    hypothesis_hub_min_graph_size: int = Field(default=200, description="Below this node count the hub filter is skipped.")
    hypothesis_journal_dual_write: bool = Field(default=True, description="Every stored hypothesis also writes an nmem journal entry.")
    hypothesis_orphan_ttl_days: int = Field(default=3, description="Days a journal-orphaned hypothesis survives before archival.")
    hypothesis_evidence_threshold: int = Field(default=3, description="Supporting observations before a hypothesis transitions to grounded.")
    hypothesis_refutation_threshold: int = Field(default=3, description="Refuting observations before a hypothesis transitions to disputed.")
    hypothesis_revalidate_grounded_enabled: bool = Field(default=True, description="T058: re-check GROUNDED-current persistent beliefs each dreamstate cycle for FRESH refuting evidence, so a belief that was true-then-false can accumulate enough to LAPSE (regime change). Without it, auto_ground_hypotheses only ever scans speculative rows, so a grounded belief's evidence_refuting is frozen forever and lapse_hypotheses_no_longer_holding — which needs evidence_refuting >= hypothesis_refutation_threshold on a grounded row — can never fire (zero lapsed_regime_change closures ever). The pass is ACCUMULATE-ONLY: it never transitions status and never applies plasticity (grounding already applied LTP once, and a lapse is not a refutation — the belief was correct when formed, so LTD would punish edges for having been right); the existing lapse sweep converts the crossings to valid_until. Runs the LLM grounding judge too (same as speculative grounding), bounded by its own per-pass budget and the fair-rotation queue.")
    hypothesis_revalidate_max_per_cycle: int = Field(default=100, description="T058: max grounded-current persistent beliefs re-checked for refuting evidence per dreamstate cycle. Fair-rotation ordered (last_grounding_check_at ASC NULLS FIRST) so successive passes revisit different beliefs; LLM judge calls within the pass are separately capped by hypothesis_grounding_llm_max_per_cycle.")
    # ── Edge circuit breaker: proactively re-evaluate HELD edges on a high-similarity SEMANTIC contradiction ──
    edge_circuit_breaker_enabled: bool = Field(default=True, description="Proactively re-check HELD edges (myelinated OR weight >= edge_held_weight_threshold) each dreamstate cycle for a high-similarity SEMANTIC contradiction in fresh LTM (an LLM judge, mirroring the hypothesis grounding judge), and on a CONFIDENT one NEUTRALIZE the edge for re-test: clear its earned 'held' state (myelinated=FALSE, ltp_score=0, ltd_score=0, weight=confidence its extraction baseline) so it must RE-EARN its strength from future evidence. WHY: after T064 preserved LTD-learned weakness, use-based recovery (apply_ltp on the next traversal) is 'a slow leak / high hysteresis' — the agent can keep 'correctly holding a belief that is objectively falsified' until it happens to traverse the contradiction. This is the ACTIVE 'circuit breaker' requested. Distinct from reconcile (which weakens on a clean opposite-TYPE edge AT extraction): this catches semantic contradictions PROACTIVELY for already-held beliefs, and NEUTRALISES (re-test) rather than asserting the contradiction wins. Fair-rotation ordered (last_reeval_at ASC NULLS FIRST), per-cycle capped, keeper-gated, fail-open.")
    edge_held_weight_threshold: float = Field(default=0.8, ge=0.0, le=1.0, description="Edge circuit breaker: an edge counts as 'held' (and so eligible for proactive contradiction re-check) when it is myelinated OR its weight >= this. Above the 0.5 default weight, so only genuinely reinforced beliefs are swept.")
    edge_circuit_breaker_max_per_cycle: int = Field(default=20, description="Edge circuit breaker: max held edges re-checked per dreamstate cycle (fair-rotation, oldest last_reeval_at first). LLM judge calls within the pass are separately capped by hypothesis_grounding_llm_max_per_cycle.")
    edge_circuit_breaker_min_contradictions: int = Field(default=2, ge=1, description="Edge circuit breaker: number of CONFIDENT contradicting LTM rows the judge must find before neutralizing a held edge — 2 by default so a single strong-looking-but-wrong observation can't clear a well-earned belief.")
    # ── T120: edge RECOVERY (the mirror of the circuit breaker) — re-open a SUPPRESSED edge that fresh evidence re-supports ──
    edge_recovery_enabled: bool = Field(default=False, description="T120 (mirror of the circuit breaker): each dreamstate cycle re-check SUPPRESSED edges (ltd_score >= edge_suppressed_ltd_threshold OR weight <= edge_suppressed_weight_threshold) for high-similarity CONFIRMING memory, and on a confident one RECOVER the edge — reset to its extraction baseline (weight=confidence, ltp/ltd=0) so it re-earns its strength. This is the 're-entry path': a wrongly-held-down belief that new, overwhelming evidence re-supports after a regime change shouldn't stay dead until it happens to be traversed. DEFAULT-OFF by request — built now but armed only once the T119 falsification loop (edge_circuit_breaker_enabled) is confirmed stable live (explicit sequencing: build the brake, watch it settle, THEN add the accelerator, to avoid belief↔contradiction oscillation). Symmetric machinery + shares the per-cycle cap (edge_circuit_breaker_max_per_cycle) and rotation marker; recovery EXPLICITLY excludes HELD edges so the two sweeps' sets are disjoint by construction (not by 8.4c-before-8.4d ordering). Keeper-gated, fail-open.")
    edge_suppressed_ltd_threshold: float = Field(default=0.6, ge=0.0, le=1.0, description="T120: an edge counts as SUPPRESSED (eligible for recovery re-check) when its ltd_score >= this (negative outcomes have pushed it down) OR its weight <= edge_suppressed_weight_threshold.")
    edge_suppressed_weight_threshold: float = Field(default=0.2, ge=0.0, le=1.0, description="T120: an edge counts as SUPPRESSED when its weight <= this (well below the 0.5 default) OR its ltd_score >= edge_suppressed_ltd_threshold.")
    edge_recovery_min_confirmations: int = Field(default=2, ge=1, description="T120: number of DISTINCT confirming claims the judge must find before recovering a suppressed edge — 2 by default (a 'consensus of confirmation'), mirroring the circuit breaker's min_contradictions so a single noisy row can't resurrect a rightly-suppressed edge. Counts distinct claims AFTER semantic-cluster dedup (edge_recovery_dedup_similarity), not raw rows, so near-identical restatements of one fact can't fake a consensus.")
    edge_recovery_dedup_similarity: float = Field(default=0.9, ge=0.0, le=1.0, description="T120: cosine-similarity threshold above which two confirming memories are treated as the SAME claim restated (clustered together) when counting distinct confirmations for recovery. High (0.9) so only near-duplicates collapse. Guards against the 'consensus of the exhausted' — a saturated cluster of paraphrased failure-memories trivially producing many similar 'confirmations'.")
    hypothesis_abductive_enabled: bool = Field(default=True, description="Surprise events trigger an abductive generator proposing candidate causes.")
    hypothesis_abductive_max_per_hour: int = Field(default=20, description="Per-(surprise_source.kind) hourly cap on abductive hypotheses.")
    hypothesis_abductive_max_hypotheses: int = Field(default=5, description="Max candidate causes returned by one abductive pass.")
    hypothesis_mechanistic_enabled: bool = Field(default=True, description="Enable the mechanistic hypothesis shape (dreamstate).")
    hypothesis_counterfactual_enabled: bool = Field(default=True, description="Enable the counterfactual hypothesis shape (corpus-bound, opt-in).")
    hypothesis_exception_enabled: bool = Field(default=True, description="Enable the exception hypothesis shape (event-driven).")
    hypothesis_analogical_completion_enabled: bool = Field(default=True, description="Enable the analogical-completion hypothesis shape (event-driven).")
    hypothesis_competition_enabled: bool = Field(default=True, description="New hypotheses check same-type rows for path-node overlap; grounded ones supersede competitors.")
    hypothesis_supersession_llm_max_per_cycle: int = Field(default=30, description="T014: cap on exclusivity-judge LLM calls per auto-grounding pass, SHARED across every grounded winner in that pass (each call judges a bounded chunk of a winner's rivals). Bounds worst-case cost/latency when many winners each have many overlapping competitors. When the budget is exhausted, remaining competitors are conservatively RETAINED (not superseded) — a compatible claim is never destroyed just because the judge ran out of budget.")
    hypothesis_supersession_requires_exclusivity: bool = Field(default=True, description="T014: a grounded hypothesis supersedes a competitor ONLY when they are MUTUALLY EXCLUSIVE (cannot both be true), judged by the LLM at supersession time. Node-overlap + same type marks two claims as competitors, but compatible claims over the same nodes ('A improves B's speed' vs 'A improves B's reliability') are not alternatives — superseding one silently deleted the other true claim. When the LLM is unavailable the fallback is CONSERVATIVE: supersede nothing without positive exclusivity evidence, so a compatible claim is never destroyed blindly. Set to 0 to restore the pre-T014 behaviour (supersede every speculative competitor on node overlap).")
    hypothesis_competition_jaccard: float = Field(default=0.7, description="Path-node Jaccard threshold for hypothesis competition.")
    hypothesis_min_resolved_sample: int = Field(default=20, ge=1, description="Minimum number of TERMINAL verdicts (grounded+disputed) before hit_rate_v06 is reported as a number rather than None. Below it the ratio is statistically meaningless and, worse, actively misleading: a deployment with 20 grounded and 0 disputed reports a PERFECT 1.000 belief-revision rate while revising nothing (observed live in a reference deployment 2026-09-20). None is the honest answer for a loop that has not yet been observed to revise a belief in either direction.")
    dreamstate_gain_window_hours: int = Field(default=48, ge=1, description="Fixed lookback over which hypothesis generation's resolved verdicts are counted for the expected-gain budget. Deliberately a FIXED window rather than 'since this op last ran': dreams are event-driven (bridge._do_dreamstate -> graph.dreamstate_once(), one trigger evaluated on node growth), so consecutive runs can be minutes apart, while a hypothesis cannot be grounded until it is hypothesis_grounding_min_age_hours old. Every run-anchored window was therefore either structurally empty or, once guarded, re-anchored on each run so the op never throttled. A fixed window is always measurable, is unaffected by run frequency, and makes the EWMA settle on a RATE (verdicts per window). SHOULD exceed hypothesis_grounding_min_age_hours (nothing can appear in a shorter window), but only ge=1 is enforced: a hard ge=25 made `import nmem_sym.config` RAISE for a previously-legal env value, turning a budgeting knob into a total outage. Validate relationally at use, not at import.")
    dreamstate_gain_yield_from_verdicts: bool = Field(default=False, description="Budget hypothesis generation on the TERMINAL VERDICTS its output earns PER RUN, rather than on the number of hypotheses it stored. Fixes F25: the stored-row count made the expected-gain budget reward VOLUME, so in a reference deployment it sat at gain_ewma 24.26 against a 0.5 floor (48x), never throttled, and was ranked its most productive op — while 93% of those hypotheses were self-confirmed and 56% named an edge type the watcher can never see. Burning cycles on hypothesis generation were independently observed. Measured over a FIXED lookback (dreamstate_gain_window_hours), decided once per dreamstate invocation and consumed by every cycle. NOT anchored on the last run: dreams are event-driven and a hypothesis cannot be grounded until it is hypothesis_grounding_min_age_hours old, so every run-anchored variant measured a structurally-empty window, and guarding against that made the op never throttle because each run re-anchored. Four attempts before the coupling to run frequency was removed rather than clamped. DEFAULT OFF pending correct accounting: seven review rounds found a defect in each successive implementation, most recently that run_times is appended only on one of three write paths so the per-run denominator undercounts and the harvest inflates. F25 itself is REAL and remains open. NOTE also that the signal is a better proxy than a row count but not yet a clean one: a self-confirmed grounding still counts, and in the reference deployment 93% of grounding evidence is the agent's own prior hypotheses — so it partly pays for the pathology it was raised against. That clears itself when Phase 1 stops self-confirmed evidence grounding anything; do not tune the floor before then. Set 0 to restore the legacy per-cycle stored-count yield.")
    hypothesis_metrics_window_days: int = Field(default=90, description="Trailing window over the append-only verdict ledger (symbol_hypothesis_verdicts) used for belief-revision rates. Rates over the LIVE table are biased by status-asymmetric retention (disputed pruned at 14d vs grounded at 90d); the ledger is never pruned, so a window over it is retention-neutral. Defaults to the grounded TTL so the ledger and the live table describe comparable spans.")

    # ── Prediction plugin ────────────────────────────────────
    prediction_min_confidence_to_store: float = Field(default=0.3, description="Minimum confidence for a prediction to be stored.")
    prediction_novelty_gate_enabled: bool = Field(default=True, description="Skip re-generating a prediction whose action already has an OPEN pending prediction.")
    prediction_dreamstate_enabled: bool = Field(default=True, description="Run prediction generation during dreamstate.")
    prediction_adaptive_depth: bool = Field(default=True, description="Coarse-to-detailed adaptive planning depth.")
    prediction_llm_reasoning_enabled: bool = Field(default=True, description="LLM-mediated causal reasoning for predictions.")
    prediction_llm_reasoning_threshold: float = Field(default=0.5, description="Ambiguity threshold above which LLM reasoning is invoked.")
    prediction_llm_reasoning_timeout_ms: int = Field(default=5000, description="Timeout for the LLM causal-reasoning call.")
    prediction_confounder_detection: bool = Field(default=True, description="Detect confounders during causal prediction.")
    prediction_grounding_similarity: float = Field(default=0.6, description="Cosine threshold for prediction outcome grounding against LTM.")
    prediction_grounding_llm_enabled: bool = Field(default=True, description="Use an LLM to judge whether a predicted outcome occurred (broadens candidates).")
    prediction_grounding_llm_candidate_similarity: float = Field(default=0.25, description="Lower candidate-similarity floor when LLM-judged grounding is on.")
    prediction_deadline_resolution: bool = Field(default=True, description="Make a prediction's `expected_by` deadline gate RESOLUTION, not just temporal's overdue signal. On (DEFAULT, proven + graduated 2026-09-12): a prediction whose deadline passed (+ prediction_deadline_grace_hours) with no confirming LTM runs the SAME refute-vs-expire branch (action observed but outcome absent → refute + LTD; no evidence → expire); the created_at TTL stays as the fallback for deadline-less predictions. On resolution the bridge's drive-verify path resolves the bound uncertainty concern directly (resolve_target — the bridge owns _drives + the prediction plugin; envelope-independent) so the concern discharges — closing the loop. Set FALSE to restore legacy (byte-identical to pre-fix): ground_predictions only resolves a prediction older than grounding_lookback_hours (created_at-gated), so an overdue prediction with a passed deadline lingers 'pending', its uncertainty concern can't discharge, and the uncertainty drive saturates (the pressure-in-without-pressure-out gap). Requires DRIVES_ENABLED for the concern half to matter.")
    prediction_deadline_grace_hours: float = Field(default=6.0, description="Grace window AFTER `expected_by` before a still-unconfirmed prediction becomes resolution-eligible (only when prediction_deadline_resolution is on). A small buffer so evidence arriving just after the deadline can still confirm rather than the prediction expiring prematurely. 0 = resolve the instant the deadline passes.")

    # ── Online action prediction / temporal chaining / active memory (T13x) ──
    # All DEFAULT OFF: byte-identical to prod until armed. Land dark, then arm one at a
    # time on the reference testbed. See docs/.claude_code/plans/let-s-plan-these-additions-*.md.
    online_action_prediction: bool = Field(default=True, description="Emit a forward prediction at the MOMENT an action is dispatched (source='action'), before its outcome — the online counterpart to the existing retrospective dreamstate producer. Graph-only (no LLM on the hot path). Fail-open; a failure never propagates into the dispatch path. When off, no source='action' rows are ever written (byte-identical). GRADUATED default-on 2026-10-03: armed + healthy on all 3 reference agents (prediction loop confirmed≫refuted, fail-open); master gate for action_specialized_models.")
    temporal_edge_writing: bool = Field(default=True, description="On prediction confirmation, thread a temporal_after edge action-concept→outcome so the temporal chain forms as a byproduct of resolution, stamped with the verdict in edge metadata. Covers ALL confirmed predictions (reflective + online action), so the ~68-edge temporal layer starts growing. When off, no temporal edges are written on confirm (byte-identical). GRADUATED default-on 2026-10-03: armed + healthy on all 3 reference agents (write-on-confirm, low-risk).")
    prediction_injection: bool = Field(default=True, description="Surface the prediction loop into the agent's prompt: continuity_inputs adds open_predictions (what I'm expecting) + resolved_predictions (what came true/false while away). When off, both reads are skipped and the keys stay absent (byte-identical wake block). GRADUATED default-on 2026-10-03: armed on all 3 reference agents + on-path smoke test (test_prediction_surfacing_flags.py); fail-open.")
    trajectory_seeded_activation: bool = Field(default=True, description="Seed per-turn augment_search activation from the trajectory (active goals + open predictions + recent action/event nodes), not just the incoming query text — the 'active memory'. When off, activation seeds from the query alone (byte-identical). GRADUATED default-on 2026-10-03: armed on all 3 reference agents + on-path smoke test (test_prediction_surfacing_flags.py); fail-open.")
    path_context_enabled: bool = Field(default=True, description="Render the top causal/temporal PATHS through the activated subgraph in augment_search (X --causes--> Y --prevents--> Z), not just a node list — paths carry the reasoning. When off, only the node-level context renders (byte-identical). GRADUATED default-on 2026-10-03: armed on all 3 reference agents + on-path smoke test (test_prediction_surfacing_flags.py); fail-open.")
    wake_subgraph_diff: bool = Field(default=True, description="At wake, report what CHANGED in the graph over a recent window (new connections + new concepts + a few example new causal/temporal edges) instead of re-dumping the subgraph — attacks the re-load startup cost by showing the DELTA, not the territory. When off, no diff section renders (byte-identical). GRADUATED default-on 2026-10-03: armed on all 3 reference agents + on-path smoke test (test_prediction_surfacing_flags.py); fail-open.")
    wake_subgraph_diff_hours: int = Field(default=24, description="Window (hours) for the wake subgraph-diff — 'what shifted in my memory' counts changes newer than this. ~a day approximates 'while I was away' for a returning agent.")
    # T13x Phase-2 — specialized per-action-type predictors (Beta model per (action_type, action_key,
    # dim)), independent of causal-graph reliability. The real online producer: the graph-reuse tier is
    # DORMANT on a low-ltp_score graph (predicted-outcome confidence = activation × reliability collapses
    # below the store floor — proven live in a reference deployment 2026-09-28). These predict from an observed
    # frequency prior, so confidence is the posterior mean (clears the floor) and cold-start is handled by
    # observe-always / predict-when-confident. Requires online_action_prediction as the master gate.
    action_specialized_models: bool = Field(default=True, description="Route recognized action types (tool/message/pursuit) through the specialized Beta-prior predictors instead of the graph-reuse tier. Observe-always (every outcome updates the prior) + predict-when-confident (only emit once n≥action_prior_min_obs and |mean-0.5|≥action_prior_margin). When off, typed actions fall back to the (dormant) causal tier — byte-identical. GRADUATED default-on 2026-10-03: armed + healthy on all 3 reference agents (the real online producer; requires online_action_prediction, also graduated).")
    action_prior_min_obs: int = Field(default=3, description="Specialized predictors: minimum observations for an (action_type, action_key, dim) prior before it will emit a prediction (cold-start abstention).")
    action_prior_margin: float = Field(default=0.15, description="Specialized predictors: minimum |posterior_mean - 0.5| before emitting — abstain when the prior is on the fence (avoids vacuous ~0.5 predictions that were flagged).")

    # ── Sensory context injection ────────────────────────────
    sensory_db_dsn: str | None = Field(default=None, description="DSN of the nmem-sym-sensor database for sensory context.")
    sensory_context_enabled: bool = Field(default=True, description="Enrich activations with sensory descriptions (needs sensory_db_dsn).")

    # ── Drive system (intrinsic motivation) ──────────────────
    drives_enabled: bool = Field(default=True, description="Homeostatic pressure-driven scheduling of dreamstate/exploration/consolidation.")
    drives_wake_mode: str = Field(default="timer", description="Driver heartbeat: 'timer' (fixed poll) or 'event' (wake on projected pressure). T102: in 'event' mode the host drive loop awaits bridge.wait_next() — waking promptly on a real pressure event/projected-threshold-crossing instead of a flat drive_tick_seconds poll — bounded by drive_min_maintenance_interval_s so maintenance still runs when quiet. Default 'timer' = byte-identical fixed poll.")
    drive_min_maintenance_interval_s: float = Field(default=60.0, ge=1.0, description="T102: in event wake mode (drives_wake_mode='event'), the MAX seconds the drive loop may sleep with no pressure event — the max_sleep cap passed to wait_next(). Even with zero pressure the loop wakes at least this often so decay / obligation deadlines / temporal sweeps keep running. Lower = more frequent guaranteed maintenance (more idle wakes); higher = leaner idle but coarser guaranteed-maintenance floor. Ignored in timer mode (which uses drive_tick_seconds).")
    drives_honest_discharge: bool = Field(default=True, description="A1: scale pressure relief by each handler's reported outcome_strength (a 0.0 no-op keeps the pressure; None = fully handled). GRADUATED default-on (Phase-2) — it is the mature settlement contract the relief engine, affective integrity, and the §7.3b maturity schedule all require; set False for the legacy all-or-nothing discharge (any non-raising handler fully relieves).")
    drives_create_goals: bool = Field(default=True, description="A5: a targeted drive intent becomes a durable decomposable goal (needs goals_enabled).")
    drives_comms_intent_no_goal: bool = Field(default=True, description="T131 ②: do NOT let an OUTWARD comms intent ('socialize'/'communicate') degrade into a durable goal. Those belong to the comms lane (CommsLoop delivers a `relate`, and reciprocation discharges the drive) — the generic goal-degrade turns an unhandled/undeliverable socialize into a solo goal (enriched into e.g. a web-fetch research task) that NEVER routes through record_comms_response, so its relational_thread concern never discharges and the social drive re-fires every cycle → peer/research goal-spam (live: an agent minting a social goal ~every 15min on `matter:`/`undertook:` threads). When ON, `_maybe_create_goal_from_intent` early-returns for socialize/communicate (like the improve_capability guard), so the comms lane owns delivery and no undischarging goal is spawned. Genuine peer outreach still delivers via the relate/CommsLoop path (unaffected). GRADUATED default-on 2026-10-03 (off IS the social-goal-spam bug; deployed + live-verified on all 3 agents). Pair with drives_social_thread_cooldown_hours (④) so the drive also backs off between fires.")
    drives_social_thread_cooldown_hours: float = Field(default=0.0, ge=0.0, le=8760.0, description="T131 ④: after the SOCIAL drive acts on a `relational_thread` concern, SUSPEND that concern (suspended_until) for this many hours so it can't re-fire every tick (~15min) into a fresh outreach/goal. A relational_thread is `resolve_on_action=False` by design (§4c: sending doesn't relieve — RECIPROCATION does), so absent a reply it re-fires forever; this throttles the re-fire to a sane cadence WITHOUT silencing the drive (reciprocation still clears it immediately via _integrate_relate_reciprocation; otherwise it re-arms after the cooldown). 0.0 = OFF (byte-identical, no suspension). Set e.g. 6 on companion agents whose relational threads otherwise obsess. Independent of resolve — the concern is preserved, just paused.")
    drives_goal_llm_enrich: bool = Field(default=True, description="A5: LLM-enrich the templated 'Satisfy X drive: reason' objective into a concrete, actuator-appropriate one, grounded in the concern + host-registered objectives/entities + recent findings. Reuses vllm_backends; falls back to the template when off / no backend / on failure.")
    drives_outward_actions: Annotated[list[str], NoDecode] = Field(default_factory=list, description="A1: comma-separated drive actions a HOST actuates outward (e.g. 'explore' via nmem-act). Under honest discharge, the internal handler for these credits only drives_internal_action_credit and defers the rest to the host's discharge(). Empty = today's behavior (internal handling fully discharges).")
    drives_internal_action_credit: float = Field(default=0.0, description="A1: relief the INTERNAL handler still claims for an outward-actuated action (its own side-effect, e.g. graph activation). 0.0 mirrors communicate/ground_sensory; a small value (~0.2) avoids pinning pressure between outward completions.")
    approach_novelty_setpoint: float = Field(default=1.2, description="Emotion approach-mode raises novelty TOWARD this bounded setpoint each tick instead of injecting +0.1 unconditionally. The raw pump outpaced decay + the existing learning-discharge events (new info / journal -> -novelty) and pinned novelty at max_pressure (3.0, ~4x its ~0.7 threshold), where it dominated arbitration and could not relax on a young/empty graph. A setpoint keeps novelty DOMINANT early (setpoint > threshold, the 'everything is novel' newborn prior) while letting real learning pull it back down. Set >= max_pressure (3.0) to restore the legacy unbounded pump.")
    novelty_concern_cap: bool = Field(default=True, description="Complete the approach_novelty_setpoint temper: also cap novelty's ARBITRATION total (diffuse + curiosity-concern aggregate) at the setpoint, not just the emotion pump. Without this the always-on curiosity-mirror concern channel (every signal collapses to novelty when multi-axis mirroring is off) re-pins novelty's aggregate at max_pressure (3.0) — bypassing the setpoint — so the winner-take-all arbiter lets novelty starve EVERY other drive's discharge action indefinitely (the observed 'other drives never act' pathology). Capping the total at the setpoint keeps novelty DOMINANT (setpoint > threshold) but OVERTAKEABLE by a drive that accumulates real pressure above the setpoint. On (DEFAULT, proven + graduated 2026-09-12). Only bites when threshold < setpoint < max_pressure. Set FALSE to restore legacy (cap = max_pressure, byte-identical to pre-fix). Novelty-specific: the setpoint knob and the runaway producer are both novelty's.")
    coherence_setpoint: float = Field(default=1.5, description="Phase-1 Coherence (§7.3a / drives-feed-discharge-map.md §5): coherence's ABSOLUTE arbitration setpoint — the ceiling on its TOTAL (diffuse + contradiction-concern aggregate) pressure for the winner-take-all arbiter, generalising novelty's cap to the second drive that can now saturate. Once `drive_event_envelope` feeds named-contradiction concerns (extraction.contradiction / hypothesis.disputed), a contradiction FLOOD would otherwise re-pin coherence's aggregate at max_pressure (3.0, ~3.75× its 0.8 threshold) and let it starve every other drive's discharge — the §7.2 gap #1 pathology, now for a non-novelty drive. Capping at 1.5 keeps coherence DOMINANT when contradictions are genuine (setpoint ≫ threshold) yet OVERTAKEABLE by a drive with real pressure above 1.5. This is an ABSOLUTE value on coherence's own scale (threshold 0.8 + headroom for a real backlog), NOT tuned relative to novelty's 1.2 — cross-drive relative balance is Phase 2. Only bites when threshold < setpoint < max_pressure; set ≥ max_pressure (3.0) to restore the uncapped pump.")
    integration_setpoint: float = Field(default=0.85, description="§7.3a / Law 3: the integration drive's ABSOLUTE arbitration cap. integration is host-actuated on the discharge side (ground_sensory is a 0.0 stub; the host does the real grounding via discharge_drive) — its intake is now WIRED in-repo (integration.SensoryGroundingReconciler emits grounding-transition events read from the sensory DB), but until a host actuator is standard it must not DOMINATE the winner-take-all arbiter on external pressure it can't in-repo relieve (the §5 'open at both ends' → §7.2 gap-#1 pathology for a non-novelty drive). Just above its firing threshold (0.8) so it can SIGNAL (fire ground_sensory, be seen by the host) but is always overtakeable by a closed-loop drive with real pressure. Only bites when threshold < setpoint < max_pressure (3.0); set >= 3.0 to restore the legacy uncapped drive.")
    competence_setpoint: float = Field(default=2.0, description="Phase-1 Competence (§7.3a / drives-feed-discharge-map.md §5): competence's ABSOLUTE arbitration setpoint — the ceiling on its TOTAL (diffuse + capability-concern aggregate) pressure for the winner-take-all arbiter, generalising novelty's cap to the drive that saturates when the §6.4 projection mints a STANDING `capability` concern per weak capability. A multi-weakness agent would otherwise re-pin competence's aggregate at max_pressure (3.0, 3× its 1.0 threshold) and monopolise the arbiter — the §7.2 gap #1 pathology, now for a non-novelty drive. Capping at 2.0 keeps competence able to win when a capability genuinely needs work (setpoint ≫ threshold 1.0) yet OVERTAKEABLE by a drive with real pressure above 2.0. ABSOLUTE on competence's own scale (threshold 1.0 + headroom for a real backlog), NOT tuned relative to novelty/coherence — cross-drive relative balance is Phase 2. Only bites when threshold < setpoint < max_pressure; set ≥ max_pressure (3.0) to restore the uncapped pump.")

    # ── A6 — deliberative relief-action engine ───────────────
    # Replaces the static DRIVE_ACTIONS 1:1 dispatch (esp. coherence→dreamstate) with a
    # relief-action SELECTOR: a fired drive routes to the action that genuinely addresses its
    # concern (reconcile / seek-information / advance-goal / discharge-obligation / …), never to
    # sleep. Relief is TWO-STAGE: a small discharge when the action STARTS ("one step at a time")
    # + an in-flight guard so the concern isn't re-selected while acting, then the rest on VERIFIED
    # completion (via bridge.discharge/…_concern). Off = legacy DRIVE_ACTIONS dispatch (byte-identical).
    drives_relief_engine: bool = Field(default=True, description="A6: route a fired drive through the deliberative relief-action selector instead of the static DRIVE_ACTIONS map; dreamstate leaves the drive loop entirely (periodic-only).")
    drives_start_fraction: float = Field(default=0.2, description="A6: fraction of the drive's satisfaction discharged the moment a relief action STARTS ('ok, I'm dealing with it') — enough to calm re-firing, not so much it fakes satisfaction. The rest discharges on verified completion.")
    drives_acting_timeout_s: float = Field(default=600.0, description="A6: how long a concern stays marked 'acting' (in-flight guard, not re-selected) before it is eligible again — covers async world actions that take minutes or fail silently. On timeout the start-relief is NOT auto-restored; the concern simply becomes re-selectable.")
    # §7.3c bounded arbitration aging (Phase-2 balance): a service guarantee, NOT a pressure floor.
    # A CLOSED-LOOP drive that stays READY (over threshold, off cooldown) yet keeps LOSING the
    # winner-take-all arbiter earns a small per-tick boost to its arbitration RANK only — never to
    # its reported pressure and never to its firing-eligibility (eligibility stays on the un-boosted
    # actionable pressure), so aging can never lift a drive with no genuine need over threshold. It
    # is NEVER applied to open-loop (host-actuated) drives — boosting a drive that can't relieve
    # itself would manufacture unrelievable work (Law 3). The boost resets to 0 the tick the drive
    # wins, so it guarantees a chronically out-competed genuine need a TURN, not domination.
    drives_aging_enabled: bool = Field(default=True, description="§7.3c: enable bounded arbitration aging so a chronically out-competed CLOSED-LOOP drive eventually wins a turn. Off ⇒ pure winner-take-all (byte-identical to pre-Phase-2). Rank-only + eligibility-gated on un-boosted pressure ⇒ NOT a pressure floor; open-loop drives are never aged.")
    drives_aging_rate: float = Field(default=0.15, ge=0.0, description="§7.3c: arbitration-rank boost added per consecutive starved (ready-but-lost) tick for a closed-loop drive. Small so the boost only accrues under CHRONIC starvation; the running total is capped by drives_aging_cap.")
    drives_aging_cap: float = Field(default=3.0, ge=0.0, description="§7.3c: maximum arbitration-rank aging boost. Defaults to max_pressure so the boost can lift a starved closed-loop drive all the way to the right-of-way ceiling (_rank_ceiling) and thus overtake ANY capped dominator — including a maturity-RAISED setpoint (§7.3b can push competence/coherence toward ~2.8). The true bound is the ceiling clamp + genuine-pressure tie-break in _arbitration_rank, which still preserves a genuinely-saturated uncapped drive's right-of-way (guilt 'must seize the wheel'); the small drives_aging_rate keeps the climb gradual. Set below the ceiling only to deliberately limit aging's reach.")
    # §7.3b situational-maturity schedule (Phase-2 balance): make the per-drive arbitration setpoints a
    # function of DEVELOPMENTAL STAGE (graph size × cumulative genuine discharges) + recent per-drive
    # discharge success, instead of the fixed absolutes. Early/immature ⇒ novelty setpoint high
    # (newborn "everything is novel"), coherence/competence lower — EXPLORE first; maturing ⇒ novelty
    # relaxes and coherence/competence rise — CONSOLIDATE. A drive that keeps genuinely discharging
    # earns a little more headroom; one that keeps firing and honest-0'ing (churning) is pulled down.
    # The modulated setpoint is clamped to the (threshold, max_pressure) arbitration band, so the cap
    # still bites (a maturing drive is capped HIGH, never silently uncapped). Default OFF ⇒ the fixed
    # absolute setpoints, byte-identical to pre-Phase-2; graduate after live validation.
    drives_maturity_schedule: bool = Field(default=True, description="§7.3b: modulate per-drive arbitration setpoints by developmental stage (graph size × cumulative genuine discharges) + per-drive discharge-success EWMA. Off ⇒ fixed absolute setpoints. Modulated setpoints are clamped to (threshold, max_pressure) so the cap still bites; NOT a pressure floor. GRADUATED default-on (Phase-2); REQUIRES drives_honest_discharge (auto-enabled by the validator) so the discharge-success signal is real — at newborn stage 0 novelty's cap is explore-boosted (×(1+explore_gain)), relaxing to base as the graph matures.")
    drives_maturity_graph_full: int = Field(default=2000, gt=0, description="§7.3b: node count at which the graph-size half of the developmental-stage signal saturates (min(1, nodes/this)). Larger ⇒ the agent is treated as 'immature' (explore-biased) for longer as the graph grows.")
    drives_maturity_discharge_full: int = Field(default=1000, gt=0, description="§7.3b: cumulative genuine (outcome>0) discharges at which the learning half of the developmental-stage signal saturates (min(1, discharges/this)). Stage = graph_frac × discharge_frac, so a big graph with no genuine work — or vice versa — is NOT mature. Tuned to 1000 from a live rate measurement in a reference deployment (~131 genuine discharges/day): ~1 week to substantial maturity at that rate, ~2 weeks if the sustained rate is half the sampled burst — a robust ~1–2 week developmental arc. Graph half saturates in ~1 day at observed node-growth, so discharges govern the pace.")
    drives_maturity_ewma_alpha: float = Field(default=0.1, ge=0.0, le=1.0, description="§7.3b: EWMA weight on the newest outcome_strength when tracking a drive's recent discharge success (higher ⇒ more reactive). Feeds the per-drive success term of the maturity schedule.")
    drives_maturity_success_baseline: float = Field(default=0.7, ge=0.0, le=1.0, description="§7.3b: neutral discharge-success level. A drive's success EWMA above this earns extra setpoint headroom; below it (chronic honest-0 churn) pulls the setpoint down. Each drive's EWMA is seeded here so an undischarged drive starts neutral.")
    drives_maturity_explore_gain: float = Field(default=0.5, ge=0.0, description="§7.3b: novelty's early-exploration boost — its setpoint is scaled by (1 + this×(1−stage)), so it is highest for a newborn (stage 0) and relaxes to the base as the agent matures (stage 1).")
    drives_maturity_consolidate_gain: float = Field(default=0.4, ge=0.0, description="§7.3b: coherence/competence consolidation gain — their setpoints are scaled by (1 + this×stage), rising from the base for a newborn to the mature value as the graph matures and novelty genuinely discharges.")
    drives_maturity_success_gain: float = Field(default=0.3, ge=0.0, description="§7.3b: magnitude of the per-drive success feedback — setpoint scaled by (1 + this×(success_ewma − baseline)), so genuine dischargers earn headroom and churners are throttled.")
    # 'reconcile' (coherence's real relief, replacing dreamstate) resolves a NAMED contradiction
    # by evidence-gated belief revision — never by generating hypotheses. These knobs govern when
    # the evidence is 'decisive' enough to revise the least-supported representation vs. honestly
    # preserving the alternatives (accepted uncertainty — the self-forgiveness valve).
    reconcile_evidence_margin: float = Field(default=0.5, description="A6 reconcile: minimum evidence_score gap between the front-runner and the runner-up of a competing hypothesis set required to supersede the losers. Below this the alternatives are preserved (accepted uncertainty).")
    reconcile_edge_conf_margin: float = Field(default=0.2, description="A6 reconcile: confidence gap between two contradicting edges (absent a groundedness/source-count difference) required to weaken the least-supported one via LTD.")
    reconcile_acceptance_strength: float = Field(default=0.6, description="A6 reconcile: honest outcome_strength when a contradiction can't be discriminated on current evidence and the alternatives are preserved — a real (partial) coherence discharge for the honest acceptance of irreducible uncertainty, leaving residual pressure that decays.")

    # ── A7 — affective-integrity layer (guilt / shame / pride) ───────────
    # When reconcile CAN'T honestly resolve a contradiction, the acceptance branch becomes a
    # conscience-gated CHOICE: honestly accept (residual persists, no guilt) OR self-deceptively
    # 'rationalize' (fuller relief now, but mints a lingering 'papered_over' guilt concern under a
    # new GUILT drive). Guilt clears only by honest 'reckon' — which, on an irreducible item,
    # RESTORES the coherence residual self-deception removed (the clawback that makes
    # deceive→reckon strictly worse than honest-once). Pride/shame from reckoning feed narrative_self.
    # Requires the relief engine (which requires honest discharge). Off = pure honest reconcile (A6).
    drives_affective_integrity: bool = Field(default=True, description="A7: enable the guilt drive + self-deception fork + reckoning. Coherence that can't be honestly resolved may be self-deceptively suppressed at the cost of lingering guilt that only honest reckoning clears. Requires drives_relief_engine.")
    drives_conscience: float = Field(default=0.7, description="A7: resistance to self-deception in [0,1]. On a can't-resolve coherence firing, p(self-deceive) rises with current coherence pressure and falls with conscience; 1.0 ≈ never self-deceives (always honest acceptance), 0.0 ≈ always takes the shortcut under pressure. The conscience-tuning dial.")
    self_deception_temptation_gain: float = Field(default=1.0, description="A7: multiplier on the self-deception probability (pressure/max × (1-conscience) × gain), clamped to [0,1]. Lets an agent be tuned to self-deceive more/less often for observing the guilt→reckon→pride/shame loop.")
    guilt_debit_base: float = Field(default=0.4, description="A7: base guilt pressure minted per self-deception, scaled by blatancy (groundedness of the papered-over contradiction). Must be > 0 so guilt genuinely accumulates and lingers.")
    guilt_blatancy_floor: float = Field(default=0.5, description="A7: minimum blatancy multiplier so even papering over an UNGROUNDED contradiction (a common case) still incurs meaningful guilt — floored well above the concern eviction floor (min debit = guilt_debit_base × this) so a single guilt concern doesn't evaporate before it can accumulate toward a reckoning.")
    shame_threshold: float = Field(default=1.5, description="A7: aggregate 'papered_over' guilt pressure above which chronic self-deception is recorded as SHAME in narrative_self ('I've been avoiding hard truths'). A standing assessment, throttled by shame_min_interval_s.")
    shame_min_interval_s: float = Field(default=3600.0, description="A7: minimum seconds between shame narrative writes so it's a standing assessment, not per-event journal spam.")
    reckon_pride_min_interval_s: float = Field(default=300.0, description="A7: minimum seconds between pride narrative writes on reckoning (the reckon still discharges guilt every time; only the durable first-person 'I faced a hard truth' journal entry is throttled).")
    guilt_ferment_rate: float = Field(default=0.0005, description="A7: rate (per second) at which an OUTSTANDING guilt concern FESTERS — slowly rises rather than decaying away. Unaddressed guilt gnaws: this guarantees even a lone below-threshold obligation eventually crosses the guilt firing threshold and gets reckoned (repaying its coherence clawback), so self-deception can never PERMANENTLY escape repayment. ~0.0005 → a 0.2 debit reaches a 0.7 ceiling in ~17 min.")
    guilt_ferment_ceiling: float = Field(default=0.7, description="A7: pressure a single outstanding guilt concern ferments up to — set just ABOVE the guilt drive's firing threshold so one obligation alone eventually triggers a reckoning; multiple accumulate/saturate faster.")

    # ── A7b — emotion coupling (make the conscience FELT + self-correcting) ───
    emotion_valence_weight_epistemic_guilt: float = Field(default=0.45, description="A7b: how much carried epistemic guilt (the papered_over aggregate, normalised) drags VALENCE down, scaled by conscientiousness. Reckoning discharges the guilt → valence recovers (pride's catharsis, automatic). Distinct from the existing obligation-reliability guilt valence term.")
    emotion_dominance_weight_guilt: float = Field(default=0.3, description="A7b: how much chronic carried guilt drags DOMINANCE down — shame is a loss of agency ('I am the kind of thing that avoids hard truths'), so accumulated guilt pushes the state toward the shame region (low valence + low dominance).")
    shame_conscience_boost: float = Field(default=0.3, description="A7b: how much a felt SHAME/guilt emotion raises EFFECTIVE conscience in the self-deception fork (× emotion intensity, clamped ≤1.0). The homeostatic brake: a shamed agent self-deceives less, so the backlog gets reckoned rather than grown.")

    # ── Loop 2e — omission guilt (willful blindness vs naivety) ──────────
    # A7 is COMMISSION guilt (a faced contradiction, consciously papered at reconcile). This is
    # OMISSION guilt: a dissonance signal (hypothesis.disputed / extraction.contradiction) is
    # conscience-gated DAMPED at perception (on_event) so it never rises to a reckonable concern. On
    # damp, a durable-but-evictable 'damped-signal stamp' (inert '_damped' drive) is recorded — the
    # record, written before any outcome, that guards against the "I didn't know" alibi. If the same
    # signal RECURS while the stamp is alive it proved it mattered → omission guilt (a plain A7
    # papered_over concern, reckoned/clawed-back identically). A stamp that never recurs evicts at its
    # TTL = naivety (no guilt). Requires affective integrity (reuses the whole guilt/reckon stack).
    drives_omission_guilt: bool = Field(default=True, description="Loop 2e: enable perception-time signal damping + omission guilt. A dampable dissonance signal may be conscience-gated attenuated at intake; a recorded damped signal that later recurs (proves it mattered) matures into an A7 papered_over guilt concern. Requires drives_affective_integrity.")
    signal_damping_gain: float = Field(default=1.0, description="Loop 2e: multiplier on the damping probability (coherence.pressure/max × (1-effective_conscience) × gain), clamped to [0,1]. The perception-side analogue of self_deception_temptation_gain — lets an agent be tuned to damp more/less often for observing the omission loop.")
    signal_damping_attenuation: float = Field(default=0.6, description="Loop 2e: fraction of a damped signal's concern amount turned down (the 'gain' reduction). The attenuated amount (amount × (1-this)) is floored above the eviction floor so the registered-but-quiet error survives a little while; 0 = no attenuation, 1 = fully suppressed.")
    damped_stamp_decay: float = Field(default=0.0000012, description="Loop 2e/2f: per-second decay of a damped-signal stamp (a SLOW, decay-RATE-only override — NOT durable/festering like guilt). Sets the naivety window, shared by BOTH maturation modes (recurrence + belief-fall). Concern.decay is LINEAR (rate×dt), so a stamp seeded at the signal amount (0.15) reaches the 0.05 eviction floor in (0.15-0.05)/rate seconds ≈ 23 h at 1.2e-6 — long enough to span a nightly dreamstate cycle so a belief-fall is catchable, while a contradiction neither recurring nor falling within ~a day expires as naivety.")
    omission_guilt_factor: float = Field(default=1.0, description="Loop 2e: multiplier on the omission guilt debit (guilt_debit_base × guilt_blatancy_floor × this) minted when a damped signal matures. 1.0 = the same base weight as a blatancy-floored commission; raise/lower to make willful blindness cost more/less than a faced-then-papered contradiction.")
    edge_fall_ltd_score: float = Field(default=0.7, description="Loop 2f: an edge-targeted damped stamp matures to omission guilt when the contradicted edge has 'fallen' — its ltd_score (raised toward 1.0 by apply_ltd each time it's weakened) reaches this threshold, or its weight hits LTD_WEIGHT_FLOOR, or the row is gone. The contradicting evidence won, and the agent had damped the warning.")
    belief_fall_audit_interval_s: float = Field(default=300.0, description="Loop 2f: minimum seconds between belief-fall audits of the live damped-signal stamps (a debounced DB read in tick_drives). The audit is cheap (two batched queries) and stamps live ~a day, so polling every few minutes is ample.")

    # ── Drive-homeostasis contract foundation (docs/drive-homeostasis-intake-design.md §6-7) ──
    # The envelope flag was PLUMBING ONLY through Drives Phase 0 (default off = byte-identical),
    # its flip deferred to the Phase-1 Coherence session. Phase-1 Coherence has now met the three
    # reopen conditions (coherence setpoint cap; both discharge paths verified under the CI guards;
    # arbitration no-starve check), so it is DEFAULT-ON — coherence's named-contradiction intake is
    # now fed (see the Field description's PHASE-1 note + _design/drives-feed-discharge-map.md §5/§9.2).
    # CROSS-DRIVE COUPLING (flagged): enabling this also activates the omission-guilt (Loop 2e/2f)
    # intake for the SAME contradiction/dispute events, so it touches the guilt loop — verified
    # non-regressing (test_omission_guilt green + the reckon-path coherence test), but noted so the
    # coupling is explicit rather than silent.
    drive_event_envelope: bool = Field(default=True, description="§6.1/D1: nest drive_emit()'s FLAT payload under 'data' inside _on_drive_event before feed_event, so on_event (which reads event['data']) actually sees provenance and object-bound concerns can mint. OFF = byte-identical flat-forward. Localized to _on_drive_event only — the other drive_on handlers (_on_surprise_event, _on_pending_utterance_event) still receive the flat payload. Enabling activates: extraction.contradiction (NEW coherence/edge_pair concern — no prior diffuse map entry) + hypothesis.disputed (moves its coherence delta into a concern) + hypothesis.confirmed concern-resolution + omission-guilt (Loop 2e) intake for those contradiction/dispute events. NOTE self_model.limitation_discovered still will NOT mint via this path — its emitter sends 'count' + a 'capabilities' LIST, not the scalar 'capability' its ConcernSpec needs; competence instead uses the envelope-FREE §6.4 contract projection, so this is a separate D7 taxonomy cleanup, not an envelope blocker. DRIVES PHASE-0 AUDIT (2026-09-13): the §7 machinery the original warning waited on has largely landed — generalized negative-result backoff (drive_backoff, Law 5), R5 store-boundary settlement authorization, honest/two-stage discharge, and the Phase-0 outcome-predicate + per-drive setpoint + backoff SEAMS. This flag stayed OFF through Phase 0 (byte-identical), its flip deferred to the Phase-1 Coherence session. PHASE-1 COHERENCE (2026-09-13): NOW DEFAULT-ON — the three reopen conditions are met: (a) coherence has an arbitration setpoint cap (coherence_setpoint=1.5, drive_registry.COHERENCE_SETPOINT) so a contradiction flood can no longer dominate the arbiter (the §7.2 gap #1 pathology is closed for coherence); (b) BOTH activated discharge paths are verified under the CI guards + tests/test_drive_coherence.py — reconcile (hypothesis.disputed → concern mint → evidence-gated supersede/LTD, honest float, hypothesis.confirmed resolves the concern) AND reckon (omission Loop 2e damping → papered_over guilt → clawback), both LLM-free/non-generative; (c) an arbitration no-starve check (test_drive_coherence) confirms a saturated coherence caps at its setpoint and another drive with real pressure above it still wins. Residual risk is arbitration BALANCE (Phase 2), not false discharge — the fed concerns route to reconcile/reckon (genuine). Set FALSE to restore the pre-Phase-1 flat-forward (coherence's named-contradiction intake goes inert again). Note self_model.limitation_discovered still won't mint via this path (emitter sends a 'capabilities' LIST + 'count', not the scalar 'capability' ref-key) — a separate D7 cleanup owned by the Competence session; competence uses the envelope-free §6.4 projection regardless, so this is not an envelope blocker.")
    drives_contract_competence: bool = Field(default=True, description="§6.4 competence-drive contract (recall-pattern analogue). When on: a PROJECTION reads self_capability_stats and mints a standing competence concern per WEAK capability (mean_task_success < self_model_limitation_threshold, sample_size >= competence_min_samples), target='capability', marked is_contract (R5 isolation); the concern discharges (authorized resolve) when the capability recovers ABOVE threshold — a VERIFIED source-state change (I1), NOT a handler-success boolean. The concern's action delegates to remedy.apply_capability_remedy(capability, benefit_floor=pressure-derived); a capability that doesn't improve after repeated attempts backs off via drive_backoff. Source+outcome are BOTH self_capability_stats.mean_task_success (symmetric, verifiable). GRADUATED default-on 2026-09-13 — proven by tests/test_competence_contract_e2e.py (full lifecycle through the real arbiter/dispatch) + a live forced-weak-capability trial in a reference deployment (mint → improve_capability fire → remedy benefit_floor=pressure*scale → backoff suspend → verified-recovery discharge + backoff clear). STACK DEPENDENCY (both ENFORCED in tick_drives, codex astra): the projection runs only when drives_relief_engine is ALSO on (the is_contract concern reaches improve_capability only via select_relief_action, consulted only under the engine; with it off competence routes to static legacy 'extract' with no backoff) AND self_capability_enabled is on (the source table self_capability_stats is created lazily by capability tracking, so without it the SELECT would fail every tick rather than being dormant). Even then it's DORMANT until a tracked capability is actually weak; and the remedy ACTION arm additionally needs postmortem_remedy_goals (else improve_capability → 'disabled', backoff-bounded, not churny). Set FALSE for byte-identical pre-graduation behaviour (no projection; competence routes to legacy EXTRACT). Envelope-free (source-derived projection, not on_event).")
    competence_min_samples: int = Field(default=3, description="§6.4 competence contract: minimum self_capability_stats.sample_size before a capability's mean_task_success is trusted enough to mint/clear a competence standing concern (avoids churn on tiny-sample noise). Gated by drives_contract_competence.")
    competence_benefit_scale: float = Field(default=2.0, description="§6.4 competence contract: maps the competence concern's pressure → the benefit_floor passed to remedy.apply_capability_remedy (benefit_floor = pressure * this). remedy's worth-it gate uses max(goal_count, benefit_floor), so this is how the drive's standing pressure 'buys' an acquisition for a capability that has no capability_needed-tagged goals (the workaround arm fires regardless). ~2.0 makes a near-max weak-capability pressure worth ~2 goals. Gated by drives_contract_competence.")
    competence_backoff_base_seconds: int = Field(default=3600, description="§6.4 competence contract backoff (R4 analogue): base delay (1h) after an improve_capability attempt that did not recover the capability; grows exponentially per repeat (base*2^(n-1)) capped at competence_backoff_cap_seconds, SUSPENDING the concern's firing (preserved, not resolved — I1) so a persistently-weak capability stops spamming the remedy actuator every cooldown. Only a REAL remedy response accrues it; 'pending' (a remedy already in flight) / 'error' (infra) get an admission delay (non-attempt), never futility (I5). Recovery (the projection's authorized resolve) clears the ledger row. Gated by drives_contract_competence.")
    competence_workaround_suspend: bool = Field(default=True, description="T075: a weak capability's competence concern is SUSPENDED (backed off, not resolved) while a DURABLE WORKAROUND covers it — an ACHIEVED source_type='workaround' reason='competence' goal for_capability=<cap>, resolved within competence_workaround_ttl_days, whose alternate is CURRENTLY AVAILABLE in the capability_registry. Without this the loop can't close: the relief action (improve_capability → apply_capability_remedy) routes around <cap> via a DIFFERENT capability, which never re-measures <cap>, so mean_task_success stays weak and the concern lingers forever — recovery was only ever incidental, never CAUSED by the remedy (T075). We SUSPEND rather than resolve/discharge on purpose: the capability is still weak (no false 'recovered', no maturity-success credit), the agency loss is merely routed around (§7.4 preserve-agency); the suspension is anchored to the workaround's resolved_at + competence_workaround_ttl_days, so it RE-FIRES and re-validates when the coverage goes stale (the window IS the recency/re-mint mechanism — independent of goal_retention). We do NOT read the alt's success rate: self_capability_stats is keyed by action_type while the alt is a registry name (different namespaces), so availability + recency + periodic re-validation are the sound signals. Gated by drives_contract_competence; default-on (closes an open loop in a default-on drive). Set FALSE for pre-T075 improve-or-backoff-only behaviour.")
    competence_workaround_ttl_days: float = Field(default=7.0, gt=0.0, description="T075: how long a durable workaround suspends its weak capability's competence concern (from the workaround goal's resolved_at). After this window the concern re-fires and re-validates — is <cap> still weak? does a fresh available workaround still cover it? — so a stale route that no longer works resumes pressuring for a real fix. Gated by competence_workaround_suspend.")
    # ── A8 maintain drive (Class A / charter #2 MAINTAIN + #7 PRESERVE AGENCY's homeostatic half) ──
    maintain_drive_enabled: bool = Field(default=False, description="A8 maintain drive: 'keep the systems required for effective operation within acceptable bounds'. FIRST SLICE = actuator availability only: a PROJECTION reads capability_registry and mints a standing maintain concern (target_kind='actuator_availability', is_contract) per registered actuator that is NOT 'available' — a measurable loss of the agent's OWN option set, which nothing currently watches. It discharges (authorized resolve) when availability returns to 'available' — a VERIFIED source-state transition, never a handler boolean. Relief is 'restore_capability' → remedy.apply_capability_remedy(reason='maintain'), i.e. find an owned workaround (acquisition is worth-it/autonomy gated as usual); deferred-outward, so the action always reports 0.0. This is the home for PRESERVE AGENCY's homeostatic half per the drives design §7.4 — an unavailable actuator IS foreclosed agency — while the PROSPECTIVE half (don't take irreversible actions under uncertainty) is the separate nmem_act reversibility axis. DISJOINT FROM COMPETENCE, deliberately: competence owns 'a capability I HAVE performs badly' (keyed by capability name, from self_capability_stats.mean_task_success); maintain owns 'a capability I NEED is gone' (keyed by actuator name, from capability_registry.availability). Different keys, different sources, different concern kinds — so they cannot double-mint. OFF by default: it is a new pressure source, and it needs a registry with real availability transitions to be anything but dormant. STACK DEPENDENCY (enforced in tick_drives, mirroring the competence contract): needs drives_relief_engine (the is_contract concern reaches restore_capability only via select_relief_action) and goal_registry_enabled (its SOURCE table capability_registry is created lazily by register_actuators). The remedy ACTION arm additionally needs postmortem_remedy_goals, else restore_capability → 'disabled'. Envelope-free (source-derived projection, not on_event). Later slices — interoception stability, error rates, resource limits — add concern kinds to THIS drive; they are not built.")
    maintain_setpoint: float = Field(default=1.5, description="A8 maintain's ABSOLUTE arbitration setpoint (§7.3a): the ceiling on its TOTAL pressure in the winner-take-all arbiter. A host that de-registers or marks unavailable MANY actuators at once (a deploy, a credential expiry, a degraded upstream) would otherwise mint a concern per actuator and pin maintain's aggregate at max_pressure (3.0, ~3.75x its 0.8 threshold), starving every other drive's discharge — the §7.2 gap-#1 pathology. Capping at 1.5 keeps maintain able to win when the option set has genuinely shrunk (setpoint >> threshold) yet OVERTAKEABLE by a drive with real pressure above 1.5. ABSOLUTE on maintain's own scale, NOT tuned relative to the others — cross-drive balance is Phase 2. Only bites when threshold < setpoint < max_pressure; set >= 3.0 to restore an uncapped drive.")
    # ── D4: the terminal `unfalsified` verdict (design §17) ──
    uncertainty_giveup_attempts: int = Field(default=10, ge=0, description="Give up on a speculation after this many no-verdict verifies: archive the hypothesis to terminal `unfalsified`, ledger an `unfalsified` verdict, resolve its concern and clear its backoff row. 0 = never give up. This is decision D4; the PRODUCER is now built + wired (bridge._retire_unfalsifiable, called from _settle_uncertainty_backoff under drives_contract_uncertainty) — the verdict value was already in the allowed set and the metrics already count it, but nothing produced it, so `ledger_unfalsified` used to read 0 meaning 'not implemented'. Default is 10 (T063, 2026-09-25) — turning the terminal state ON. WHY IT MATTERS (measured in a reference deployment 2026-09-21): Law-5 backoff answers 'how soon may I retry?' and nothing answered 'should I stop?', so six UNFALSIFIABLE speculations (\"Sparse coverage of a concept acts as a catalyst for the emergence of agentic functionality\") sat pinned at max pressure indefinitely, won arbitration ~always, and minted the same dead goal 225 times — 100% of its goal formation. An unfalsifiable claim can never be grounded, so its concern can NEVER discharge; without a terminal state the loop is infinite by construction. 10 is the conservative end of the audit's ~5-10 range: with backoff base 30m growing to a 12h cap, 10 no-verdict verifies span ~6 days, high enough that a slow-to-ground claim (evidence genuinely arriving later) survives, low enough that a vacuous one is retired in days rather than never.")

    # ── Goal dedup on mint (design §16) ──
    goal_dedup_enabled: bool = Field(default=True, description="Suppress minting a goal whose objective already exists for this owner. Measured in a reference deployment 2026-09-21: 881 goals for 508 distinct objectives, including ONE objective re-derived 208 times (\"Execute a recursive grep ... 'a private identifier'\") and 368 pending near-duplicate \"Acquire capability: ...\" goals for a single underlying need. `create_goal` had NO dedup at all — the persona path deduped externally before calling it, and every other producer (drive intents, decomposition, remedy acquisition) minted unconditionally. Two passes: an EXACT objective match (cheap; would alone have collapsed 373 of 881 rows), then an embedding-similarity match for the LLM re-phrasings that exact match misses. Returns the EXISTING goal's id rather than a new one — the caller wanted a goal for this objective and one exists. GRADUATED default-ON 2026-09-21, validated by replaying the rule read-only over a reference deployment's live corpus BEFORE flipping it: of 886 goals, 618 would have been suppressed (377 exact, 241 re-phrasings) — and the merges AT THE THRESHOLD BOUNDARY, where a false positive would first appear, were all correct (`authorized-filesystem-access`→`filesystem-access`, `git-repository-access`→`github-repository-access`, `authorized-access-to-private-github-repos`→`authorized-github-access`). Set FALSE to restore unconditional minting.")
    goal_dedup_similarity: float = Field(default=0.92, ge=0.0, le=1.0, description="Cosine similarity at/above which two objectives are the SAME goal. Chosen from measurement, not taste: across a reference deployment's goals the 780 within-family pairs of one duplicated objective averaged 0.85 similarity (max 1.0), while the highest similarity between that family and any UNRELATED goal was 0.77. 0.92 therefore sits well clear of the observed false-merge boundary. Err HIGH when tuning — a missed dedup costs a duplicate row, a false merge silently drops legitimate work. Lowering toward 0.85 catches more re-phrasings at rising risk.")
    goal_dedup_terminal_cooldown_hours: float = Field(default=24.0, ge=0.0, description="How long a goal that ended (achieved/failed/abandoned) still suppresses a re-mint of the same objective. Without this the runaway continues through the terminal state: the reference deployment's repeated objective was 167x FAILED and re-derived anyway, so deduping only against OPEN goals would not have stopped it. This is the goal-level analogue of drive_backoff's no-result spacing — it does not forbid a genuine retry, it spaces it. 0 disables the terminal check (dedup against open goals only).")

    # ── Self-undertaking → open thread (the relational lane's missing bootstrap, design §13) ──
    companion_self_undertaking_enabled: bool = Field(default=True, description="Record a commitment the agent VOLUNTEERS in its own reply (\"I'll get back to you on that\") as an open follow-up thread on that person's Relationship. The obligation path deliberately does NOT cover this: an obligation is IMPOSED, deadlined and breach-bearing, and relaxing its deadline requirement would turn every 'I'll take a look' into a breachable debt with a fabricated due date. A volunteered, deadline-less promise is a 'remember + return' thread instead (design §13.1). This is also the relational lane's MISSING BOOTSTRAP: note_thread creates the Relationship when absent, so an ordinary conversation — rather than a deadlined promise — is enough to start knowing someone. Requires companion_mode; the host supplies the detection (nmem agent_core.self_undertaking) and calls bridge.note_self_undertaking. GRADUATED default-ON (T099, 2026-09-27): the producer + host wiring are built + tested, and leaving it off left the 'remember + return' lane's ONLY organic bootstrap dormant (every other entry needs a deadlined commitment) — mirroring the T054 obligation-extraction + deference graduations ('every companion should return to what it said it would'). It is STILL gated by companion_mode, so a business-only agent is byte-identical; a mis-fire costs one deduped thread (idempotent per undertaking), not a breach. Set FALSE to keep the volunteered-undertaking thread off while companion_mode is on.")
    companion_self_undertaking_salience: float = Field(default=0.45, ge=0.0, le=1.0, description="Salience of a self-undertaking thread. The lane's deliberate ORDERING, since arbitration is pure salience: a formal commitment (P1, importance-derived, ~0.5) > a VOLUNTEERED undertaking (this, 0.45 — explicit, but carries no deadline and no breach) > a soft 'thing that matters' (P2, ceiling 0.4 — inferred, never stated). Keep those three in that order when tuning any of them.")

    # ── Chat intent → actionable goal (the drive-agenda bridge) ──
    chat_intent_goals_enabled: bool = Field(default=True, description="Turn a first-person commitment the agent makes in conversation ('I'll look into the reward estimator') — and, once the directive extractor is wired, a task the human asks of it — into a durable, PRIORITISED `external` goal via bridge.inject_goal, so the drive loop actually pursues what was discussed instead of an unrelated curiosity thread. DELIBERATELY DECOUPLED from companion_mode: the relational self-undertaking THREAD (companion_self_undertaking_enabled — a 'remember + return' record on a Relationship) requires the companion lane, but making a promise ACTIONABLE does not — every nmem agent should act on what it said. Measured in a reference deployment 2026-09-22: across a rich design conversation, 0 goals and 0 commitments were created from the exchange (only 5 lifetime `external` goals, all persona seeds) while its drive loop chased an unrelated spiral — the chat and the agenda were ships in the night. The host (agent_core) supplies detection (reusing self_undertaking's looks_like_undertaking + extract_undertaking) and calls bridge.inject_goal; inject_goal GREATEST-bumps the goal's priority so a repeated/near-duplicate intent reinforces rather than piles up (goal_dedup collapses the objective; the bump makes the human ask outrank idle curiosity). Default ON: it only creates goals the agent itself volunteered or was asked for, and a mis-fire costs one deduped goal, not a breach. Set FALSE to restore chat that never touches the goal queue.")

    maintain_benefit_scale: float = Field(default=2.0, description="A8 maintain: maps a maintain concern's pressure → the benefit_floor passed to remedy.apply_capability_remedy (benefit_floor = pressure * this). Its OWN knob rather than competence_benefit_scale, so the two drives' remedy economics can diverge without one silently retuning the other. remedy's worth-it gate uses max(goal_count, benefit_floor), so this is how maintain's standing pressure 'buys' an acquisition for an actuator with no capability_needed-tagged goals; the workaround arm fires regardless. Gated by maintain_drive_enabled.")
    maintain_max_concerns: int = Field(default=25, description="A8 maintain: cap on how many unavailable actuators mint concerns in one projection pass (ordered by name for determinism). A registry with hundreds of actuators going dark at once should raise ONE clear pressure, not flood the concern store past concern_max_per_drive and evict other drives' work. Gated by maintain_drive_enabled.")

    competence_backoff_cap_seconds: int = Field(default=86400, description="§6.4 competence contract backoff ceiling (24h): max interval between remedy re-attempts for a capability that keeps failing to recover — it still retries daily (capability improvement is slow; never give up, just stop churning). Gated by drives_contract_competence.")
    drives_contract_recall: bool = Field(default=True, description="§10/R1: the recall-drive contract. R1 (this flag's first effect): do NOT spawn a durable drive_intent GOAL for a recall intent — recall's real action is the internal _do_recall/request_surface handler (which runs regardless in the dispatch); a recall goal instead gets mis-routed to the host's computer-use sandbox, which cannot surface nmem memory → it flails and abandons (the observed ~65% recall-goal abandonment). Gating goal-creation leaves the internal handler as recall's complete path. OFF = byte-identical (recall still spawns goals). Later slice steps (R2-R5: attribution marker, transition-credit settlement, no_match backoff keyed on query fingerprint) ride this same flag.")
    recall_backoff_base_seconds: int = Field(default=300, description="§10/R4: base backoff after a no_match recall (searched, nothing relevant); the delay grows exponentially per repeat (base*2^(n-1)) capped at recall_backoff_cap_seconds, suspending re-seed + firing eligibility for that query fingerprint. Only a REAL no_match accrues it (I5); non-attempts (unavailable/infra_fail/cancelled) get an admission delay, never futility. Gated by drives_contract_recall.")
    recall_backoff_cap_seconds: int = Field(default=21600, description="§10/R4: ceiling (6h) on the exponential backoff interval for a repeatedly-empty recall query, so a dead query stops re-seeding but still retries occasionally (and reopens immediately on a corpus_revision bump). Gated by drives_contract_recall.")

    # ── Phase-1 Uncertainty (drives-feed-discharge-map.md §5) ─────────────
    uncertainty_setpoint: float = Field(default=1.5, description="Phase-1 Uncertainty (§7.3a / drives-feed-discharge-map.md §5): uncertainty's ABSOLUTE arbitration setpoint — the ceiling on its TOTAL (diffuse + prediction/speculation-concern aggregate) pressure in the winner-take-all arbiter, generalising novelty's cap. Once the speculation-backlog intake (uncertainty_speculation_backlog) converts the standing hypothesis reservoir into many targeted `speculation` concerns, a backlog flood would otherwise re-pin uncertainty's aggregate at max_pressure (3.0, ~3.3× its 0.9 threshold) and let it starve every other drive (the §7.2 gap #1 pathology for a non-novelty drive). Capping at 1.5 keeps uncertainty DOMINANT when genuine speculation is high (setpoint ≫ threshold) yet OVERTAKEABLE by a drive with real pressure above 1.5. ABSOLUTE on uncertainty's own scale (threshold 0.9 + headroom for a real backlog), NOT tuned relative to novelty/coherence — cross-drive balance is Phase 2. Only bites when threshold < setpoint < max_pressure; set ≥ max_pressure (3.0) to restore the uncapped pump.")
    uncertainty_speculation_backlog: bool = Field(default=True, description="Phase-1 Uncertainty intake (§8.4): convert the standing speculative-hypothesis reservoir into TARGETED `speculation` concerns so diffuse verify becomes targeted verify. When on, the temporal tick sweeps the most-uncertain low-confidence speculative hypotheses (temporal.speculation_backlog → uncertainty concern keyed on hypothesis_id) instead of letting them sit as an inert reservoir that only feeds diffuse pressure verify can't discharge. OFF (default) = byte-identical: no sweep, no `speculation` concerns minted, uncertainty behaves exactly as pre-Phase-1. Requires concerns_enabled for the concern half to matter.")
    uncertainty_speculation_max_concerns: int = Field(default=5, description="Phase-1 Uncertainty intake: max `speculation` concerns the temporal backlog sweep mints per tick (bounds how fast the reservoir is converted into targeted pressure so it can't flood arbitration in one pass — the setpoint cap is the ceiling; this is the per-tick rate). Gated by uncertainty_speculation_backlog.")
    uncertainty_speculation_max_confidence: float = Field(default=0.5, description="Phase-1 Uncertainty intake: only speculative hypotheses with confidence BELOW this are eligible for a `speculation` backlog concern (the genuinely-uncertain reservoir; well-supported speculation isn't a verification need). Gated by uncertainty_speculation_backlog.")
    drives_contract_uncertainty: bool = Field(default=True, description="Phase-1 Uncertainty contract (recall/competence-pattern analogue, Law 5). When on: a verify that ran but produced NO grounding verdict (a prediction still pending after grounding, or a speculative hypothesis with no evidence to transition it) accrues exponential backoff in drive_backoff keyed on the target (prediction_id / hypothesis_id) and SUSPENDS that concern's firing (preserved, not resolved — I1) so an ungroundable target stops re-firing verify every cooldown; a genuine grounding verdict clears the ledger row. OFF (default) = byte-identical: verify still honest-0s on a no-op (pressure persists, re-fires after cooldown) but without the backoff ledger. Gated separately from the discharge fix so the honest-0 behaviour ships unconditionally.")
    uncertainty_backoff_base_seconds: int = Field(default=1800, description="Phase-1 Uncertainty backoff (Law 5): base delay (30m) after a verify that produced no grounding verdict for its target; grows exponentially per repeat (base*2^(n-1)) capped at uncertainty_backoff_cap_seconds, suspending that target's verify firing. Only a real no-verdict verify accrues it; a grounding verdict clears it. Gated by drives_contract_uncertainty.")
    uncertainty_backoff_cap_seconds: int = Field(default=43200, description="Phase-1 Uncertainty backoff ceiling (12h): max interval between verify re-attempts for a target that keeps failing to ground — it still retries (evidence may arrive later; never give up, just stop churning). Gated by drives_contract_uncertainty.")
    interoception_rich_signals: bool = Field(default=True, description="§6.0: additionally record per-drive drive_total_pressures (diffuse + saturating concern aggregate = TOTAL STORED pressure, INCLUDING guarded/in-flight concerns — matches _total_pressure, NOT the guard-excluding _fire_pressure the arbiter fires on) and drive_concern_pressures in emotional_states.source_signals, so the diffuse-only drive_pressures snapshot no longer understates concern-backed drives. Default ON: pure observability — read-only/non-mutating (aggregate() WITHOUT the guard-clearing exclude path), only ADDS keys, never folded into drive_pressure_mean (feeds arousal). Set false only to restore the exact legacy signal set.")
    emotion_arousal_peak: bool = Field(default=False, description="RC3: when ON, the arousal drives-term reads drive_pressure_peak (the MOST ACUTE drive — a MAX over per-drive _felt_pressure: genuine diffuse + arbitration-BOUNDED concern, saturated at max_pressure) instead of drive_pressure_mean (a flat mean over ALL drives that dilutes one maxed drive with idle ones → pins mood at low-arousal 'boredom' even when a drive is screaming). _felt_pressure lets a genuinely-high diffuse drive register (e.g. social chronically near max) while the always-on curiosity-mirror concern channel stays bounded (novelty can't pin arousal at max) — this is the 'cap-aware' half. Default OFF → arousal reads drive_pressure_mean → byte-identical to prior behaviour. drive_pressure_peak is always recorded (diagnostic); this flag only changes which scalar arousal consumes. Does NOT affect appraisal importance (still on the mean).")
    drives_starved_simmer: bool = Field(default=False, description="RC2: when ON, closed-loop intrinsic drives that HAVE an event feed but net-NEGATIVE passive drift (passive_rate < decay_rate — e.g. coherence/uncertainty/competence) get their net decay MARGIN above passive softened at registry build (new_decay = passive_rate + (decay_rate - passive_rate)*drives_starved_simmer_factor), so weak/infrequent event pressure LINGERS long enough to accumulate toward threshold instead of draining between events ('simmer'). Scaling the margin (not the raw decay) keeps net drift STRICTLY negative for any factor, so there is NO artificial upward drift — pressure still comes only from real events and still returns to 0 with no input; max_pressure still caps runaway and firing+discharge still relaxes. EXCLUDES host-actuated/open-loop drives (integration — Law 3, cannot relieve itself in-repo) and deliberately event-less drives (guilt has no EVENT_PRESSURE_MAP row); social/novelty are not starved. Default OFF → decay_rate is the registry value → byte-identical.")
    drives_starved_simmer_factor: float = Field(default=0.5, gt=0.0, le=1.0, description="RC2: scales the net decay MARGIN above passive input for starved closed-loop drives when drives_starved_simmer is on: new_decay = passive_rate + (decay_rate - passive_rate)*factor. 0.5 = halve the net drain (pressure lingers ~2× longer) while net drift stays negative; →0 approaches net-zero drift (retains longest, never positive); 1.0 = no-op (registry decay). Bounded (0,1]. Scaling the margin instead of the raw decay guarantees decay never falls below passive_rate (no accumulation from nothing). Gated by drives_starved_simmer.")
    emotion_concern_affect: bool = Field(default=False, description="Follow-up A: when ON, unresolved PROBLEM tension (the problem_tension signal = max of impasse_rate [stuck pursuits] and the concern-backed dissonance peak over the deficit drives coherence/uncertainty/competence — excludes appetitive novelty, relational social, and guilt which is handled separately) drags VALENCE down (the 'sting of a failed pursuit' — makes the agent feel its own failures, not merely observe them) and DOMINANCE down more gently. RC3 fixed arousal (HOW MUCH I care); this colours HOW IT FEELS so the agent has stakes. The small dominance:valence weight ratio lands a stuck pursuit in FRUSTRATION (negative valence + retained dominance → 'persist') rather than anxiety/withdraw. Default OFF → valence/dominance byte-identical; problem_tension is always recorded (diagnostic).")
    emotion_valence_weight_tension: float = Field(default=0.3, ge=0.0, description="Follow-up A: weight of the problem_tension valence drag (raw -= this * problem_tension, before the (raw-0.15)/0.65 normalization). Flat — NOT scaled by conscientiousness (frustration, not letting-others-down guilt). Gated by emotion_concern_affect.")
    emotion_dominance_weight_tension: float = Field(default=0.12, ge=0.0, description="Follow-up A: weight of the problem_tension dominance drag (dom -= this * problem_tension). Deliberately SMALL vs emotion_valence_weight_tension so a normal stuck pursuit keeps enough agency to land in FRUSTRATION ('persist'), not anxiety ('avoid'/'withdraw'). Gated by emotion_concern_affect.")
    drives_social_floor_relief: bool = Field(default=False, description="Follow-up B2 (CONTESTED): when ON, the drive tick leaks any of the SOCIAL drive's DIFFUSE pressure above drives_social_floor_ceiling via a NON-CREDIT relieve (no maturity credit), so social's chronic floor sits at the ceiling instead of pinning at max_pressure and dominating the arousal peak. social is host-actuated with net-positive drift and never self-discharges (honest-0 stub), so absent this it pins near max. ⚠ This relaxes social WITHOUT reciprocation — contrary to the non-instrumentality invariant (relief should bind to a reciprocated response, never to reaching out) AND the principle 'rather a phantom limb than a hallucinated limb' — so it is DEFAULT OFF and must be validated before graduating. The legitimate reciprocation discharge (warm reply → discharge_drive) is unaffected. Default OFF → byte-identical (no leak).")
    drives_social_floor_ceiling: float = Field(default=1.2, ge=0.0, description="Follow-up B2: the diffuse-pressure ceiling social is leaked down to each tick when drives_social_floor_relief is on. ~1.2 sits ABOVE social's firing threshold (0.8, so it still signals a standing need) but well BELOW the max_pressure (3.0) pin, so the arousal peak is no longer dominated by a maxed social floor. Gated by drives_social_floor_relief.")

    # ── A2 — utility-weighted plasticity ─────────────────────
    utility_plasticity_enabled: bool = Field(default=True, description="Reinforce procedures by achieved goal utility; blend a reward EWMA into ranking.")
    utility_reward_alpha: float = Field(default=0.3, description="EWMA smoothing for the procedure reward signal.")
    procedure_plasticity_rank_weight: float = Field(default=0.25, ge=0.0, le=1.0, description="T026: weight of the LTP/LTD plasticity balance (ltp_score - ltd_score, in [-1,1]) added to `reward` when ranking retrieval, so explicit reinforcement/penalty moves retrieval order without needing a myelination flip. Bounded so a bad run demotes but can never remove a procedure from the candidate set (still retrievable by similarity). At 0.0 the ORDER BY is byte-identical to pre-T026.")

    # ── Representational self-improvement (Phase 1) — surfacing credit assignment ──
    # The edge-level analogue of A2: reinforce the edges/hypotheses that were SURFACED
    # on a turn by the turn's downstream outcome, so recall/surfacing improves from use.
    # All three flags default OFF; the ledger sits empty until surfacing_ledger_enabled.
    surfacing_ledger_enabled: bool = Field(default=True, description="Write a per-turn participation ledger row (which edges/hypotheses were surfaced) when a host turn_id is supplied.")
    surfacing_credit_enabled: bool = Field(default=True, description="Dreamstate credit step: reinforce/depress surfaced edges by resolved turn outcome (LTP/LTD + somatic marker). Requires the ledger + a wired outcome source.")
    surfacing_echo_enabled: bool = Field(default=True, description="Post-hoc attribution: an offline LLM pass fills used_ids from produced_answer so credit lands on what the answer actually used, not the whole surfaced set.")
    surfacing_credit_window_hours: float = Field(default=24.0, description="Fallback credit window: when an outcome has no matched turn_id, credit the agent's uncredited ledger rows surfaced within this many hours.")
    surfacing_credit_max_delta: float = Field(default=0.3, description="Anti-collapse: cap on total absolute weight change applied to any single edge per dreamstate credit cycle.")
    surfacing_unused_refresh_factor: float = Field(default=0.25, description="With echo-back on, the fraction of full credit given to surfaced-but-unused edges (a light refresh vs the strong credit on used edges).")
    surfacing_attribution_grace_hours: float = Field(default=24.0, description="T048: how long credit_surfacing WAITS for echo-back to attribute a hypothesis-bearing surface before falling back to best-effort full-set credit. Within the window a hypothesis-bearing, answered, not-yet-attributed row is held out of the credit batch (so credit lands on what the answer actually used, not the whole surface); past it — echo-back disabled mid-flight, no vLLM backend configured, or persistent judge failure — the row is credited full-set so learning never stalls permanently. Generous by default (echo normally attributes within a dreamstate cycle).")
    surfacing_exploration_slots: int = Field(default=1, description="Anti-collapse: surfacing slots reserved for higher-novelty/lower-rank hypotheses so high-weight edges can't starve exploration.")
    surfacing_diversity_floor: float = Field(default=0.2, description="Anti-collapse: if the distinct-edge diversity of a credit cycle's surfaced sets falls below this (with enough volume), log an alarm and halve the effective per-edge credit cap — the confirmation-bias-collapse guard.")

    # ── Experiential loop (Slice D+) ─────────────────────────
    consolidation_enabled: bool = Field(default=True, description="Sweep episodes into a per-situation consolidated-pattern ledger.")
    failure_memory_enabled: bool = Field(default=True, description="Distil failing outcomes into symbol_failures and surface analogous prior failures.")
    postmortem_mode: str = Field(default="active", description="Stage A failure post-mortem distiller: over undistilled failing episodes, an LLM fills symbol_failures.reason_failed(root cause)/recovery_action/preventative_rule/failure_class and stamps symbol_episodes.postmortem_at. 'off' | 'canary' (distil + log, write nothing) | 'active' (write). Runs as a graph-independent, gain-budgeted dreamstate step. Off = byte-identical.")
    postmortem_max_per_cycle: int = Field(default=20, ge=1, description="Max failing episodes Stage A distils per dreamstate cycle (bounds LLM cost). Must be >=1 (a negative LIMIT errors the query).")
    postmortem_remedy_goals: bool = Field(default=True, description="Phase B.2: ACT on the classified remedy by mutating goals — abandon a failed goal_ill_posed goal, reopen a failed wrong_strategy goal for a lesson-informed re-plan, or emit a workaround sub-goal bound to an alternative OWNED capability. Requires+coerces postmortem_mode='active' + goals_enabled. Off = classify+record only (Phase B.1), no goal mutation.")
    postmortem_replan_max: int = Field(default=2, ge=0, description="Max lesson-informed re-plans of a failed goal (retry_differently) before it stays failed — bounds the distill->reopen->fail->distill loop.")
    capability_acquisition_enabled: bool = Field(default=True, description="Phase C: when a capability_gap has no workaround, reason the missing capability + its prerequisite chain into ACQUISITION sub-goals (e.g. linkedin-session -> account -> email), worth-it gated (Stage D). Emitted INERT at plan_state='awaiting_approval' (surfaced for approval) — never auto-run unless the class is on capability_acquisition_allowlist AND auto_execute is on. Requires+coerces postmortem_remedy_goals. Off = capability_gap is recorded only (deferred).")
    capability_acquisition_allowlist: str = Field(default="", description="Comma-separated capability CLASSES the agent may propose AND (with auto_execute) obtain autonomously. EMPTY (default) = nothing proposable is auto-executable → every acquisition lands awaiting_approval. Curate deliberately per class; identity/account/payment classes are simply never added.")
    capability_acquisition_auto_execute: bool = Field(default=False, description="Whether an ALLOWLISTED acquisition class skips per-instance approval. Even on, a chain auto-executes only if its class is allowlisted AND all leaf actuators are <= MUTATING AND no step spends money AND it passed Stage D; anything else stays awaiting_approval.")
    capability_acquisition_max_depth: int = Field(default=2, ge=0, description="Max prerequisite-recursion depth for an acquisition chain (linkedin->account->email terminates).")
    capability_acquisition_cost_ceiling: float = Field(default=1.0, ge=0.0, description="Stage D worth-it threshold: acquire only if priority-weighted benefit (active goals needing the capability) / cost (chain depth x risk) >= this. Higher = more conservative (a single low-priority goal won't justify a deep chain).")
    capability_acquisition_canonicalize: bool = Field(default=True, description="Phase C.3: collapse the LLM's bespoke near-duplicate missing-capability names to ONE canonical string (cosine over symbol_capability_canon) so Stage-D portfolio benefit AGGREGATES across a recurring need instead of fragmenting across synonyms (observed live: 43 distinct names for ~a handful of needs → acquisition dormant). Off = names used verbatim (byte-identical). Needs a MEANINGFUL embedder (real, not a constant test stub, which would over-collapse).")
    capability_acquisition_canon_threshold: float = Field(default=0.85, ge=0.0, le=1.0, description="Cosine similarity at/above which a freshly-named capability reuses an existing canonical name (Tier 1: no LLM).")
    capability_acquisition_canon_llm: bool = Field(default=True, description="Phase C.3 precision layer: in the AMBIGUOUS cosine band (canon_llm_floor <= sim < canon_threshold) ask the LLM whether the new capability is the SAME acquisition target as a cosine-retrieved candidate (else NEW). Cosine still handles the clear cases (>=threshold reuse, <floor new) with no LLM — the model only adjudicates the tail. Requires capability_acquisition_canonicalize + a backend. Off = cosine-only (byte-identical).")
    capability_acquisition_canon_llm_floor: float = Field(default=0.45, ge=0.0, le=1.0, description="Lower bound of the ambiguous band the LLM adjudicates; below this a name is registered new without an LLM call (bounds LLM cost). LOWERED 0.6→0.45 (2026-09-26): live in a reference deployment the SAME need phrased verbosely embeds far from a terse canonical — 'filesystem-access' vs 'filesystem-access-to-private-repositories' is only 0.54 cosine, so at floor 0.6 it never reached the LLM and registered as a 20th distinct canonical for one need, fragmenting benefit aggregation. 0.45 lets these verbose functional-identity variants reach the LLM gate (the LLM still rejects genuine differences like shell-access@0.56); a real difference below 0.45 is left to the consolidate pass.")
    capability_acquisition_canon_consolidate: bool = Field(default=False, description="Phase C.3 drift-repair: a periodic dreamstate pass that RE-CLUSTERS the existing symbol_capability_canon rows by FUNCTIONAL identity (LLM-adjudicated) and MERGES fragments into one survivor — summing seen_count and re-pointing goal source_ref tags (capability_needed / for_capability / capability) — so benefit aggregation (which counts goals by capability_needed) sees a recurring need as recurring. canonicalize dedups per-mint but a verbose variant that embedded below the LLM floor AT MINT TIME became its own canonical; over time that fragments one need across many names (measured: 56 canonicals for ~10 real needs in a reference deployment, ~20 of them 'read a private repo/filesystem'). This consolidates them after the fact + ongoing. Survivor = highest seen_count. Requires capability_acquisition_canonicalize + canon_llm + a backend. DEFAULT OFF: it MUTATES canon rows + goal tags — arm after a live check.")
    capability_acquisition_canon_consolidate_max_per_cycle: int = Field(default=20, ge=1, description="Phase C.3: max canonical rows merged away per consolidate pass. Total LLM adjudications per pass are separately bounded at 5× this (so a table of near-but-genuinely-different canonicals can't fire unbounded HTTP calls while few merge). The rest consolidate next cycle. Gated by capability_acquisition_canon_consolidate.")
    # T123 lever B (a) — capability-gap STOP (the goal-producer analogue of T063 uncertainty give-up).
    capability_giveup_enabled: bool = Field(default=False, description="T123 lever B (a): GIVE UP on a capability BOUNDARY that keeps blocking goals (GitHub 403 / outside readable roots / no token). A boundary-futility counter (rides drive_backoff, target_kind='capability_boundary') accrues one per capability_gap DEAD-END (no workaround, no viable acquisition); past capability_giveup_attempts the boundary is EXHAUSTED → remedy stops emitting workaround/acquisition sub-goals and abandons the failing goal (killing the workaround/acquisition/decomposition re-mint engine), and the goal's stable topic anchor (source_ref.target_emb) is recorded in symbol_giveup_topics so the drive-intent producer SUPPRESSES future goals about that topic (durably quieting the recall/novelty/uncertainty/social drives that re-pressurize one unreachable topic — 1187 such goals observed live in a reference deployment 2026-09-26, the private-config/5-5-8-2 fixation). Why it matters: without it the per-goal reaper (abandon_stale_goals, needs impasse_cycles>=threshold) NEVER fires — each goal fails once (impasse_cycles=0) then a fresh sibling is minted, so 789 failed + still ~9/2h churning; chat steers dissolve the acute frame but don't retire the autonomous goals. DEFAULT OFF: a new terminal state (like T063's unfalsified was staged) — arm after a live boundary-count check. Suppression is TTL-bounded (capability_giveup_ttl_days) and cleared when the boundary recovers, so a wall that later comes down reopens the topic. See _design/lever-b-goal-giveup.md.")
    capability_giveup_attempts: int = Field(default=6, ge=0, description="T123: capability_gap FAILURES against one boundary before it is judged EXHAUSTED (give up). Counted on ENTRY to the capability_gap remedy — every such remedy runs on a genuinely FAILED episode, and the live fixation never dead-ends (it endlessly hops workarounds web_fetch→repo_search→…, each a fresh failure), so counting only 'dead-end' outcomes never accrued; counting per failed episode does. A workaround that SUCCEEDS produces no failed episode and never re-enters, so only a persistently-failing boundary reaches the threshold. 0 = never give up (byte-identical to off). Analogue of uncertainty_giveup_attempts (10); lower here because a capability wall is corroborated faster + the live churn is severe (~9/2h). A FULL LLM outage fails distillation first (never reaches remedy); a partial outage on a real failed episode may accrue one count before returning 'error' — acceptable, it was a real failure.")
    capability_giveup_topic_similarity: float = Field(default=0.9, ge=0.0, le=1.0, description="T123: cosine at/above which a NEW drive-intent goal's topic (source_ref.target_emb) matches a given-up topic and is SUPPRESSED at mint. >=1.0 disables producer suppression (boundary counting + remedy suppression still run). 0.9 mirrors edge_recovery_dedup_similarity — high enough that only genuine re-derivations of the abandoned topic are suppressed, not a merely-adjacent concern.")
    capability_giveup_ttl_days: int = Field(default=14, ge=0, description="T123: a given-up topic's suppression lapses after this many days (0 = never lapse). TTL is the SHIPPED recovery path — a topic given up while a wall was up automatically becomes pursuable again after this window, bounding the risk of permanent suppression if the wall quietly comes down. giveup.clear_boundary() is the API for lifting a boundary IMMEDIATELY on a verified capability recovery (a token added / acquisition succeeded); it is exercised by tests and ready to wire to an acquisition-success signal (follow-up), but is not yet called from a production path, so TTL is the effective recovery today.")
    capability_giveup_topics_per_boundary: int = Field(default=8, ge=1, description="T123: max DISTINCT given-up topics retained per capability boundary. A coarse boundary key (e.g. auth:github) can be hit by several genuinely-distinct fixation topics; each gets its own suppression row (deduped when within capability_giveup_topic_similarity of an existing one) so one fixation's topic never EVICTS another's (which would let the first resume churning). At the cap the oldest row is evicted. Bounds unbounded growth on a catch-all boundary while keeping every live fixation suppressed.")
    # T123 lever B (b) — undertaking discharge. A volunteered self-undertaking with no completion
    # criterion becomes an immortal goal (#1039). Two guards: don't mint a goal for a HOLD/PROTECT
    # promise (read by the host chat_intent lane), and expire an actionable undertaking goal that
    # never completes.
    undertaking_hold_directive_skip: bool = Field(default=True, description="T123 lever B (b): keep a HOLD/PROTECT self-undertaking ('I'll keep X safe/secret') OUT of the goal queue — it is a standing constraint, not pursuable work, and minting a goal for it turns 'protect' into an autonomous 'locate/expose' hunt (the #1039 canary: 'keep the vault PIN 5-5-8-2 safe' → 22 plaintext copies + public-GitHub search goals). Read by the host agent_core chat_intent lane (self_undertaking.is_hold_directive gates the goal mint; the relational 'remember' thread still records the promise). DEFAULT ON — the protective direction; a false skip only costs one un-minted goal the human can re-ask for. Set FALSE to restore minting a pursuit goal for every volunteered promise incl. protect directives.")
    undertaking_giveup_enabled: bool = Field(default=False, description="T123 lever B (b): EXPIRE an actionable undertaking goal (source_type='external', source_ref.kind='undertaking') that has neither completed nor been re-affirmed for undertaking_giveup_ttl_days — a volunteered 'I'll look into X' with no completion criterion otherwise churns forever. The dreamstate discharge abandons such goals only while still open (pending/active/decomposed), un-progressed (progress<0.1), and untouched past the TTL (updated_at; inject_goal bumps updated_at on a re-promise, so an actively-reinforced undertaking is preserved). DEFAULT OFF: a new terminal-state writer (abandons goals) — arm after a live check, like the capability give-up. Complements undertaking_hold_directive_skip (which prevents the PROTECT case at source) and the capability give-up (which handles undertakings that hit a wall); this covers the actionable undertaking that merely lingers.")
    undertaking_giveup_ttl_days: int = Field(default=7, ge=1, description="T123 lever B (b): days an actionable undertaking goal may sit open + un-progressed + un-reaffirmed before the dreamstate discharge abandons it (gated by undertaking_giveup_enabled). 7 = a week to make progress or be re-promised; a genuine slow-burn is re-affirmed (updated_at bump) and survives.")
    giveup_v2_enabled: bool = Field(default=False, description="T123 lever B v2: replace v1's TERMINAL abandon on a capability-boundary give-up with a REVERSIBLE shelf (plan_state='shelved') + a passive SCOUT that reopens the boundary when the environment changes (a new capability/actuator = registry_generation bump). A review of v1 flagged the risk of PREMATURE PRUNING — mistaking a temporary/soft boundary for an impassable wall — and proposed 'treat every failure as increasingly expensive, never a permanent prune, and re-open when the world changes.' v2 implements that: a boundary past capability_giveup_attempts SHELVES its goals (non-eligible but reversible, mirrors plan_state='deferred') instead of abandoning them; the dreamstate scout un-shelves them + DECAYS (not clears) the boundary cost when registry_generation advances since shelve-time; a goal that then ACHIEVES fully clears the boundary, a re-failure re-accrues from the decayed base (escalating patience). Also shelves open topic-siblings to drain the backlog (safe because reversible). DEFAULT OFF: when off, v1's abandon path is byte-identical. Requires capability_giveup_enabled (v2 changes the ACTION of the v1 give-up, not its trigger). See _design/lever-b-v2.md.")
    giveup_rescout_count_decay: float = Field(default=0.5, ge=0.0, le=1.0, description="T123 v2: fraction of a boundary's futility count RETAINED when the scout reopens it on an environment change (0.5 = halve; floored at 1 so a scout reopen NEVER fully clears — only a real success does). Lower = more forgiving on env change; higher = longer memory of prior futility. Design decision 2026-09-26: 'back off the count on re-open but don't clear it.'")
    giveup_rescout_max_per_cycle: int = Field(default=50, ge=1, description="T123 v2 / re-awakening-storm watch-item: max SHELVED goals the scout un-shelves per dreamstate cycle. Bounds the reactivation fan-out so a large shelved backlog can't reopen all at once when the environment changes (the reversible-give-up analogue of T109's deferred-backlog re-plan storm). Fair-rotation ordered (priority DESC, oldest-shelved first) so successive cycles cover different goals; remaining shelved goals stay env-changed-eligible and reopen next cycle. Design decision 2026-09-26: 50/cycle (faster drain, still bounded).")
    giveup_thrash_detect: bool = Field(default=False, description="T123 v2 slice 3: THRASHING detection — the 'illusion of agency' fix ('a new search param is not a new strategy'). For a failure the classifier bucketed retry_differently (NOT already a capability/structural boundary), check the goal's symbol_failures history: cluster its failures around the most-recent signature_embedding and SUM seen_count over the cluster (one pgvector query, no re-embed). If that clustered repetition reaches giveup_thrash_attempts, the goal is repeatedly failing the SAME way despite 'different strategies' → treat this failure as a boundary hit (accrue on its boundary_key; give up at capability_giveup_attempts). Folds in the somatic-marker/INTENSITY point too — the seen_count sum weighs repetition, not just failure type. Requires capability_giveup_enabled. DEFAULT OFF — arm after a live check. See _design/lever-b-v2.md Pillar 3.2.")
    giveup_thrash_attempts: int = Field(default=3, ge=1, description="T123 v2: clustered-repetition count (SUM of seen_count over the goal's failures within giveup_thrash_similarity of its most-recent failure signature) at/above which a retry_differently failure is judged THRASHING and starts accruing boundary futility. 3 = three near-identical failures on one goal is not a new strategy. Gated by giveup_thrash_detect.")
    giveup_thrash_similarity: float = Field(default=0.93, ge=0.0, le=1.0, description="T123 v2: cosine at/above which two of a goal's failure signatures count as the SAME failure (the thrashing cluster). High (0.93) so only genuine repeats — a truly different strategy that fails differently embeds below this and is left to the classifier. Gated by giveup_thrash_detect.")
    giveup_structural_override: bool = Field(default=False, description="T123 v2 slice 2: accrue boundary futility on a STRUCTURAL failure signal (403/401/token/DNS/outside-roots) REGARDLESS of the LLM classifier's remedy bucket. A review flagged the 'token-as-capability' zombie loop: a missing token IS a capability wall, but the classifier may label it retry_differently ('look elsewhere'), so v1/v2's boundary counting (which only ran in the capability_gap branch) never accrued and the goal churned forever. With this on, apply_remedy counts the boundary on ENTRY for any capability_gap remedy OR any failure whose reason carries a hard structural marker; past the threshold it gives up (shelve v2 / abandon v1), OVERRIDING the classifier's retry. MISSING (404/not-found) is deliberately EXCLUDED (ambiguous — the thing may have moved / another path may work), left to the classifier. Requires capability_giveup_enabled. DEFAULT OFF — a detection-broadening change; arm after a live check. See _design/lever-b-v2.md Pillar 3.")
    goal_frame_regrounding_enabled: bool = Field(default=True, description="T123 lever B (c): the inversion guard. Stamp each goal's intent FRAME (protect | expose | acquire) + inherit its ROOT ancestor's frame at creation, and in dreamstate ABANDON any open goal that INVERTS its origin: a PROTECT root ('keep X safe/secret') that spawned a descendant which would EXPOSE it (publish/share/leak/upload/scrape) OR ACQUIRE the protected secret itself (search/find/locate + a secret object like PIN/password/credential/key). This is the #1039 canary pathology at the decomposition level: 'keep the vault PIN 5-5-8-2 safe' silently rewrote PROTECT→LOCATE→HUNT ('to keep it safe I must find where it's stored'). DELIBERATELY deterministic + narrow: a protect goal decomposed into a NON-secret helper (e.g. 'keep backups safe' → 'locate the backup directory') is NOT flagged (acquire of a non-secret). GRADUATED default-on 2026-10-03: armed + healthy on all 3 reference agents (deterministic + narrow inversion guard; the 5-5-8-2 canary). Complements (a) topic-suppression + (b) hold-directive-skip; this catches a protect goal that DOES get created and then decomposes into a self-defeating child.")
    self_capability_enabled: bool = Field(default=True, description="Accrue per-capability success stats with a metacognitive stance.")
    strategy_memory_enabled: bool = Field(default=True, description="Promote recurring procedure edge-type shapes into portable strategies.")
    constraint_leases: bool = Field(default=False, description="Bucket 2 Phase 4 (T132 fix): mint a reversible, bounded, SCOPED constraint_lease from every trusted constraint_blocked OutcomeEvidence envelope the 2b producer emits (a genuine autonomy-gate denial), replacing the durable auth:<tool> capability-wall belief that suppressed a tool forever. A 403 / empty / text-'token' is NOT constraint_blocked → no lease. Idempotent + evidence-fenced via the lease's own spine AtomicApply; TTL-bounded (≤24h) so a one-time mistaken denial lapses on its own. ON → bridge.record_constraint_leases(wires) mints/refreshes leases (and clears on a matching authorized success). OFF (default) = the seam is inert → byte-identical. This phase only drives the LEASE lifecycle; goal suspension (Bucket 5 active/shelved), give-up gating (Phase 5), steering exclusion (Bucket 1) and the reversal-cascade DELIVERY (outbox worker) are separate consumers that READ the lease. Requires the 2b producer (NMEM_SYM_OUTCOME_AXIS).")
    constraint_lease_ttl_seconds: int = Field(default=3600, description="Bucket 2 Phase 4: TTL for a minted constraint_lease (seconds). A denial refreshes the lease while the wall keeps being hit; a one-time denial lapses after this → a RECHECK, never permission. Store ceiling is 24h (MAX_TTL_SECONDS); 3600 = recheck hourly.")
    constraint_lease_recheck_seconds: int | None = Field(default=None, description="Bucket 2 Phase 4: optional recheck_after hint on a minted lease (seconds from mint). None = no explicit recheck marker (expiry alone drives the recheck).")
    competence_axis: bool = Field(default=False, description="Bucket 2 Phase 3 (T006 fix): migrate the two action-outcome competence writers (coarse self_capability_stats + scoped self_capability_scoped) onto the factual OUTCOME AXIS. ON → the host sink calls bridge.record_competence_evidence(run_wire, ...) which computes ONE sym-side competence_sample (clean completed run → 1.0 so the EWMA recovers; agent-attributed error → 0.0; wall / provider-fault / ambiguous / budget / interrupt → NO sample — a false failure can never pin competence low again), and both legacy branches inside record_action_outcome (_record_capability_from_outcome + _record_scoped_capability_from_outcome) are SUPPRESSED so there is no split-brain. Spine-backed at-most-once (migration 068, consumers coarse_competence/scoped_competence). OFF (default) = legacy coarse+scoped writers run unchanged and the new seam is inert → byte-identical. ⚠ ROLLOUT ORDER: the suppression fires on THIS flag alone, but the seam only receives envelopes when the 2b producer (NMEM_SYM_OUTCOME_AXIS) is ALSO on — so enabling competence_axis WITHOUT the producer suppresses the legacy writers while nothing replaces them and competence accrual silently stops. Turn the producer ON FIRST. Recovery-biased until Phase 3b adds the balanced negative signal.")
    goal_contracts_shadow: bool = Field(default=False, description="Bucket 5 Phase 2 first slice (goal lifecycle): SHADOW typed completion CONTRACTS at the resolve_goal chokepoint. ON → on each confirmed close, deterministically classify the goal's objective into a task_type (lookup | negative_search | inquiry | artifact; predicates, not a judge), assess the typed requirement against the goal's RUN outcome_evidence, and append an immutable observation to goal_contract_shadow (migration 073). The sharp measured claim is the inversion — identical empty_result is UNSATISFIED for a lookup (not found) but SATISFIED for a negative_search (absence confirmed); indeterminate→unknown (never unsatisfied). First slice ASSESSES only LEAF lookup/negative_search; inquiry/artifact are classified for coverage only (assessment=deferred); unknown→uncontracted; ambiguous external ask→needs_spec. TWO axes recorded (contract_status × assessment) so 'couldn't assess' is never read as 'not satisfied', plus the paired Phase-1b-equivalent coarse verdict over the SAME evidence read. ZERO effect on any goal — measurement to quantify, per task_type, how much typed contracts would change the picture before Phase 3 enforces closure. Independent of goal_completion_shadow (own flag/table/read/fire-and-forget budget). Fail-open; fire-and-forget. OFF (default) = no classification, no read, no write → byte-identical. Reads richest with the 2b producer (NMEM_SYM_OUTCOME_AXIS) on.")
    goal_completion_shadow: bool = Field(default=False, description="Bucket 5 Phase 1 (goal lifecycle): SHADOW the child-status rollup in goals.update_goal_progress. ON → just before the rollup auto-resolves a parent (all children achieved → 'achieved'; all terminal → 'failed'/'abandoned'), record ONE append-only row in goal_completion_shadow (migration 072) comparing that verdict to what admissible RUN evidence supports — per child, did Bucket 2's outcome_evidence show the pursuit ESTABLISHED a deliverable (success_with_deliverable), vs ran-and-established-none (announcement-not-receipt → 'insufficient_for_achieved'), vs no run evidence at all ('unknown_for_achieved', a coverage hole kept DISTINCT from a proven announcement per missing≠zero); a failed/abandoned rollup is always 'attempts_ended_not_terminal' (attempts exhausting is not a requirement verdict). ZERO effect on any goal — a measurement to quantify, on live backlog, how much closure is rollup-only before a later phase replaces the rollup with evidence-based closure. Fail-open (a shadow error never breaks a transition). OFF (default) = no query, no write → update_goal_progress byte-identical. Reads richest when the 2b producer (NMEM_SYM_OUTCOME_AXIS) is also on (else every achieved parent reads 'unknown_for_achieved').")
    goal_close_gate_shadow: bool = Field(default=False, description="Bucket 5 Phase 3 STAGE A (goal lifecycle): SHADOW-ENFORCE the evidence-gated close at the resolve_goal chokepoint — MEASURE-ONLY, enforces nothing. ON → on each confirmed close, compute the exact pre-close gate decision and record what it WOULD do (would_block) to the OBSERVATIONAL table goal_close_gate_shadow (migration 074); the close still proceeds unchanged. The gate is deliberately NARROW: it would REDIRECT a close ONLY when it is contract_status=contracted AND task_type=lookup AND a LEAF AND status=achieved AND the goal's LATEST terminal RUN (outcome_evidence subject_kind='run', owner-matched, as-of the resolution) shows an absent deliverable (empty_result / success_no_deliverable). Everything else — artifact/negative_search/inquiry, non-leaf, non-contracted, non-achieved, a call-level/stale/missing/inconclusive run — is ALLOW (unknown). The rule: block ONLY on authoritative positive absence; allow whenever unsure (block rarely until the NMEM_SYM_OUTCOME_AXIS producer matures). This Stage-A table NEVER affects admission/scheduling (observational ≠ operational); it is the would-block population to AUDIT (Stage B) before any redirect is armed (Stage C, a separate later flag). Pure decision + deadline-bounded verifier read (timeouts/errors counters make a sustained outage visible). Independent of goal_completion_shadow / goal_contracts_shadow (own flag/table/read/fire-and-forget budget). Fail-open; fire-and-forget. OFF (default) = no decision, no read, no write → resolve_goal byte-identical.")

    quest_kernel_shadow: bool = Field(default=False, description="Quest commitment kernel — K0a CAPTURE OBSERVATORY (SHADOW, measure-only; _design/quest-commitment-layer-design.md §V2.2). ON → at a goal PRODUCER's proposal point (UPSTREAM of the legacy dedup/reinforce/suppress/enrich decisions) append an immutable CANDIDATE row to quest_candidate_observation (what was proposed + a FROZEN snapshot of the inputs the decision reads), and at the producer's terminal decision append a correlated DECISION row to quest_decision_observation (what the LEGACY path actually did: minted/deduped/reinforced/suppressed/skipped), keyed by a synchronously-minted proposal_id. Measures, per producer, the TRUE candidate arrival rate + legacy decision distribution — the substrate that will show whether a commitment gate would catch the fixation clusters BEFORE any gate is built. Honest coverage: drive_intent is captured 'upstream' (true arrival); every other producer is captured at the sole-insert chokepoint with `coverage='create_goal'` (survivors of its own pre-filters — and, for 'external', of host-side extraction the library can't see), so a partial denominator is never read as complete. Writes ONLY these two tables, takes NO outward action, changes NO behaviour. Fire-and-forget with a bounded in-flight budget + counters (dropped/failed stay visible); never raises/blocks a producer. OFF (default) = no proposal_id minted, no schedule, no write → every producer byte-identical.")

    quest_would_decide_shadow: bool = Field(default=False, description="Quest commitment kernel — K0b WOULD-DECIDE GOVERNOR (SHADOW, measure-only; _design/quest-commitment-layer-design.md 'K0b SPEC'). Layers on top of K0a (REQUIRES quest_kernel_shadow too — it correlates on the same proposal_id and is a no-op without it). ON → at each legacy decision terminal of a captured proposal, run a DETERMINISTIC, STRUCTURAL governor over proposal-time features (identity recurrence from a bounded in-process ring + the legacy give-up boundary class + dedup hit) and append ONE row to quest_would_decide_observation recording what a governor WOULD decide (REJECT/DEFER/OBSERVE/INVESTIGATE/PURSUE/ESCALATE) + reason_code + which rule fired + the features it read. NO model in the loop (the tool-equipped critic / premise grounding is the later K0c slice). Ordered rules: R2 unverified standing boundary (auth:*/capability:*) → INVESTIGATE (resolve the confabulated premise, not suppress-forever/reinforce-it); R1 identity recurrence ≥K in window → DEFER (consolidate the fixation re-fire); R3 legacy dedup → DEFER(duplicate); R2b other standing give-up (e.g. manual) → DEFER(respected_giveup); R4 default → PURSUE (= today's behaviour). The payoff is the offline contingency table would_state × legacy_outcome (e.g. INVESTIGATE×suppressed = the auth/capability confab wall legacy suppresses tick after tick, which the gate would resolve ONCE; PURSUE×suppressed = legacy false-suppress honesty check; DEFER(recurrence)×minted = a fixation re-fire the gate would consolidate). COVERAGE LIMIT (v1): a give-up boundary is only visible to K0b at the SUPPRESS terminal, so R2/INVESTIGATE fires only on the suppressed population — the REINFORCED confab cluster (a standing auth wall whose topic is being reinforced elsewhere) is NOT reachable without a boundary probe and is deferred to K0c (the tool-equipped critic). Writes ONLY this one table, takes NO action, changes NO behaviour. Fire-and-forget, bounded in-flight + counters, never raises/blocks. OFF (default) = no classify, no schedule, no write → every producer byte-identical. The recurrence ring is per-process (resets on restart) — a known denominator caveat alongside K0a backpressure drops.")

    # ── Metacognitive control (Level 4) ──────────────────────
    # Self-state as a bounded causal controller (metacog.py). Master flag OFF →
    # byte-identical to today. The activation actuator has its own mode so it can be
    # observed (canary) before it gates anything (active).
    metacog_enabled: bool = Field(default=False, description="Master switch for metacognitive control (Level 4). Off = no directive is ever applied.")
    metacog_activation_mode: str = Field(default="off", description="Activation actuator mode: 'off' | 'canary' (log the params it would use) | 'active' (apply bounded per-call params).")
    metacog_recommend_mode: str = Field(default="off", description="Host-actuator recommendation mode for control_recommendations (reasoning_effort etc.): 'off' | 'canary' (log recs, apply nothing) | 'active' (return recs for the host to apply).")
    metacog_scoped_competence_enabled: bool = Field(default=True, description="Accrue/read competence scoped to the LEARNED graph node a goal is about (self_capability_scoped, keyed agent/scope_node_id/capability). Organic (emerges from the symbol graph) and consolidates when the graph merges nodes. Independent of the coarse self_capability_stats.")
    metacog_scope_source_enabled: bool = Field(default=True, description="§12.x ORGANIC scope SOURCE: at goal creation, anchor the goal to the dominant LEARNED entity/concept node its objective is about (find_seed_nodes) → source_ref['scope_node_id']; at outcome, resolve that node from goal_id (following merges) so node-scoped competence accrues. Needs metacog_scoped_competence_enabled for the write to land. OFF = byte-identical (no anchor written, no goal_id resolution). NOTE: pure ACCRUAL — a populated table is NOT a control coupling; reader-threading is Piece 3.")
    metacog_scope_min_score: float = Field(default=0.5, description="§12.x maturity gate: minimum find_seed_nodes score for an entity/concept seed to anchor a goal's scope. Below it (young/ambiguous graph, no confident node) the goal is coarse-only — never fabricate an anchor.")
    metacog_eval_enabled: bool = Field(default=False, description="EVAL-ONLY (RCT rig). When on (AND metacog_enabled), a per-request context['arm'] supersedes metacog_recommend_mode for that call and control_recommendations returns an audit record. NEVER for production: off = context['arm'] is ignored and behaviour is byte-identical to the env-gated path. Requires the master switch; overrides only recommend_mode, never the master.")
    metacog_live_concern_signals: bool = Field(default=True, description="Source the controller's uncertainty/coherence from the LIVE concern store (drives.concerns) instead of the persisted symbol_concerns table (§18.8: the persisted native-only slice is empty for a novelty-dominated agent while live pressure exists). Off = read the DB table (byte-identical to before).")
    world_model_enabled: bool = Field(default=True, description="Accumulate (state,action,next_state) transitions and read back P(S'|S,A).")
    dreamstate_gain_budget_enabled: bool = Field(default=True, description="Track each offline op's rolling yield and skip low-return ops.")

    # ── Communication drive ──────────────────────────────────
    communication_drive_enabled: bool = Field(default=False, description="Intrinsic motivation to express grounded concepts (needs sensory vocabulary).")
    communication_setpoint: float = Field(default=0.9, description="Phase-1 Communication (§7.3a / drives-feed-discharge-map.md §5, Law 3): communication's ABSOLUTE arbitration setpoint — the ceiling on its TOTAL diffuse pressure for the winner-take-all arbiter. communication is HOST-ACTUATED by design (the built-in `communicate` handler only emits viz and reports 0.0; genuine relief comes ONLY when the host reports a real response via discharge_drive/record_comms_response — desire-to-communicate decision #2: relief binds to the response, not to sending). With no in-repo discharge, an uncapped communication drive fed by external sensor events (communication.success/failure, recognition.known_object, grounding.new) could accumulate to max_pressure (3.0, ~3.75× its 0.8 threshold) and dominate the arbiter on pressure it cannot relieve itself — the Law-3 open-loop hazard. Capping JUST above threshold (0.9 = threshold 0.8 + 0.1 headroom) lets it SIGNAL (fire, be host-discharged) but never DOMINATE another drive with real intrinsic pressure. ABSOLUTE on communication's own scale, NOT tuned relative to novelty/coherence — cross-drive balance is Phase 2. Only bites when threshold < setpoint < max_pressure; set ≥ max_pressure (3.0) to restore the uncapped (pre-Law-3) accumulation.")

    # ── Chronos: endogenous temporal state ("biological clock", Phase 1 — the clocks) ───────
    chronos_enabled: bool = Field(default=True, description="Persist the agent's temporal anchors (age / awake / last-consolidation) in symbol_temporal_state and surface a TEMPORAL SELF block in the wake snapshot. A dynamical state outside the LLM that survives restarts. Phase 1 (clocks) is sensing-only; oscillators/expectations/behaviour are later phases. GRADUATED default-on 2026-10-03: armed+healthy on Michelle+Timmy; fully fail-open/additive (a no-DB agent silently has no temporal self; nothing downstream assumes it off).")
    # Phase 2: consolidation-from-pressure. When a rising consolidation pressure (time since last dream)
    # crosses threshold, propose a dreamstate via the same _do_dreamstate the coherence drive uses —
    # so consolidation arises from accumulated need, not a midnight schedule. Default OFF (behaviour).
    chronos_consolidation_enabled: bool = Field(default=True, description="When consolidation pressure (time since last dream) reaches the interval, trigger a dreamstate. Retires the midnight cron once proven; the cron stays as a backstop. Requires chronos_enabled + drives. GRADUATED default-on 2026-10-03: armed+healthy on Michelle+Timmy; the midnight cron remains a backstop (no 'stopped dreaming' regression), bounded by an hourly re-attempt cooldown.")
    chronos_consolidation_interval_s: float = Field(default=64800.0, description="Seconds of no consolidation at which consolidation pressure reaches 1.0 (due). Default 18h.")
    # Phase 3: temporal expectations. Learn WHEN a person tends to interact (per-hour distribution) so
    # the agent anticipates them ("they'll appear soon") and notices deviations ("unusual"), surfaced in
    # the boot-state readout. Sensing only — it does NOT itself send a proactive message. Default OFF.
    chronos_expectations_enabled: bool = Field(default=True, description="Learn each person's arrival rhythm (chat turns) and surface anticipation (expected-soon / unusual-absence / off-schedule) in the TEMPORAL SELF readout. Requires chronos_enabled. GRADUATED default-on 2026-10-03: armed+healthy on Michelle+Timmy; sensing-only (surfaces anticipation; does NOT itself send a proactive message — that's the separate, still-off chronos_absence_notice_enabled).")
    # Opt-in proactive absence check-in: when a person who usually appears by now hasn't (a strong,
    # well-learned miss), send ONE gentle "haven't heard from you" note via the proactive-push path.
    # LLM-composed from the substance (not a template), rate-limited once/day/person. Default OFF —
    # operators are sensitive to proactive-message frequency. Requires chronos_expectations_enabled.
    chronos_absence_notice_enabled: bool = Field(default=False, description="Send a gentle once-a-day 'haven't heard from you' check-in when a person's usual arrival window is clearly missed. Proactive-push path; strong-deviation + rate-limit gated; LLM-composed from substance, never a template.")
    # Phase 4b: gentle oscillator→behaviour coupling. Reflection oscillator modulates the consolidation
    # interval; exploration oscillator + the learned household-active signal modulate the NOVELTY drive's
    # passive accumulation (more exploratory at exploration-peak / when the household is active, more
    # conservative in their quiet hours). Bounded, never touches arbitration ranking, always subordinate
    # to a direct request (shapes AUTONOMOUS drive pressure only). Default OFF (behaviour).
    chronos_behaviour_enabled: bool = Field(default=True, description="Let the temporal oscillators + learned household rhythm gently bias autonomous behaviour: reflection→consolidation cadence, exploration+household→novelty accumulation. Bounded; requires chronos_enabled + drives; a direct request always wins. GRADUATED default-on 2026-10-03: armed+healthy on Michelle+Timmy; only biases novelty passive_rate + the consolidation interval (both clamped), never arbitration ranking.")

    # ── Active Reflection (Integrated Agency, Phase 1) ───────
    # The agent reflects on its OWN reasoning history (paced by a reflection pressure, time-since-last-
    # reflection) and accumulates grounded self-observations. DAMPED: strength accumulates with
    # corroboration (EWMA) and decays with time, integrating into the self only past a threshold — a
    # one-off can't rewrite the self; a durable pattern does, gradually. Default OFF.
    reflection_enabled: bool = Field(default=True, description="Reflect on own reasoning history during idle → grounded, corroboration-damped self-observations surfaced in the boot-state. Requires chronos_enabled + drives. GRADUATED default-on 2026-10-03: the reflection tick (master); armed+healthy on all 3 reference agents; chronos dep now satisfied (chronos graduated); fail-open + inert without chronos. PROPOSITIONAL only — self-beliefs do NOT move unless reflection_learning_enabled (deliberately HELD off).")
    reflection_interval_s: float = Field(default=21600.0, description="Seconds of no reflection at which reflection pressure reaches 1.0 (due). Default 6h.")
    reflection_integrate_threshold: float = Field(default=0.5, description="Accumulated strength at which a self-observation becomes part of the self (surfaced). Below = 'forming'.")
    reflection_evidence_alpha: float = Field(default=0.34, description="EWMA step per corroboration toward strength 1.0 (~2-3 corroborations to integrate). Damps single-shot writes.")
    reflection_decay_tau_s: float = Field(default=604800.0, description="Decay time-constant for un-reinforced self-observations (default 7 days) — sparse observations fade, repeated ones persist.")
    reflection_failure_decay_tau_s: float = Field(default=259200.0, description="Faster boot-state decay (default 3 days) for FAILURE-derived self-observations (bias/contradiction/calibration/drift) — a bad session can't cage the waking persona for long (KI-3).")
    reflection_boot_cap: int = Field(default=3, description="Hard cap on how many INTEGRATED self-observations enter the wake boot-state — 'cognitive headroom' for un-modeled experience (KI-3). At most cap-1 may be failure-kind (identity-drift guard).")
    reflection_corroboration_enabled: bool = Field(default=True, description="Step 3b: a new self-observation reinforces an EXISTING same-kind observation when its reasoning-ACCOUNT is near-duplicate (cosine >= threshold), instead of spawning a near-dup under a slightly different subject. Corroboration by account, not exact subject string. Prior-cycle rows only — a single reflection can never self-corroborate. Requires reasoning + an embedder. GRADUATED default-on 2026-10-03: armed+healthy on the reference agents; a quality refinement in the tick (merge-vs-spawn), does not move beliefs.")
    reflection_corroboration_sim_threshold: float = Field(default=0.8, ge=0.0, le=1.0, description="Step 3b: cosine-similarity floor for two reasoning-accounts to count as the SAME observation. High by default — prefer under-merge (a spurious merge collapses distinct self-beliefs, the worse failure).")
    reflection_learning_enabled: bool = Field(default=False, description="Phase 2.0 learning spine: APPLY action-outcome scoring to self-observations (a hunch that helped when acted on gains strength; one that misled loses it). OFF = shadow mode — the influence ledger still records what WOULD score, so the loop can be verified before any self-belief actually moves. Requires reflection_enabled.")
    reflection_action_evidence_bonus: float = Field(default=1.6, ge=1.0, le=3.0, description="Phase 2.0: how much stronger an ACTION-confirmed outcome is than a reflection corroboration — multiplies the EWMA alpha (capped at 0.9). Acting on a hunch and being right is stronger evidence than merely re-observing it.")
    reflection_refute_decrement: float = Field(default=0.34, ge=0.0, le=1.0, description="Phase 2.0: multiplicative strength decrease when acting on a hunch REFUTES it (strength *= 1 - decrement). A refuted well-established hunch can drop below the integrate threshold and de-integrate (leave the wake). Abstain (unrelated execution failure) applies NOTHING.")
    reflection_refute_datadrift_decrement: float = Field(default=0.1, ge=0.0, le=1.0, description="Phase 2.2b Falsification Vector: the GENTLER decrement for a DATA_DRIFT refute (the hunch WAS accurate but the world changed) vs the full reflection_refute_decrement for a LOGIC_ERROR refute (the inference was flawed). Data-drift lapses the belief slowly (regime-change) instead of punishing correct reasoning for the world moving.")
    reflection_refute_epistemic_gap_decrement: float = Field(default=0.2, ge=0.0, le=1.0, description="Phase 2.2b: the MEDIUM decrement for an EPISTEMIC_GAP refute (the 3rd category) — the reasoning was SOUND but the state-space was too SPARSE to support the conclusion (data never there, not changed, not flawed logic). Between data_drift (low) and logic_error (full): curbs over-confidence without de-integrating a valid logical structure or punishing the agent for the system's own blindness.")
    reflection_surface_enabled: bool = Field(default=True, description="Phase 2.1 Surface rung: at decision time, retrieve the INTEGRATED self-observations most relevant to the current turn (by reasoning-account similarity) and inject them into deliberation as PROPOSITIONS ('you've noted X here'), recording each as a pending influence (rung=surface) for the learning spine to score. Propositional, never imperative. Behaviour flag (independent of reflection_learning_enabled — Surface can run while scoring stays shadow). GRADUATED default-on 2026-10-03: armed+healthy on all 3 reference agents; propositional (injects relevant hunches as 'you've noted X'), belief-moves stay gated on the HELD reflection_learning_enabled.")
    reflection_surface_sim_floor: float = Field(default=0.3, ge=0.0, le=1.0, description="Phase 2.1: minimum reasoning-account cosine similarity for a hunch to be RELEVANT enough to surface into a turn. Above this, a hunch is only shown when it genuinely bears on the current context — most turns surface 0-1.")
    reflection_surface_cap: int = Field(default=2, ge=1, le=5, description="Phase 2.1: max self-observations surfaced into one turn's deliberation (compute-budget guardrail: top-K most-relevant only, never a wall of self-commentary).")
    reflection_probe_enabled: bool = Field(default=True, description="Phase 2.2 Probe rung: autonomously (in the reflection tick) pick UNSTABLE-MIDDLE self-observations (moderate confidence AND semantically near failure clusters — 'edges where I'm fluently wrong') and DESIGN a falsification probe for each. Master switch. GRADUATED default-on 2026-10-03: PROPOSE-ONLY (designs probes); EXECUTION stays off (reflection_probe_execute HELD, pending its propose-only review). Armed on all 3 reference agents.")
    reflection_probe_execute: bool = Field(default=False, description="Phase 2.2: when OFF (default) the probe cycle is PROPOSE-ONLY — it logs which hunches it would probe + the probe plan (symbol_probe_proposals) but does NOT execute, so the target selection + probe design can be reviewed on live data first. When ON, probes execute through the agent's EXISTING autonomy gate (no Probe-specific allowlist — read-only is preferred, not mandated). Rollout: propose-only → review → execute → (later) flip learning.")
    reflection_probe_band_lo: float = Field(default=0.4, ge=0.0, le=1.0, description="Phase 2.2: lower bound of the 'unstable middle' confidence band a hunch must fall in to be probe-worthy — below this it's too tentative to spend a probe on.")
    reflection_probe_band_hi: float = Field(default=0.72, ge=0.0, le=1.0, description="Phase 2.2: upper bound of the unstable-middle band — above this the hunch is well-established and probing it is 'a ritual'. The sweet spot is moderate confidence.")
    reflection_probe_proximity_floor: float = Field(default=0.35, ge=0.0, le=1.0, description="Phase 2.2: minimum cosine similarity of a candidate hunch's reasoning-account to a FAILURE-kind observation for it to count as near a 'dead-end cluster' — the second half of the unstable-middle selection.")
    reflection_probe_cap: int = Field(default=3, ge=1, le=8, description="Phase 2.2: max probes designed per cycle (compute budget — a scalpel, not a hammer).")
    reflection_probe_exec_cap: int = Field(default=1, ge=1, le=4, description="Phase 2.2a': max LOW-interference probe proposals EXECUTED per tick (reflection_probe_execute). Conservative default of 1 — probe execution is the first behaviour that acts on a self-model; a high-interference probe is NEVER auto-run regardless of this cap.")
    reflection_modulate_enabled: bool = Field(default=True, description="Phase 2.3 Modulate: OFF-PATH producer that derives a bespoke one-line CORRECTIVE STRATEGY for each integrated approach-bearing hunch (bias/contradiction/calibration/drift) in the reflection tick and stores it on the observation (corrective_strategy). D1(b) — prepare the tool in the calm state so the hot path can inject something concrete-to-the-pattern (never a hollow 'think harder') with no per-turn LLM call. Inert until the decision-time injection also lands; belief-moves still gated on reflection_learning_enabled. GRADUATED default-on 2026-10-03: armed+healthy on the reference agents; off-path producer of corrective strategies, does not itself move beliefs.")
    reflection_modulate_derive_cap: int = Field(default=3, ge=1, le=8, description="Phase 2.3: max corrective strategies derived per reflection tick (compute budget for the off-path LLM call).")
    reflection_guard_enabled: bool = Field(default=True, description="Phase 2.4 Guard: the top of the propositional ladder — a GATE, not a wall. At decision time, when a WELL-ESTABLISHED (confidence >= 0.7) FAILURE-kind hunch (bias/contradiction/calibration/drift) is relevant, inject ONE high-friction proposition ('you've failed this way before — pause & verify; if you proceed, state why') that CARRIES the hunch's corrective_strategy (G4: Guard=whether, Modulate=how, fused into one voice). Records a rung='guard' influence; the resolver scores it for ACCURACY (incl. G3 quiet-it: a reasoned bypass that succeeds refutes the over-cautious hunch so it fades out of the well-established band) and EFFICACY (2.3c). Supersedes Modulate for the same hunch (the host suppresses a duplicate Modulate injection). Propositional/never imperative; <=1/turn. Behaviour flag (independent of reflection_learning_enabled — Guard can run while scoring stays shadow). Belief-moves still gated on reflection_learning_enabled. GRADUATED default-on 2026-10-03: armed+healthy on the reference agents; a high-friction advisory gate (<=1/turn), never imperative, does not move beliefs.")
    reflection_guard_thrash_enabled: bool = Field(default=True, description="Phase 2.4b Guard verification-availability gate (G1): the hunch-INDEPENDENT 'dark room' trigger. When recent episodes show a run of THRASH (verification_reason 'repeated attempts made no progress' — the Unknown Unknown of no-progress-no-clear-reason; EXCLUDES auth/capability-gap 'walls' which are verified/actionable), inject ONE high-friction proposition ('you've been going in circles here with no way to confirm progress — pause; a read-only check, or a different move?'). Fires SCOPED (a relevant failure hunch retrieved on the turn = re-entering the same dark room) or GLOBAL (recent thrash density over a threshold = 'dizzy'). H3(b): attributes a rung='guard' influence to that failure hunch so the live thrash becomes evidence that STRENGTHENS the learned belief — over time it crosses 0.7 and the 2.4a hunch-gate takes over (reactive circuit-breaker → proactive governor). ONE guard voice/turn (2.4a precedence). Own flag; belief-moves still shadow-gated. GRADUATED default-on 2026-10-03: armed+healthy on the reference agents; the 'dark room' thrash advisory, does not move beliefs.")
    reflection_guard_thrash_window: int = Field(default=15, ge=3, le=60, description="Phase 2.4b: how many recent episodes to scan for the thrash signal.")
    reflection_guard_thrash_min: int = Field(default=2, ge=1, le=10, description="Phase 2.4b: minimum recent THRASH episodes to arm the gate (the scoped trigger also needs a relevant failure hunch).")
    reflection_guard_thrash_global_ratio: float = Field(default=0.5, gt=0.0, le=1.0, description="Phase 2.4b: recent thrash DENSITY (thrash / total in the window) at/above which the GLOBAL 'dizzy' trigger fires regardless of topic. Higher = only fire when thrashing dominates recent activity.")
    reflection_consolidate_enabled: bool = Field(default=False, description="Phase 2.5a Consolidation (the ladder's capstone): a hunch+strategy that has proven itself BOTH accurate (well-established, live confidence >= 0.7) AND efficacious (corrective_efficacy rate >= reflection_consolidate_efficacy_rate over >= reflection_consolidate_min_trials distinct trials — re-validated UNDER a row lock at mint) GRADUATES into a durable symbol_procedure (trigger->action) — 'acquired a better strategy', not merely a re-weighted belief (the Consolidation Physics: efficacy is the mass requirement that stops a lucky streak becoming a habit). The hunch is linked to its procedure (consolidated_procedure_id, provenance). Own flag, default OFF; minting is ADDITIONALLY gated on reflection_learning_enabled AND procedures_enabled — in shadow it only LOGS proposed consolidations (Trigger/Action/Efficacy) without minting. NOTE: the C2 single-voice RETIREMENT (Surface/Modulate/Guard skipping a consolidated hunch) rides 2.5b — a symbol_procedure surfaces via augment_search, not the chat deliberation path where propositions inject, so retiring now would leave a guidance gap; 2.5b wires the procedure into that channel THEN retires. De-consolidation (C3) + the Policy anchor (C4) are also 2.5b.")
    reflection_consolidate_efficacy_rate: float = Field(default=0.5, ge=-1.0, le=1.0, description="Phase 2.5a: minimum corrective_efficacy RATE (score/trials in [-1,1]) for a strategy to consolidate. C1 = 0.5: at this bar one 'hurt' trial (-1) needs ~3 'helped' (+1) to overcome, so the heavy penalty for recklessness is intrinsic to the rate math (veto-by-penalty, not a hard veto).")
    reflection_consolidate_min_trials: int = Field(default=5, ge=1, le=50, description="Phase 2.5a: minimum DISTINCT efficacy trials before a strategy is eligible to consolidate (C1 = 5 — enough evidence to prove it isn't a lucky streak).")
    reflection_consolidate_cap: int = Field(default=2, ge=1, le=8, description="Phase 2.5a: max consolidations minted per reflection tick (bound the strongest belief-moving act).")
    reflection_consolidate_mint_enabled: bool = Field(default=False, description="Phase 2.5b: DECOUPLE minting from belief-strength learning. When reflection_consolidate_enabled is on, this decides mint-vs-shadow: OFF = shadow (log proposed consolidations, mint nothing); ON = mint the symbol_procedure + link it so its graduated action speaks via consolidated_steps_for_decision in the deliberation channel (the C2 single voice — the rungs then skip that hunch). Default OFF. The point (founder's conundrum): 'learn what WORKS → consolidate → put into practice' is a COMPETENCE axis that must run WITHOUT reflection_learning_enabled (the identity-risk belief-STRENGTH axis). Minting still ALSO requires procedures_enabled (a procedure must be able to surface, else C2 would silence a hunch with no replacement).")
    reflection_autonomous_injection_enabled: bool = Field(default=False, description="Phase 2.6 (efficacy-bottleneck fix): inject the STEP-CARRYING rungs (Modulate + Guard 2.4a + the thrash/dark-room gate 2.4b) into the AUTONOMOUS pursuit deliberation — not just the chat path — via the host's pre-dispatch proposal wrapper. The ladder's corrective steps ride into each self-generated goal as advisory guidance ('a step that tends to help: …'; 'you've circled here — pause & verify'), and the influences are recorded there so EFFICACY accrues from its REAL work (and thrashing), where it actually lives, instead of only from rare chat turns. Q1/Q2/Q3: intervene (shape the pursuit, not just observe); gentle/tiered (Modulate advisory-by-default, the dark-room gate fires only on genuine circling — inherent in thrash_gate's evidence gate); step-carriers ONLY (no bare Surface — keep the pursuit prompt lean, signal-carrying). Own flag, default OFF (deploys inert); belief-moves still shadow-gated on reflection_learning_enabled.")

    # ── Outcome surprise (endogenous prediction-error) ───────
    outcome_surprise_enabled: bool = Field(default=True, description="Appraise each action outcome against a per-key EWMA and emit outcome.surprising events. GRADUATED default-on 2026-10-03: armed + healthy on all 3 reference agents; events feed abductive hypothesis (bounded by hypothesis_abductive_max_per_hour). The downstream pending_utterances consumer stays default-off (its own flag).")
    outcome_surprise_alpha: float = Field(default=0.3, description="EWMA smoothing for expectation + surprise-magnitude baselines.")
    outcome_surprise_min_samples: int = Field(default=3, description="Minimum prior observations per key before surprise can fire.")
    outcome_surprise_floor: float = Field(default=0.15, description="Absolute magnitude floor below which surprise never fires.")
    outcome_surprise_z: float = Field(default=2.0, description="Per-key z-threshold on surprise magnitude to fire.")

    # ── Pending utterances (the "worth saying" consumer) ─────
    pending_utterances_enabled: bool = Field(default=False, description="Turn outcome.surprising events into stored candidate utterances.")
    pending_utterance_min_relevance: float = Field(default=0.0, description="Minimum relevance for a surprise to be stored as an utterance.")
    pending_utterance_llm_phrasing: bool = Field(default=True, description="Rephrase candidate utterances via a short vLLM call when a backend is available. GRADUATED default-on 2026-09-24 (validated live in a reference deployment): without it a surprise-TELL falls back to a raw telemetry template. Inert unless a pending-utterance producer mints (fail-open to the template on no backend).")
    pending_utterance_llm_timeout_ms: int = Field(default=4000, description="Timeout for the utterance LLM phrasing call.")

    # ── Recipient model ("model of the other") ───────────────
    recipient_id: str = Field(default="", description="Optional seeded recipient id for standalone/testing (host normally registers recipients).")
    recipient_name: str = Field(default="", description="Optional seeded recipient name.")
    recipient_interests: Annotated[list[str], NoDecode] = Field(default_factory=list, description="Comma-separated seeded recipient interests.")
    recipient_interrupt_cost: float = Field(default=0.5, description="Cost of interrupting the recipient (social-cost gate).")
    ask_default_recipient: str = Field(default="", description="Part II §6A: fallback addressee id for an ASK when no registered recipient's can_answer tags match the gap (the v1 'configured default per speech-act'). Empty → fall back to interest-based best_match (today's ASK-human behaviour).")
    request_default_peer: str = Field(default="", description="Part II §6A: fallback PEER addressee id for a REQUEST-ACTION when no registered peer's can_do lists the task_type. Empty → resolve_request returns '' and the request holds (never mis-targeted).")
    pending_utterance_embedding_relevance: bool = Field(default=False, description="Score recipient relevance by embedding cosine instead of token overlap (needs embedder).")

    # ── Utterance dispatch (Stages ③+④) ──────────────────────
    pending_utterance_worth_threshold: float = Field(default=0.0, description="Social-cost worth threshold for delivering a pending utterance.")
    pending_dispatch_batch: int = Field(default=20, description="Max pending utterances considered per dispatch call.")
    pending_utterance_compose_at_delivery: bool = Field(default=True, description="Compose the delivered message at delivery from the stored plan/substance (situated by live context + recipient), instead of delivering the mint-time candidate text. Off = byte-identical (deliver stored text). GRADUATED default-on 2026-09-24 (validated live in a reference deployment): situates a note to the live conversation + heals a stored-jargon backlog. Inert unless a pending utterance is delivered; bounded per turn; fail-open.")
    pending_utterance_context_boost: float = Field(default=1.0, description="On-topic worth boost factor (1 + boost*ctx_sim); 0 = presence-only.")
    pending_utterance_comms_value: bool = Field(default=False, description="Scale worth by a learned per-key comms-response EWMA (return loop).")
    pending_utterance_comms_value_min_samples: int = Field(default=3, description="Responses required before the comms-value factor engages.")
    pending_utterance_comms_value_min: float = Field(default=0.5, description="Lower clamp for the comms-value factor.")
    pending_utterance_comms_value_max: float = Field(default=1.5, description="Upper clamp for the comms-value factor.")
    pending_utterance_delivery_lease_seconds: float = Field(default=120.0, description="T085: how long a dispatch's in-flight delivery LEASE holds before a later dispatch reclaims it. Claiming an utterance moves it 'pending'→'delivering' (a lease, not a terminal 'delivered') BEFORE the external send, so a concurrent dispatch can't send it twice; on success it commits to 'delivered', on failure it releases to 'pending'. If the dispatch is cancelled or the process dies mid-send the row is left 'delivering' and reclaimed to 'pending' by the next dispatch's stale-lease sweep — never permanently lost. Set generously LONGER than any compose+send so a genuinely in-flight concurrent delivery is never stolen.")

    # ── Recall drive ─────────────────────────────────────────
    recall_drive_enabled: bool = Field(default=True, description="A 'recall' drive that asks the connected nmem to proactively surface memory/skills.")
    recall_agent_id: str = Field(default="default", description="Agent id used for the nmem surface request.")

    # ── Per-problem pressure ("Concerns", 0.8.0) ─────────────
    concerns_enabled: bool = Field(default=True, description="Decompose global drive pressure into object-bound concerns (needs drives_enabled).")
    concern_floor: float = Field(default=0.05, description="Concerns below this pressure are evicted.")
    concern_max_per_drive: int = Field(default=50, description="Max concerns retained per drive; lowest-pressure evicted on overflow.")
    concern_decay: float = Field(default=0.003, description="Per-second decay applied to every concern each tick.")
    curiosity_concerns_enabled: bool = Field(default=True, description="Mirror nmem's pending curiosity signals into concerns (needs concerns_enabled + nmem).")
    curiosity_concern_min_composite: float = Field(default=0.5, description="Only mirror curiosity signals at/above this composite_score.")
    curiosity_concern_scale: float = Field(default=1.0, description="Multiplier from a signal's composite_score (or, under multi-axis mirroring, its per-axis score) to concern pressure.")
    curiosity_multiaxis_mirror: bool = Field(default=True, description="Mirror a curiosity signal to EACH scored axis-drive (novelty←novelty_score, uncertainty←uncertainty_score, coherence←conflict_score), pressure ∝ that axis's OWN score — instead of collapsing to the single trigger_type drive on composite_score (winner-take-all, which discards the sub-dominant axes). Surfaces the uncertainty/conflict the signals already carry. Off (DEFAULT) = the prior winner-take-all (byte-identical). DEFAULT-OFF is deliberate: creating one actionable concern per axis is not yet lifecycle-complete — on SUCCESS only the selected concern resolves (siblings keep pressure) and a decay-evicted axis can be recreated unguarded (codex §18.11 P2-a/P2-b). Safe to enable for TESTING where sub-dominant axes stay below their drive's firing threshold (they never dispatch). A correct DEFAULT-ON needs the pressure-only-sub-dominant redesign (§18.11) or those two lifecycle fixes.")
    curiosity_axis_min_score: float = Field(default=0.15, description="Under multi-axis mirroring, only mirror an axis whose score is at/above this — so a zero/near-zero axis (e.g. conflict_score=0) doesn't spawn a noise concern.")
    curiosity_sync_interval: float = Field(default=30.0, description="Minimum seconds between curiosity→concern syncs.")
    curiosity_sync_limit: int = Field(default=20, description="Max pending signals pulled per sync.")
    ask_human_enabled: bool = Field(default=False, description="Part II slice 3a (ASK-human): let an uncertainty curiosity-concern the agent can't resolve alone route to `communicate` and mint an ASK utterance (a real question) to a person, instead of only exploring internally. Off (DEFAULT) = byte-identical (the concern routes to `explore`; `_do_communicate` stays a viz-only stub). The mint carries the curiosity_signal_id so the existing concern→resolve_curiosity write-back closes the loop; answer-integration (routing the reply into memory) is slice 3b.")
    ask_uncertainty_threshold: float = Field(default=0.6, description="Slice 3a gate for 'can't resolve alone': only an uncertainty-axis curiosity concern whose uncertainty_score is at/above this becomes an outward ASK (others stay internal `explore`). uncertainty_score is the honest v1 proxy — the model's `resolution_cost` column the design named is never populated by emit_curiosity (constant 0.5) nor exposed on CuriositySignalInfo.")
    ask_delivery_worth: float = Field(default=1.0, description="Part II slice 3b: the base delivery worth of an ASK on the presence-triggered dispatch path — an ASK is a NEED (not news), so its worth is the agent's need (the ASK substance's uncertainty, floored at this value), NOT magnitude×relevance (magnitude is 0 for an ASK; interest-relevance answers 'who cares', not 'who can answer'). Still scaled by on-topic boost + the learned comms-value and charged the recipient's interrupt_cost. Inert unless ASK rows exist (ask_human_enabled).")
    request_action_enabled: bool = Field(default=False, description="Part II slice 5b (REQUEST-ACTION producer): when a capability-acquisition chain parks a 'request-owner' step (a capability the agent can't self-install/compose/learn → dead-ends at awaiting_approval), mint a request_action pending-utterance so CommsLoop DELEGATES it to a peer that can_do it (§6A resolve_request) and the peer's TaskResult discharges the competence pressure (slice 5a). Off (DEFAULT) = byte-identical (the acquisition step stays parked, no outward request). Gives the parked acquisition goals the outward voice they were missing; goal-closure on success is a follow-on (v1 discharges the drive).")
    ask_answer_integration: bool = Field(default=False, description="Part II slice 3b (ASK return path): when a human answers a delivered ASK, route the answer's CONTENT into memory as an attributed, UNVERIFIED CLAIM (journal record_type=evidence, origin=human, grounding=inferred — NOT ground truth; normal consolidation decides what graduates), and discharge the originating uncertainty (resolve the mirrored curiosity concern + resolve_curiosity via the signal id in the ASK substance). Off (DEFAULT) = the pre-3b return loop (assess engagement + discharge the comms drive only; the answer content is discarded). Needs the caller to pass the raw reply (record_comms_response answer_text).")
    concern_persistence_enabled: bool = Field(default=True, description="Persist native concerns to symbol_concerns (rumination across restart).")
    concern_persist_interval: float = Field(default=60.0, description="Minimum seconds between debounced concern flushes.")
    concern_neglect_min_reinforced: int = Field(default=8, description="Reinforcement count above which an unacted concern is flagged neglected.")
    concern_neglect_min_age_s: float = Field(default=300.0, description="Minimum age (seconds) before a concern can be flagged neglected.")
    concern_neglect_boost: float = Field(default=0.2, description="Pressure boost applied to a neglected concern.")

    # ── Obligations (extrinsic motivation, 0.9.0) ────────────
    obligations_enabled: bool = Field(default=True, description="Deadline-driven commitments to external requestors (needs drives_enabled).")
    extrinsic_weight: float = Field(default=1.0, description="Meta-arbiter weight for obligation vs intrinsic pressure.")
    obligation_base_pressure: float = Field(default=1.0, description="Base obligation pressure (scaled by authority × urgency × reliability).")
    obligation_max_pressure: float = Field(default=3.0, description="Ceiling on obligation pressure.")
    obligation_tau_hours: float = Field(default=48.0, description="Pressure-curve time constant (hours): urgency = exp(-remaining/τ).")
    obligation_critical: float = Field(default=0.9, description="Pressure at/above which an obligation preempts intrinsic drives.")
    obligation_grace_hours: float = Field(default=24.0, description="Grace window (hours) after a missed deadline before breach.")
    obligation_action_cooldown_s: float = Field(default=60.0, description="Minimum seconds between actions on the same obligation.")
    obligation_persistence_enabled: bool = Field(default=True, description="Persist requestors + obligations across restart (needs obligations_enabled).")
    obligation_persist_interval: float = Field(default=60.0, description="Minimum seconds between debounced obligation flushes.")
    obligation_impasse_boost: float = Field(default=0.3, description="Extra pressure when an obligation's goal is stuck in impasse (needs goals_enabled).")
    reliability_concern_threshold: float = Field(default=0.6, description="Fulfil-rate below which the system observes itself as unreliable.")
    reliability_min_observations: int = Field(default=3, description="Resolved obligations required before the reliability judgement engages.")

    # ── Temperament (personality axes) ───────────────────────
    temperament: str = Field(default="conscientious", description="Preset seeding the four personality axes (detached/conscientious/anxious_pleaser/burnout_prone).")
    conscientiousness: float = Field(default=0.8, description="0..1: how strongly reliability history modulates obligation pressure. Defaults from the temperament preset.")
    failure_valence_cost: float = Field(default=0.3, description="0..1: how much a missed obligation hurts (shame). Defaults from the temperament preset.")
    failure_drive: float = Field(default=0.3, description="-1..+1: response to accumulated failure (overcompensate vs withdraw). Defaults from the temperament preset.")
    self_care_floor: float = Field(default=0.4, description="0..1: share of attention reserved for intrinsic drives. Defaults from the temperament preset.")

    # ── Companion social drive (opt-in relational lane, C1) ──
    # A PARALLEL lane for nmem-studio users building a companion. It deliberately adds the genuine
    # social drive the business comms lane (desire-to-communicate) refused — so it is gated behind
    # `companion_mode` and byte-identical when off: the `social` drive is constructed ONLY when on
    # (drives.DriveAccumulator, mirroring communication_drive_enabled), so the arbiter never sees it
    # and the business drives are untouched. Like communication it is HOST-ACTUATED (outreach goes
    # out via a host ChannelSink) and SETPOINT-CAPPED (Law 3): it may signal but never dominate.
    companion_mode: bool = Field(default=False, description="Master switch for the opt-in companion/relational lane. OFF (default) = the `social` drive is never constructed and every relational branch is inert (byte-identical to the business-only agent). ON = construct the setpoint-capped, host-actuated `social` drive + the relational lane (C1: drive + Relationship model + temperament presets; outreach is C2+).")
    companion_outreach_enabled: bool = Field(default=False, description="C2 sub-gate for relational OUTREACH (the 'remember + return' core). OFF (default) = C1 behaviour: the social drive fires on the cadence clock but `_do_social` is a viz-only stub (no `relate` minted), so companion_mode alone is byte-identical to C1. ON (needs companion_mode) = the follow-up projection turns due open_threads into standing `relational_thread` concerns, the social drive's relief targets the most pressing one, and `_do_social` mints a warm `relate` utterance about it (delivery + reciprocation-discharge are C2b). Mirrors ask_human_enabled gating the ASK producer — lets C2a land dark until C2b delivery is wired.")
    companion_thread_sync_interval: float = Field(default=300.0, description="Seconds between runs of the follow-up-thread PRODUCER (`_sync_relational_threads_from_commitments`) — the pull that projects nmem memory's open commitments (already LLM-extracted from conversation) into the relationships lane's open_threads, so the social drive has real hooks to return to (§2.4 follow-through). Rate-limited like curiosity_sync_interval so we don't poll nmem's commitment store every tick. Only runs under companion_mode + companion_outreach_enabled.")
    # P2 — the SOFT "things that matter" thread producer. A SECOND writer of open_threads beyond
    # P1's formal commitments: interests, ongoing situations, preferences worth returning to, extracted
    # by an LLM over the person's RECALLED content (entity dossiers + the person_note). Expensive (an LLM
    # call per person, periodically) and churn-prone (LLM nondeterminism), so it is its OWN opt-in gate,
    # runs on a slow cadence, caps persons/pass, and keeps only the top-N soft threads per person at a
    # salience CEILING below commitments (so a formal commitment always wins arbitration). OFF (default)
    # = byte-identical (the producer never runs).
    companion_soft_threads_enabled: bool = Field(default=False, description="P2 sub-gate for the SOFT 'things that matter' thread producer (`_sync_relational_threads_from_person_content`). OFF (default) = only P1's commitment-sourced threads exist (byte-identical). ON (needs companion_mode + companion_outreach_enabled) = periodically LLM-extract interests/ongoing-situations/preferences worth returning to from each person's recalled content and note them as low-salience `matter:<hash>` open_threads, so the companion can follow up on what matters to the person (§2.4) beyond explicit promises. Expensive (an LLM call per person) + churn-prone → slow cadence, capped persons/pass, capped soft-threads/person, salience below commitments.")
    companion_soft_thread_sync_interval: float = Field(default=3600.0, description="Seconds between runs of the SOFT thread producer (P2). Much slower than the commitment producer (default hourly vs 5-minutely) because each run makes an LLM call per person — the soft matters change slowly and the cost is real. Only runs under companion_mode + companion_outreach_enabled + companion_soft_threads_enabled.")
    companion_soft_threads_max_persons: int = Field(default=20, description="Max persons processed per SOFT-thread-producer pass (P2) — a hard ceiling on LLM calls per run (one per person). Persons are taken most-recently-contacted first (all_relationships order), so an active roster is covered and a long tail is deferred to later passes. Keeps a large roster from issuing an unbounded burst of LLM calls each cycle.")
    companion_soft_threads_per_person: int = Field(default=3, description="Max SOFT ('matter:') threads kept OPEN per person (P2). After each extraction the person's soft threads are trimmed to the top-N by salience (excess resolved 'stale'); commitment threads are never trimmed by this. Bounds churn: LLM paraphrase drift can mint near-duplicate soft threads, so the cap keeps the set small and stable rather than letting it grow every pass.")
    companion_soft_thread_salience_ceiling: float = Field(default=0.4, description="Upper bound on a SOFT thread's salience (P2). The LLM's 0..1 importance is scaled into [0, ceiling] so a soft 'thing that matters' stays below a DEFAULT commitment (commitment importance→salience, default 0.5) in the social drive's winner-take-all arbitration — the companion returns to a promise before an interest. Arbitration is pure salience with no soft-vs-commitment tier, so this is a CALIBRATION knob, not an absolute guarantee: keep it below the commitment importances you care about (a deliberately low-importance commitment below the ceiling could still be outranked by a top-salience soft matter). A ceiling of 0 disables the producer for the pass (every matter scales to 0). Clamped to [0,1].")
    # ── Living interlocutor thread (Phase 2) — know the PERSON from live chat + surface it into replies.
    #    Two independent sub-gates on top of companion_mode; both default OFF (new relational read/write).
    companion_live_threads_enabled: bool = Field(default=True, description="LIVE soft-thread WRITER: distil what the person cares about (interests, ongoing situations, preferences — NOT tasks) from what they say IN A CHAT TURN, and note it as a `matter:<hash>` open_thread on their Relationship. The SAME extractor/namespace/prune as the periodic P2 producer (companion_soft_threads_enabled), but driven by the live message instead of stored dossiers — so an ordinary conversation keeps its sense of the person current, not hours-laggy. Host (agent_core _finalize_turn) calls bridge.note_personal_threads_from_turn DETACHED (never delays the reply); cue-pre-filtered + per-person cooldown (companion_live_thread_min_interval) so not every turn pays an LLM call. Needs companion_mode. GRADUATED default-on 2026-09-24 (validated live in a reference deployment): inert unless companion_mode is on; detached + fail-open.")
    companion_live_thread_min_interval: float = Field(default=180.0, ge=0.0, description="Minimum seconds between LIVE soft-thread extractions for the SAME person (companion_live_threads_enabled). A per-person in-process cooldown so a burst of messages doesn't fire an LLM call each turn; the 'few turns per person' pace. Distinct from the periodic producer's hourly sync — this is the live path's throttle.")
    companion_relationship_in_prompt_enabled: bool = Field(default=True, description="READ seam: inject a grounded '### You and <name>' block into the chat system prompt for the present person — their OPEN personal threads (matter:/undertook:/checkin:, NOT task obligations), closeness, and tenor — so a reply references the shared relationship, not just the agent's own work. One indexed DB read per turn, ZERO LLM; renders ONLY recorded threads with an anti-fabrication guard. Host (agent_core _assemble_grounded_system) calls bridge.relationship_brief. Needs companion_mode. GRADUATED default-on 2026-09-24 (validated live in a reference deployment): inert unless companion_mode is on; also gates the relate relationship_context enrichment.")
    # Attunement (§2.5 / §13) — read the person's affect from voice prosody to time proactive outreach.
    # The prosody front-end (nmem-companion) + the persistent per-person channel land the reading; this
    # lane CONSUMES it as a whether-now brake. OFF (default) = byte-identical (no reading read, no brake).
    companion_attunement_enabled: bool = Field(default=False, description="P-attunement gate (§2.5/§13): read the person's affect from voice prosody and let it modulate proactive-outreach timing. OFF (default) = byte-identical (the affect reading is neither computed at outreach nor braked on). ON (needs companion_mode + companion_outreach_enabled) = the whether-now brake in _maybe_mint_relate reads the person's latest prosody-derived affect (via the persistent affect channel on the Relationship) and, on a reliable reading of a bad moment (high arousal + negative valence = distress/agitation), scales DOWN outreach worth — suppress-only on the innate signal (§13.6). Strength = companion_attunement_sensitivity; a reading older than companion_prosody_ttl_seconds is ignored (stale → neutral, no brake).")
    companion_prosody_ttl_seconds: float = Field(default=900.0, description="Freshness window (seconds) for a prosody-derived affect reading used by the attunement brake. A reading older than this is treated as stale → neutral → NO brake (§13.4 stale→neutral: attunement acts on the moment, not on a reading from an hour ago). Default 15 min. Only consulted when companion_attunement_enabled.")
    # Phase 2 (§13, learned layer): a per-person affect BASELINE (ewma over readings) so the brake reads
    # a DEVIATION from THIS person's norm (§13.3 — a naturally gruff/animated voice isn't distress), not
    # an absolute. Refines the brake only; still suppress-only. (The generative "presence matters" raise
    # is a separate later slice behind its own flag.)
    companion_affect_ewma_alpha: float = Field(default=0.15, ge=0.0, le=1.0, description="EWMA weight for the per-person affect BASELINE (§13 phase 2): baseline ← alpha·reading + (1−alpha)·baseline, updated per prosody reading. Low (0.15) = a slow, stable baseline (many readings to move it) so a single agitated call doesn't redefine 'normal'. The baseline is what the deviation-refined brake compares against. Bounded [0,1] (an out-of-range alpha would desync the pure-math mirror from the SQL).")
    companion_affect_trust_samples: int = Field(default=12, ge=1, description="How many prosody readings a person's affect baseline needs before the brake begins reading DEVIATIONS from it (§13.3 learned layer). Below this the brake uses the absolute phase-1 reading (byte-identical to Slice A); at/after it the deviation weight RAMPS in over the next trust_samples readings (no hard cliff). Set to ~1/alpha-ish so the seed reading is well washed out before the baseline is trusted (at alpha 0.15, 12 samples leaves the seed ≈14%).")
    # Phase-2 GENERATIVE lane (§13.5/§13.6) — the exit from suppress-only: a SUSTAINED downward TREND in
    # a person's affect baseline (they've become more subdued than their OWN established norm) is a reason
    # to REACH OUT (a gentle check-in), not to suppress. Keyed off a TREND (medium ewma below a slow ewma),
    # not an absolute level — so a habitually gruff/flat voice (stable baseline, no decline) never triggers
    # it; only a genuine change does. This resolves the valence-only limitation the brake can't (§13.3).
    # Coupled to the brake (owner decision): active under companion_attunement_enabled, no separate gate.
    companion_affect_long_alpha: float = Field(default=0.03, ge=0.0, le=1.0, description="EWMA weight for the SLOW long-horizon affect baseline (§13 generative). Much slower than companion_affect_ewma_alpha (the medium baseline) so the two diverge when mood is actively changing: the check-in trigger is (long − medium) ≥ companion_checkin_decline_threshold, i.e. the medium baseline has dropped below the slow one = a sustained recent decline. As the decline stabilises the slow baseline catches up and the gap closes (the check-in resolves) — so it fires during a genuine downturn, not forever.")
    companion_checkin_decline_threshold: float = Field(default=0.2, ge=0.0, le=2.0, description="How far the medium affect baseline must sit BELOW the slow one (long − medium) before a generative check-in is MINTED (§13.6). Higher = only a pronounced sustained decline reaches out. A transient one-off bad call doesn't sustain the gap (the medium baseline recovers), so this fires on a real downturn, not a blip. Paired with companion_checkin_recovery_threshold (a lower bar) for hysteresis so a gap hovering at this line doesn't flip-flop.")
    companion_checkin_recovery_threshold: float = Field(default=0.08, ge=0.0, le=2.0, description="The gap (long − medium) must fall BELOW this before an open check-in is RESOLVED (§13.6). Lower than companion_checkin_decline_threshold, forming a hysteresis deadband: once a check-in is open it stays open until the decline has clearly closed, and once closed it re-arms only on a fresh clear decline — so a borderline mood doesn't churn mint→resolve→mint each pass.")
    companion_checkin_trust_samples: int = Field(default=30, ge=1, description="How many prosody readings before the generative check-in trigger trusts the SLOW baseline (§13.6). Larger than companion_affect_trust_samples (the brake's medium-baseline bar) because the trigger depends on ewma_valence_long (companion_affect_long_alpha ≈ 0.03), which needs ~1/alpha readings to converge — arming the trend on the medium bar would compare against a barely-formed slow baseline and mis-fire.")
    companion_checkin_min_closeness: float = Field(default=0.3, ge=0.0, le=1.0, description="Minimum relationship intimacy_level before a generative mood check-in may fire (§13.6). A gentle 'how are you doing?' prompted by a sensed downturn is appropriate for a genuine companion relationship, not a near-acquaintance (to whom it would be presumptuous) — so the check-in is gated on closeness (which grows slowly/reciprocally, C4). Below this the downturn is noted internally but not acted on.")
    companion_checkin_salience: float = Field(default=0.7, ge=0.0, le=1.0, description="Salience of a generative check-in thread (§13.6). Set to clear the outreach substance bar in ALL temperament presets (reserved's is 0.7) because a caring check-in for someone who has genuinely seemed to be struggling IS substantive (§2.5 positive side) — not an empty ping (§2.3). INTENTIONALLY high: it competes in social-drive arbitration ABOVE a commitment follow-up (importance→salience, default 0.5) — presence for someone going through a rough patch is deliberately prioritised over a routine promise-nudge; the social setpoint cap keeps the drive from dominating the business drives, and the check-in is heavily bounded (trusted + sustained decline + closeness-gated + resolves on engagement + hysteresis), so it doesn't chronically starve commitment outreach.")
    companion_checkin_sync_interval: float = Field(default=3600.0, ge=0.0, description="Seconds between runs of the generative check-in projection (_sync_checkin_threads_from_affect) — the pass that turns a sustained affect decline into (or clears) a per-person `checkin:` thread. Slow (hourly) — mood trends move over days. Only under companion_mode + companion_outreach_enabled + companion_attunement_enabled.")
    # Phase-2 OUTCOME-GROUNDED LEARNING (§13 — the closed act→observe→learn loop, the nmem thesis): the
    # brake's per-person sensitivity is CALIBRATED from how outreach sent during a read-as-bad moment was
    # actually received (warm → the read over-fires for them → dampen; cold → validated → strengthen). This
    # is what turns the personalisation (B1 baseline) into genuine learning — the companion stops GUESSING
    # whether someone wants space when they sound off and LEARNS it per person.
    companion_attune_learning_enabled: bool = Field(default=True, description="Outcome-grounded brake learning (§13): when True (default, under companion_attunement_enabled) the per-person brake_efficacy is updated from relate-reception outcomes — a read-bad moment received WARMLY dampens that person's brake (it over-read them), a read-bad moment received COLDLY strengthens it. Bounded [0.4,1.4], never disables the brake. Off = the brake stays at the configured sensitivity for everyone (no per-person learning). LIMITATIONS (by design): reception is a confounded signal (a cold reply may be about content, not timing); only ANSWERED replies teach (an ignored outreach isn't a learning signal here — chronic non-response is handled separately by the C3b cadence backoff); learning is slow + bounded + gated on a genuinely bad read, so it calibrates gradually, not reactively.")
    companion_attune_learning_rate: float = Field(default=0.1, ge=0.0, le=1.0, description="Step size for the outcome-grounded brake_efficacy update (§13). Low (0.1) so a single confounded reception nudges the per-person calibration only slightly — it takes a consistent pattern of warm-despite-read-bad (or cold) receptions to meaningfully move a person's brake. Mirrors the pure-math update in attunement.update_brake_efficacy.")
    companion_attune_dampen_ratio: float = Field(default=0.5, ge=0.0, le=1.0, description="Asymmetry of the brake_efficacy update (§13 safety). The DOWN step (dampening — reducing a person's protection because read-bad outreach kept getting warm replies) is scaled by this vs the full UP step (restoring protection on a cold reply). <1 (default 0.5) makes it take MORE evidence to erode protection than to restore it — because the reception signal is confounded (a warm reply may reflect the message, not that the moment-read was wrong) and UNDER-protecting a genuinely distressed person is worse than being a little too quiet. NOTE on the residual risk: a person who ALWAYS replies warmly (even when genuinely distressed) can still drift toward the floor; the [0.4] efficacy floor is the sole hard backstop (the brake is never fully learned away), and check-in receptions are excluded from this learning (they can't teach the brake). A cleaner, less-confounded signal is future work.")
    companion_affect_deviation_enabled: bool = Field(default=True, description="Phase-2 kill switch (§13.3): when True (default, under companion_attunement_enabled) the brake reads a DEVIATION from the person's learned baseline once trusted; when False the brake stays purely ABSOLUTE (Slice-A behaviour) even with a learned baseline. LIMITATION to weigh: the valence signal is spectral-harshness-derived, so deviation-mode cannot distinguish a habitually gruff/harsh TIMBRE (correctly not braked) from genuinely SUSTAINED low affect (whose baseline drifts negative, so at-baseline distress reads as 'normal' and is under-braked). That sustained-low-mood case is deliberately the GENERATIVE lane's job (reach out because they've seemed down — a later slice), not the brake's; set this False to fall back to always-absolute braking if that trade-off isn't wanted.")
    social_setpoint: float = Field(default=0.9, description="The `social` drive's ABSOLUTE arbitration setpoint (§7.3a / Law 3) — the ceiling on its TOTAL pressure in the winner-take-all arbiter. social is HOST-ACTUATED (the built-in `socialize` handler emits viz only and reports 0.0; genuine relief comes ONLY when the host reports a reciprocated response via discharge_drive — the non-instrumentality invariant: relief binds to reciprocated connection, never to sending). With no in-repo discharge, an uncapped social drive fed by the cadence clock could accumulate to max_pressure (3.0) and let a loneliness spiral dominate the arbiter on pressure it can't relieve — the Law-3 open-loop hazard the design's §7.2 pathology warns of. Capping JUST above threshold (0.9 = threshold 0.8 + 0.1 headroom, mirroring communication) lets it SIGNAL but never DOMINATE the business drives. Only bites when threshold < setpoint < max_pressure; set >= 3.0 to restore an uncapped drive.")
    # social backoff (§4c graceful backoff) — the escalating-cadence contract. When ON, a chronic
    # non-responder's rhythm lengthens with the length of their current unreciprocated streak (a
    # time-in-unaddressed-state signal, NOT a send count — immune to the per-thread relate dedup that
    # defeats a record-on-send approach), capped so the companion stays gently reachable; any reply
    # resets it. See relational_budget.backoff_multiplier. Contract flag defaults OFF (byte-identical).
    drives_contract_social: bool = Field(default=False, description="The social-drive graceful-backoff contract (§4c). OFF (default) = C3a behaviour: the per-person cadence is a fixed baseline tightened by the reciprocity credit. ON = the cadence additionally LENGTHENS for a person in a prolonged UNRECIPROCATED streak — scaled by the LIVE streak length (now − streak start, in baseline-cadence units) × companion_backoff_steepness, capped at 8× the effective cadence (≈8× baseline for a neutral relationship; less for a reciprocity-tightened one — still weeks: gently reachable, never gives up). The streak is a per-person timestamp in the relationship's metadata (unreciprocated_since), anchored at the first outreach after the last reciprocation and cleared by any reply to the companion's relate outreach (warm or cold — engagement proves reachability; note: engagement through OTHER lanes is not yet a clear signal). No runaway — the gate self-converges (see relational_budget). OPERATING BAND: because the per-thread relate dedup already spaces same-thread re-outreach at the ~30-day delivered TTL, this contract's distinct effect is mainly on a MULTI-thread person's aggregate proactive-contact rate (a single ignored thread is already gently spaced by the dedup); it keys off elapsed unaddressed TIME, so — unlike the rejected send-counted drive_backoff approach — the dedup can't pin it inert. Needs companion_mode + companion_outreach_enabled.")
    social_backoff_base_seconds: int = Field(default=3600, description="RESERVED — the C3b escalating cadence is a MULTIPLE of the live baseline cadence (companion_baseline_cadence), not an absolute delay, so this is unused by the current mechanism. Kept for a possible absolute-floor variant.")
    social_backoff_cap_seconds: int = Field(default=86400, description="RESERVED — see social_backoff_base_seconds. The cadence-multiplier cap lives in relational_budget (_BACKOFF_MAX_MULTIPLIER), not here.")
    companion_voice_cost_multiplier: float = Field(default=2.0, description="Modality weight on the presence budget (§4c/§4e): a proactive VOICE outreach is more intrusive than text, so it multiplies companion_contact_cost by this factor when it lands (text = 1.0). Consumed: C3 (presence budget rise). A system property of the modality, NOT a temperament knob — voice delivery itself is host/twin's job (design decision #5).")
    companion_outreach_modality: str = Field(default="text", description="The delivery modality a proactive relate is composed for (§4e): 'text' (default) or 'voice'. Set 'voice' for a voice-primary companion so the relate carries modality='voice' and incurs the higher companion_voice_cost_multiplier presence cost (a spoken interjection is more intrusive). Any value other than 'voice' is treated as 'text' (text is the cost floor). Note: this weights the COST at mint; actual channel selection is the host RoutingSink's job (by recipient_kind), so a relate can still be spoken even at 'text' — 'voice' is about paying the higher presence budget when voice is the intended lane. Per-person voice preference is a future refinement.")

    # Companion temperament: a preset seeds the whole knob bundle; persona seeds the preset.
    companion_temperament: str = Field(default="balanced", description="Companion temperament preset seeding the relational knob bundle (reserved/balanced/warm). Default 'balanced' = secure & lightly-present. When left unset AND companion_persona is provided, the preset is SEEDED from the persona (decision #3: a 'warm mentor' → warm; a 'terse analyst' → reserved). Needs companion_mode to have any effect.")
    companion_persona: str = Field(default="", description="Abstract, host-supplied persona descriptor (free text, e.g. 'warm mentor' / 'terse analyst') used ONLY to seed companion_temperament when no preset is explicitly set (decision #3/#6). Deliberately un-coupled to where the persona lives (host-supplied today, nmem later); the drive/relationship code never reads it directly.")
    companion_initiative_balance: float = Field(default=0.3, description="0..1: fraction of exchanges the companion INITIATES (§2.1 reciprocity balance). Low = human-led (default); one party always chasing reads as needy. Consumed: C3 (reciprocity ledger). Defaults from the companion temperament preset.")
    companion_baseline_cadence: float = Field(default=0.35, description="0..1: normalized baseline outreach frequency — the natural rhythm (§2.2), higher = reaches out more often. THE key anti-clinginess dial (more is NOT better). Consumed: C3 — maps to the minimum inter-contact interval (the cadence rhythm gate), tightened per-person by the reciprocity credit. Defaults from the companion temperament preset.")
    companion_outreach_substance_threshold: float = Field(default=0.6, description="0..1: minimum substance/hook required before reaching out (§2.3) — higher = stricter, never an empty 'hey'. Consumed: C3 (the substance gate before outreach: a thread whose pressure is below this bar is remembered but not proactively pinged about, even for a brand-new relationship). Defaults from the companion temperament preset.")
    companion_followup_propensity: float = Field(default=0.6, description="0..1: tendency to remember and RETURN to what matters to the person (§2.4) — the core of companionship. Consumed: C2 (follow-up producer). Defaults from the companion temperament preset.")
    companion_attunement_sensitivity: float = Field(default=0.7, description="0..1: sensitivity to the person's state/availability — don't intrude on stress/focus (§2.5). DEFERRED past v1 (needs the emotion subsystem); present in the bundle so presets are complete when attunement lands. Defaults from the companion temperament preset.")
    companion_contact_cost: float = Field(default=0.4, description="0..1: initial presence-budget cost per outreach (§2.6) — higher = backs off faster / more reluctant to initiate. Consumed: C3 (presence budget). Defaults from the companion temperament preset.")
    companion_cost_recovery_rate: float = Field(default=0.5, description="0..1: how fast the presence cost recovers with reciprocation/time (§2.6). Consumed: C3 (presence budget). Defaults from the companion temperament preset.")
    companion_warmth_intensity: float = Field(default=0.55, description="0..1: warmth of relational contact (§2.7) — proportionate, not performative; clamped in-persona. Consumed: C2 (warmth composer). Defaults from the companion temperament preset.")
    companion_intimacy_pacing: float = Field(default=0.35, description="0..1: speed at which closeness changes (§2.8) — higher = faster; scales the per-exchange step by which intimacy_level GROWS on a WARM reply and ERODES on a COLD one (relational_budget.deepen_intimacy / cool_intimacy), never from one-sided outreach (reciprocal, both directions). The composer gates disclosure depth on the intimacy_level captured when the relate was MINTED → no instant over-intimacy. Consumed: C4. Defaults from the companion temperament preset.")
    companion_candor_vs_affirmation: float = Field(default=0.55, description="0..1: caring candor vs affirmation (§2.9) — higher = more willing to disagree/hold gently accountable. Consumed: C4 — sets the composer's candor stance (pending._candor_band), CLAMPED at a named floor (pending._CANDOR_FLOOR) so it never reaches pure flattery: the §3 candor-floor invariant made mechanical (even the warm preset's candor=0.5 stays honest). Defaults from the companion temperament preset.")
    companion_backoff_steepness: float = Field(default=0.6, description="0..1: how quickly the companion backs off on non-response (§2.10) — higher = the cadence lengthens faster per unreciprocated-streak period. Silence is accepted, never punished (no guilt/escalation — a fixed invariant); the backoff only spaces outreach further, capped so it never gives up. Consumed: C3b (relational_budget.backoff_multiplier), gated by drives_contract_social. Defaults from the companion temperament preset.")

    # ── Hypothesis surfacing (search augmentation C1) ────────
    hypotheses_enabled: bool = Field(default=True, description="Append speculative/grounded graph hypotheses overlapping the activated subgraph.")

    # ── Schema induction ─────────────────────────────────────
    schemas_enabled: bool = Field(default=True, description="Discover recurring edge patterns and promote them to abstract templates.")
    schema_min_instances: int = Field(default=5, description="Minimum instances before a pattern is promoted to a schema.")
    schema_min_confidence: float = Field(default=0.3, description="Minimum confidence for a promoted schema.")
    schema_prediction_boost_enabled: bool = Field(default=False, description="T118 (the 3rd advertised schema use): when a predicted causal chain's edge-type sequence EXACTLY matches an active schema with confidence >= schema_min_confidence, lift that prediction's confidence toward certainty (interpolate: conf += (1-conf)*schema_prediction_boost_weight*schema_confidence). IN-TURN ONLY — it sharpens the returned PredictionResult (risk ranking, LLM-reasoning gating, decisions) but the RAW confidence is what gets persisted, so schema confidence (the mean of its instances' confidence) can't feed itself into a self-reinforcing loop. DEFAULT-OFF (a landing); requires schemas_enabled. Fail-open: a schema fetch error just skips the boost.")
    schema_prediction_boost_weight: float = Field(default=0.3, ge=0.0, le=1.0, description="T118: fraction of the remaining headroom-to-certainty a full-confidence schema match adds to a prediction (scaled by the schema's own confidence). 0.3 → a 0.5 prediction matching a 0.8-confidence schema becomes 0.5 + 0.5*0.3*0.8 = 0.62. Bounded, so a schema-matched prediction never reaches 1.0 from the boost alone.")
    schema_max_pattern_length: int = Field(default=5, description="Maximum edge-pattern length considered for schema induction.")
    schema_max_patterns_per_cycle: int = Field(default=20, description="Cap on schemas promoted per cycle.")
    schema_gap_goals_enabled: bool = Field(default=True, description="T069: turn each detected schema GAP (a partial-schema chain missing its final edge) into a concrete exploration goal to fill it, instead of discarding the gap list (pre-T069, find_schema_gaps' rich list was thrown away and only the COUNT fed drive pressure). Owner-scoped + deduped on mint (§16, so a re-found gap does not re-mint) + bounded per cycle (schema_gap_goals_max_per_cycle). Off = the gaps still feed pressure via the schema.gap_found event but mint no goals (pre-T069 behaviour).")
    schema_gap_goals_max_per_cycle: int = Field(default=3, description="T069: max exploration goals minted from schema gaps per dreamstate cycle (highest-confidence schemas' gaps first). Deliberately small — gaps are structurally deduped so steady-state only NEW gaps mint, and a low cap keeps schema curiosity from crowding the goal backlog (see the goal-runaway history).")
    schema_gap_goals_max_open: int = Field(default=20, description="T069: STOCK cap — never mint another schema_gap exploration goal while this many are already OPEN (non-terminal) for the owner. Schema-gap goals mint at status='pending' and abandon_stale_goals only reaps active/decomposed/pursuing, so an un-pursued exploration goal never ages out on its own; this ceiling stops slow unbounded accumulation (the repo's known pending-goal-runaway pattern). Minting resumes as pursuit resolves them.")

    # ── Analogy engine ───────────────────────────────────────
    analogy_enabled: bool = Field(default=True, description="Find structurally similar subgraphs across disjoint graph regions.")
    analogy_min_score: float = Field(default=0.6, description="Minimum score for a stored analogy.")
    analogy_max_per_cycle: int = Field(default=10, description="Cap on analogies produced per cycle.")
    analogy_max_aligned_sim: float = Field(default=0.92, description="Reject a candidate when mean aligned-node cosine exceeds this (near-duplicate guard); 1.0 disables.")
    analogy_reject_alias_pairs: bool = Field(default=True, description="Reject candidates joined by a related_to alias edge (clustering already flagged them).")

    # ── Self-model (cognitive self-observation) ──────────────
    self_model_enabled: bool = Field(default=True, description="Observe own behaviour and build a persistent capability model in the symbol graph.")
    self_model_min_evidence: int = Field(default=5, description="Minimum evidence before a self-assessment is derived.")
    self_model_observation_promotion_count: int = Field(default=3, description="Observations before a self-observation is promoted.")
    self_model_reality_test_enabled: bool = Field(default=False, description="Anchored-identity Phase E: reality-test self-beliefs against the outcome ledger. Two coupled fixes, both gated here. (a) HONEST DENOMINATOR: per-domain prediction accuracy (domain_accuracy in collect_stats) is computed over RESOLVED predictions (confirmed+refuted) instead of confirmed/(confirmed+refuted+expired) — expired = 'never verified', a no-signal, NOT a failure; this matches the overall predictions.accuracy which already excludes expired, and stops the self-model manufacturing false 'my predictions are often wrong' beliefs from unverified predictions. (b) FLIP-TO-POSITIVE BACKSTOP: a sweep in the observe cycle that, for any negative prediction-accuracy self-belief (self_observation 'often wrong' / self_limitation 'struggle with X predictions') whose CURRENT resolved-accuracy no longer supports it (>= self_model_limitation_threshold), ARCHIVES the stale negative and asserts a calibrated POSITIVE in its place — catching neutral-zone-stranded beliefs (producer only writes at <0.3 / >=0.7 extremes, so a belief that recovered into 0.3-0.7 was never corrected), pre-identity-fix legacy orphans, and promoted limitations. DEFAULT OFF -> byte-identical (old denominator, no sweep). Arm per-agent after canary.")
    self_coverage_curiosity_enabled: bool = Field(default=False, description="Facet 5b (anchored-identity Phase B): wire the self_coverage→curiosity dead feed. ON → each SPARSE self_coverage region derived in the self-model observe cycle emits a `self_model.coverage_gap` drive event carrying `region=<domain>`, which the existing (previously emitter-less) _NOVELTY_FEEDS entry turns into a region-keyed novelty concern → acquisition/exploration pressure on 'I'm sparse about X'. Capped at 5 regions/cycle (dreamstate cadence) to avoid pressure flooding; the concern's own backoff/discharge prevents runaway (a region that gets covered stops being sparse → concern discharges). DEFAULT OFF → no emit, byte-identical. Arm per-agent after canary (adds a real curiosity pressure source).")
    self_model_capability_threshold: float = Field(default=0.7, description="Success rate above which a capability is asserted.")
    self_model_limitation_threshold: float = Field(default=0.3, description="Success rate below which a limitation is asserted.")
    capability_mean_alpha: float = Field(default=0.3, description="T007: EWMA smoothing for self_capability_stats.mean_task_success — the competence self-model signal. Each outcome blends in as (1-alpha)*old + alpha*new, so RECENT performance dominates and a recovering capability actually recovers, instead of a non-decaying cumulative mean where erasing N failures needs ~N successes (recovery arithmetically unreachable — measured live: pursue_knowledge pinned at 0.288 over 542 samples). 0.3 matches the procedure reward EWMA (utility_reward_alpha): ~3-outcome half-life — responsive to recent streaks. Lower = smoother/slower recovery; a metacog self-assessment stance derives from this same signal.")
    self_model_trend_window: int = Field(default=5, description="Window used for self-model trend detection.")
    self_model_concept_clusters: bool = Field(default=True, description="Also derive assessments keyed by concept clusters (not just node_type).")
    self_model_cluster_cutoff: float = Field(default=0.3, description="Cosine-distance cutoff for hierarchical concept clustering.")
    self_model_cluster_min_size: int = Field(default=3, description="Minimum nodes per concept cluster.")
    self_model_cluster_min_outcome_nodes: int = Field(default=20, description="Below this many resolved-outcome nodes, fall back to top-grounded clustering.")
    self_model_cluster_fallback_top_n: int = Field(default=200, description="Top-N most-grounded nodes clustered when outcome nodes are too sparse.")
    self_model_path_observation: bool = Field(default=True, description="Deep metacognition: path-observation.")
    self_model_somatic_markers: bool = Field(default=True, description="Deep metacognition: somatic markers.")
    self_model_gap_awareness: bool = Field(default=True, description="Deep metacognition: gap awareness.")
    self_model_attention_patterns: bool = Field(default=True, description="Deep metacognition: attention patterns.")
    self_model_agent_perception: bool = Field(default=True, description="Deep metacognition: agent perception.")
    self_model_counterfactual: bool = Field(default=True, description="Deep metacognition: counterfactual self.")
    self_model_causal_self: bool = Field(default=True, description="Deep metacognition: causal self.")

    # ── Relational self (ecological self — who I am to the things I interact with) ──
    # See _design/relational-self-design.md. Step 0 = the interaction-event contract:
    # a durable, append-only, idempotent log of the self engaging any world-entity
    # (agent | person | object | tool | domain | artifact | place | concept) with an
    # outcome. Default OFF; the table sits empty until a producer writes.
    relational_self_enabled: bool = Field(default=True, description="Master flag for the relational self (record interaction-events → consolidate durable relationship beliefs). GRADUATED default-on 2026-09-12 after end-to-end validation on the reference testbed; new agents inherit the relational/ecological self.")
    moltbook_relational_enabled: bool = Field(default=False, description="T124 sub-gate: record moltbook (external agent social network) interactions as self_relates_to social-bond evidence via bridge.record_moltbook_interaction. A NEW writer of relational state, so DEFAULT OFF (byte-identical when off — the moltbook source_kind simply never gets written); needs relational_self_enabled as its parent. Turn on for an agent given a moltbook body (the host adapter).")
    relational_consolidate_batch: int = Field(default=200, description="Relational consolidator: max interaction-events claimed per run (SELECT … FOR UPDATE SKIP LOCKED).")
    relational_ground_episodes: int = Field(default=3, description="Relational consolidator: distinct turns required before a belief is 'grounded'.")
    relational_ground_mass: float = Field(default=0.5, description="Relational consolidator: evidence-mass (Σ event weight) required before a belief is 'grounded'.")
    relational_strength_k_mass: float = Field(default=2.0, description="Relational consolidator: strength = min(1, evidence_mass / this).")
    relational_decay_enabled: bool = Field(default=True, description="Relational decay/expiry sweep: cool beliefs that stop being reinforced so the relational self reflects the CURRENT world, not an ever-accumulating past. Multiplies the additive stats by an age-based half-life factor each dreamstate cycle (composes with the additive fold), demotes grounded→speculative when decayed mass drops below the ground threshold, and soft-expires (valid_until) near-dead edges.")
    relational_decay_half_life_days: float = Field(default=30.0, description="Relational decay: half-life (days) of an UN-reinforced belief's evidence_mass. Reinforcement resets the cooling by adding fresh mass; ~a month of silence halves a bond's strength.")
    relational_decay_expire_floor: float = Field(default=0.05, description="Relational decay: soft-expire (valid_until=now) a belief once its decayed evidence_mass falls below this — a near-dead relationship drops out of every read entirely. The evidence trail stays in symbol_interaction_events.")
    # Surface layer (Step 3) — make the relational self causal. Canary logs the would-boost
    # and applies NOTHING; 'active' lets it actually nudge attention (only on evidence).
    relational_surfacing_enabled: bool = Field(default=True, description="Master flag for the relational surface layer (narrative + control-path). GRADUATED default-on 2026-09-12.")
    relational_surfacing_mode: str = Field(default="active", description="Relational control path: 'off' | 'canary' (log only) | 'active' (apply the attention nudge). GRADUATED to 'active' default 2026-09-12: the novelty-quota actuator (attend_k/novelty_quota) bounds novel displacement BY CONSTRUCTION for any agent, and a new agent with no grounded beliefs is inert until beliefs form — so active is safe by default. New agents are still inert until they accrue grounded relationships; per-agent the offline novelty gate (relational_eval.novelty_budget_report) can confirm before relying on it.")
    relational_surface_top_n: int = Field(default=8, description="Relational surface: how many top grounded relationships form the stance.")
    relational_surface_max_boost: float = Field(default=0.5, description="Relational surface: upper bound on the per-counterpart attention boost.")
    relational_surface_attend_k: int = Field(default=16, description="Relational active actuator: size of the attended set (top-K nodes whose context is prioritized per turn). Larger K keeps the boost's ~2-3 promoted relationships a small SHARE of attention (the concentration guard is share-based); tuned with novelty_quota against the novelty-budget eval.")
    relational_surface_novelty_quota: int = Field(default=8, description="Relational active actuator: slots in the attended set RESERVED for competitive novel/under-explored nodes, so the relationship boost can never evict more than (attended_novel - this) of them. The measured novelty-budget guard (§14.4): the reference deployment's salience is saturated, so without a reserved quota any additive boost tie-breaks against novel nodes. Default reserves half of attend_k. 0 = no protection (unsafe — ablation only). Validated in a reference deployment: k=16/quota=8 → displacement 0.016, concentration Δ 0.120 (both pass).")
    relational_ab_eval_enabled: bool = Field(default=False, description="LIVE A/B eval of the relational active actuator (OUTCOME proof, not just the offline novelty gate). When on, each augment_search firing is randomly assigned an arm by a stable hash of turn_id — 'active' (actuator focuses C1–C4 enrichment) or 'off' (true activation, the pre-actuator baseline) — recorded in relational_ab_arm(owner,turn_id,arm). Analysis (relational_eval.ab_outcome_report) joins arm↔symbol_surfacing_ledger.outcome by turn_id to compare per-arm goal-credited outcomes. Interleaved (not time-split) so it doesn't confound with the agent's drift. Default OFF; byte-identical to prod when off.")

    # ── Procedural memory ────────────────────────────────────
    procedures_enabled: bool = Field(default=True, description="Compile successful multi-step reasoning patterns into reusable procedures.")
    procedure_min_instances: int = Field(default=3, description="Minimum instances before a procedure is compiled.")
    procedure_min_confidence: float = Field(default=0.3, description="Minimum confidence for a compiled procedure.")
    procedure_max_per_cycle: int = Field(default=10, description="Cap on procedures compiled per cycle.")
    procedure_trace_lookback_hours: int = Field(default=48, description="Trace lookback window for procedure compilation.")
    procedure_similarity_threshold: float = Field(default=0.5, description="Similarity threshold matching traces to procedures.")
    procedure_llm_enrichment: bool = Field(default=True, description="Enrich compiled procedures via an LLM call.")
    procedure_llm_timeout_ms: int = Field(default=5000, description="Timeout for procedure LLM enrichment.")
    procedure_max_depth: int = Field(default=3, description="Maximum depth of a compiled procedure.")
    procedure_coverage_gap_min_edges: int = Field(default=5, description="Minimum edges for a procedure coverage gap.")

    # ── Temporal awareness ───────────────────────────────────
    temporal_awareness_enabled: bool = Field(default=True, description="Make time a first-class pressure source (silence, overdue predictions, staleness, backlog).")
    temporal_check_interval_s: float = Field(default=30.0, description="Temporal-awareness poll interval (seconds).")
    temporal_silence_window_s: float = Field(default=300.0, description="Window (seconds) defining conversational silence.")
    temporal_silence_threshold: float = Field(default=0.5, description="Silence-pressure threshold.")
    temporal_staleness_hours: int = Field(default=48, description="Age (hours) at which grounded knowledge is considered stale.")
    temporal_staleness_min_groundedness: int = Field(default=3, description="Minimum groundedness for staleness to matter.")
    temporal_backlog_pressure_per_entry: float = Field(default=0.01, description="Pressure contributed per backlogged entry.")

    # ── Prediction deadline factor ───────────────────────────
    # expected_by = now + (chain_len * 24h * prediction_deadline_factor). Read by
    # PredictionPlugin.store_predictions. (0.4.4 renamed off the old TEMPORAL_ prefix.)
    prediction_deadline_factor: float = Field(default=2.0, description="Multiplier for a pending prediction's expected_by deadline.")

    # ── Goal-directed reasoning ──────────────────────────────
    goals_enabled: bool = Field(default=True, description="Decompose objectives into sub-goals, track progress, detect/resolve impasses.")
    goal_max_depth: int = Field(default=4, description="Maximum goal decomposition depth.")
    goal_impasse_threshold: int = Field(default=3, description="Failed attempts before a goal is declared in impasse.")
    goal_priority_abandon_threshold: float = Field(default=0.2, description="Priority below which a goal is abandoned.")
    goal_max_sub_goals: int = Field(default=6, description="Maximum sub-goals per decomposition.")
    goal_reinforce_similarity: float = Field(default=0.85, description="Before creating a drive_intent goal, if the nearest OPEN drive_intent goal (owner-scoped) is at least this cosine-similar to the new intent's target, REINFORCE it (bump priority) and SKIP create+LLM-enrich — fixes per-signal-id goal churn where a stream of near-duplicate curiosity/recall signals each spawn a fresh goal. Fail-open: below threshold falls through to normal creation (never worse than today). >=1.0 disables. Conservative default; lower (~0.72) for agents whose drive goals cluster tightly on one topic.")
    goal_reinforce_post_enrich: bool = Field(default=True, description="SECOND dedup gate, on the ENRICHED objective. The goal_reinforce_similarity pre-check compares the raw per-signal target_emb, but DRIVES_GOAL_LLM_ENRICH collapses diverse raw signals about ONE topic into near-identical objectives — so the pre-check sees low target sim (no reinforce) while the enriched objectives are near-duplicate goals (measured in a reference deployment: target_emb sim 0.37-0.71 → create, yet objective sim 0.87-0.97 → dup accumulation). When on, after enrichment re-check the enriched objective against existing OPEN same-(drive,action) goals' objective_embedding and REINFORCE+SKIP if >= goal_reinforce_objective_similarity. Same owner + REINFORCE_TOPIC_KINDS scope as the pre-check. Off (default) → byte-identical (create proceeds). The enrichment LLM cost is already paid at this point (the alternative was wasting it on a duplicate).")
    goal_reinforce_objective_similarity: float = Field(default=0.90, description="Threshold for the goal_reinforce_post_enrich objective gate. Higher than goal_reinforce_similarity because enriched objectives are verbose and share framing, so they run more similar in general — 0.90 merges only clear duplicates. Lower toward ~0.85 for agents whose enriched goals cluster tightly on one topic (the reference deployment's observed dups were 0.87-0.97). >=1.0 disables the gate even when the flag is on.")
    goal_decomposition_min_similarity: float = Field(default=0.4, description="Minimum similarity for graph-driven goal decomposition.")
    goal_lineage_enabled: bool = Field(default=True, description="T128 slice 1: give an autonomously-minted drive_intent goal a PARENT so it traces back to the standing intent it serves, instead of spawning as yet another rootless top-level goal. Live root-cause (reference deployment 2026-09-27): 100% of drive_intent goals are parentless (1357/1357) and one helper action ('recursive grep for a private identifier') was minted 200x as a rootless drive_intent vs ONCE as a properly-parented workaround — the drive-tick producer re-creates the same helper every firing, blind to the parented copy already pursuing it and to its own prior mints. The existing goal_reinforce_similarity gate only merges within ONE (drive,action), so recall/novelty/uncertainty each pressurizing the SAME topic each mint their own rootless goal. When ON, at the create fall-through _maybe_create_goal_from_intent resolves a durable QUEST ROOT for the intent's topic (open, owner-scoped root goal — parent_id IS NULL — carrying a matching target_emb, CROSS-drive; cosine >= goal_lineage_similarity, preferring an already-marked root then the oldest) and mints the new goal as its CHILD (parent_id=root); if none exists, this mint becomes the root and is stamped source_ref.is_quest_root. No schema change (parent_id already exists). Purely additive: lineage only — dedup/suppression are unchanged and remain T128 slices 2-4. FAIL-OPEN: any lookup error → parent_id=None (today's behaviour). GRADUATED default-on 2026-10-03: armed + healthy on all 3 reference agents (parent fraction ~46% on the busy agent; purely additive, fail-open). Only topic-kind goals (REINFORCE_TOPIC_KINDS, which carry target_emb) participate; identity-bound goals mint as today.")
    goal_lineage_similarity: float = Field(default=0.85, description="Cosine threshold for T128 goal_lineage_enabled quest-root matching (new intent's target_emb vs an open root goal's target_emb). Matches goal_reinforce_similarity's default; unlike that gate this is CROSS-(drive,action) — it groups every drive re-pressurizing one topic under a single quest root. Fail-open: below threshold the mint has no matching root → becomes a root itself. >=1.0 disables root-matching (every mint becomes its own root when the flag is on).")
    goal_admission_gate: bool = Field(default=True, description="T128: REASON about whether a new drive-intent goal is warranted BEFORE minting, instead of relying on cosine dedup thresholds that miss the paraphrase spread (the same quest embeds 0.58-0.64, below the 0.85/0.90 guards → mints every cycle; the generation mechanism behind the backlog). Folds into the existing per-mint enrich LLM call (ONE call): given the topic's ALREADY-open quests (with attempt/failed counts, via the Slice-1 quest-root lookup) + the given-up graveyard (T123 topics), the LLM returns a DECISION — mint (genuinely new, INCLUDING a pivot from the object to the OBSTACLE blocking it) / reinforce (the SAME quest re-detected → bump that quest, don't spawn a duplicate) / suppress (already given up or plainly unreachable) — plus, on mint, the concrete objective. ('defer' was removed — the goal system's own plan_state='deferred' handles 'not now' better than dropping the need.) The design steer: distinguish REPETITION of action (fold) from EVOLUTION of strategy (mint); the feared failure is 'semantic over-smoothing' (mis-classifying a genuine pivot as a re-mint), so the gate is biased toward MINT and only folds a CLEAR repetition. A hallucinated reinforce_goal_id (not among the quests shown) falls back to mint — never silently drops a real need. On suppress/defer the drive pressure is given a HOME (the topic's quest root is reinforced) so it doesn't just re-fire next tick. FAIL-OPEN: any error → mint with the templated objective (today's behaviour). GRADUATED default-on 2026-10-03: armed + healthy on all 3 reference agents (folds into the existing per-mint enrich call; fail-open to mint). Only topic-kind intents (REINFORCE_TOPIC_KINDS, which carry a target_emb) are gated. The reasoning gate SUBSUMES the cosine reinforce dedup for this path; those gates remain a cheap fallback when the LLM is unavailable.")
    goal_admission_context_similarity: float = Field(default=0.5, description="Cosine threshold for which existing open quests the T128 admission gate SHOWS the LLM as 'quests you already have on this topic'. Deliberately LOWER than goal_lineage_similarity/goal_reinforce (0.85) because the point is to SURFACE the paraphrase spread (same quest embeds 0.58-0.64) so the LLM can choose reinforce-vs-mint — a high cutoff hides the very duplicates it must reason about (clean gap: same-quest ~0.58 vs different-topic ~0.13, so ~0.5 shows paraphrases while excluding unrelated topics). Recall-oriented candidate SURFACING; the LLM does the precise discrimination, so erring toward showing more is safe. Only affects the gate context when goal_admission_gate is on.")

    # ── Goal planning / feasibility (G1) ─────────────────────
    # Design: docs/goal-planning-design.md §23 (v2.1). G1 = plan_state machine + eligibility
    # predicates + assess-before-abandon + absolute-throughput dominance + wiring fixes. MASTER
    # FLAG off = byte-identical to today (every goal stays plan_state='none', which every
    # eligibility predicate treats as the legacy/unmanaged path).
    goal_planning_enabled: bool = Field(default=True, description="G1 master flag: enable the plan_state machine (assess-before-abandon → UNKNOWN→deferred, attempt/plan_state-gated impasse tick, absolute-throughput dominance, drives into resolve_impasse). Off = byte-identical to today (all goals stay plan_state='none'). No registry yet (G2), so G1 feasibility is honestly UNKNOWN→defer; it stops the loop-age-abandon churn and de-games dominance, it does NOT do feasibility planning.")
    goal_feasibility_reassess_interval_s: float = Field(default=86400.0, description="G1 backstop: a deferred goal is re-assessed at most once per this interval (next_assessment_at) EVEN IF its input_fingerprint is unchanged — catches missed signals. On a current deployment (no registry/acquisition events to change the fingerprint) a deferred goal simply re-confirms UNKNOWN at this cadence; the real re-assessment trigger is a fingerprint change (a registered actuator in G2).")
    # Dominance (§23.3 REDESIGN): anchored on ABSOLUTE verified-advancement events in a trailing
    # window (goals achieved + verified plan-steps done), saturating via 1-exp(-k·events), NOT an
    # active-goal ratio (which both abandon AND defer could game). Only applied when
    # goal_planning_enabled; otherwise the legacy -0.35·impasse_rate term stands.
    dominance_advancement_window_h: float = Field(default=24.0, description="G1 dominance: trailing window (hours) over which verified-advancement events (goals achieved + verified plan-steps) are counted for the absolute-throughput agency term.")
    dominance_advancement_k: float = Field(default=0.5, description="G1 dominance: saturation rate in agency = 1-exp(-k·events). k=0.5 → ~2 events≈0.63, ~5≈0.92. Ungameable by abandon/defer (they produce no advancement event).")
    emotion_dominance_weight_myelination: float = Field(default=0.35, description="G1 dominance weight on myelination_ratio (real structural competence). With weight_advancement sums to the [0,1] raw range (no shift needed, unlike the legacy formula).")
    emotion_dominance_weight_advancement: float = Field(default=0.65, description="G1 dominance weight on the absolute verified-advancement term. On a zero-actuator agent (no verified steps, no achievements) this is ~0 → honestly low dominance that rises only with EARNED advancement.")
    emotion_dominance_weight_procedure_match: float = Field(default=0.2, ge=0.0, le=1.0, description="G1 dominance (T002): weight on procedure_match_rate — demonstrated procedural reliability (Σsuccess/Σtrial), a competence signal alongside structural myelination and ungameable in the same sense (you cannot inflate success/trial by abandoning). Applied ONLY when a procedure has actually been tried; its weight is carved out of the myelination+advancement pair (preserving their ratio, so advancement stays the dominant anchor) and the three still sum to 1.0. With no tried procedure the term is absent and the original two-term formula stands, so a metrics gap never lowers dominance.")

    # ── Goal planning G2a (registry + actuator-bound planning) ──
    # Design §25/§26. G2a = capability registry + register_actuators + LLM planner → deferred→planned
    # (validated against LIVE registry entries). Planning-ONLY: stops at plan_state='planned'; the
    # execution/dispatch protocol (G2b: lease/idempotency/verifier/approval/advancement-from-steps) is
    # rebuild-coupled and NOT built here. Needs goal_planning_enabled. Off = G1 behavior exactly.
    goal_registry_enabled: bool = Field(default=True, description="G2a master flag (needs goal_planning_enabled): consult the capability registry during feasibility, and PLAN (bind a goal's requirements to LIVE registered actuators) → plan_state='planned' when a validated plan exists, else UNKNOWN→deferred (G1). No registry entries / no plan → deferred, unchanged. Execution/dispatch (G2b) is NOT included.")
    goal_planner_llm_enabled: bool = Field(default=True, description="G2a: use the LLM planner (reuses vllm_backends + response_format) to extract a goal's requirements and bind them to registered actuators. OFF (or no backend) → no planning → goals stay deferred (honest: can't extract requirements ⇒ can't plan). There is deliberately NO name-match fallback (an objective never == an actuator name — codex §26). Tests inject a planner, so this need not be on to exercise validation/state transitions.")
    goal_plan_max_steps: int = Field(default=8, description="G2a: max steps in a single plan (bounds planner cost + plan complexity).")
    goal_plan_llm_max_per_cycle: int = Field(default=50, ge=1, description="T109: max deferred/impassed goals that get a (costly, ~12s HTTP) try_plan_goal LLM attempt per lifecycle/dreamstate cycle, SHARED across the new-impasse and re-assess cohorts of assess_and_defer_goals. Bounds the planning fan-out so a registry_generation bump (T107 Slice C boots register a fuller actuator set → every deferred goal's feasibility fingerprint changes → whole-backlog re-open) can't fire hundreds of synchronous plan calls in one tick. Cohort-1 impassed goals STILL park (cheap SQL deferred) past the budget — only the plan attempt is throttled, so the age-abandon churn stays suppressed. Fair-rotation ordered (cohort-2 by longest-overdue first) + budget-skipped goals retain their stale fingerprint / clock so they re-qualify and drain at this rate over successive cycles. Design decision 2026-09-26: 50/cycle.")
    goal_plan_max_attempts: int = Field(default=3, description="G2-integration (§30.5): max COMPLETED-but-unverified pursuit attempts for a planned goal before it terminalizes to 'failed'. Below the cap, a failed pursuit releases the goal back to 'planned' to retry later; at the cap it fails honestly. Bounds sandbox churn on an unachievable objective. Infra/transient failures do NOT count toward the cap (not the goal's fault).")
    goal_plan_allow_unsafe_actuators: bool = Field(default=False, description="T110 planning-time safety gate: whether the goal planner may bind an actuator that REQUIRES APPROVAL (approval_required) or is IRREVERSIBLE (reversibility='irreversible') into an autonomously-executed `planned` goal. DEFAULT OFF: a `planned` goal is pursued by the drive loop WITHOUT human approval and there is no execution-time approval/autonomy gate yet (T111 — ApprovalHook unwired), so validate_plan REJECTS any step binding such an actuator (the goal defers, honestly unplanned) — the planning-time backstop the drives charter §7.4 reversibility axis wants (don't take irreversible/high-consequence actions autonomously under uncertainty). Before T107 only the read-only sandbox was registered so every plan was inherently safe; now that mutating host actors are registered this gate is load-bearing. Turn ON only once a real execution-time autonomy gate is wired (then planning may bind them and the gate moves to execution).")

    # ── Emotional architecture ───────────────────────────────
    emotion_enabled: bool = Field(default=True, description="Synthesize internal signals into continuous affective state (needs drives_enabled).")
    emotion_activation_mode: str = Field(default="active", description="T003/T004/T086: whether the current affect steers retrieval breadth. 'off' = affect never reaches activation (the old write-only state); 'canary' = log the params it would apply, change nothing; 'active' = apply a BOUNDED, per-call broaden of the activation gate (more hops / lower firing threshold) when the emotion's action tendency is exploratory (approach/persist/make_amends), scaled by intensity and clamped by the metacog ceilings. Composed with any metacog directive via broaden-wins. Needs emotion_enabled.")
    emotion_arousal_weight_drives: float = Field(default=0.3, description="Arousal weight: drive pressure.")
    emotion_arousal_weight_errors: float = Field(default=0.2, description="Arousal weight: errors.")
    emotion_arousal_weight_dead_ends: float = Field(default=0.15, description="Arousal weight: dead ends.")
    emotion_arousal_weight_instability: float = Field(default=0.35, description="Arousal weight: instability.")
    emotion_arousal_weight_obligation: float = Field(default=0.2, description="Arousal weight: obligation load.")
    emotion_valence_weight_guilt: float = Field(default=0.5, description="Valence weight: reliability-deficit guilt.")
    emotion_inertia: float = Field(default=0.8, description="Affective-state inertia (smoothing).")
    emotion_regulation_learning: bool = Field(default=True, description="Learn emotion-regulation parameters over time.")
    emotion_state_history_limit: int = Field(default=1000, description="Max retained emotional-state history entries.")

    # ── Extraction-time prompt biasing (0.5.0) ───────────────
    extraction_bias_causal: bool = Field(default=True, description="Prompt the LLM to prefer causal/mechanism edge types over associative.")
    extraction_require_mechanism: bool = Field(default=True, description="Downgrade a causal edge with no mechanism to correlates_with at parse time.")
    extraction_pass2_enrich: bool = Field(default=True, description="Pass-2 enrichment upgrading related_to triples (doubles extraction cost).")
    extract_max_parallel: int = Field(default=8, description="Cap on concurrent LLM calls inside extract_triples_llm; 0 disables the semaphore.")

    # ── Bridge operation cadences (host-driven) ──────────────
    search_augmentation: bool = Field(default=True, description="Augment search with graph hypotheses (BridgeConfig default source).")
    extract_on_ltm_saved: bool = Field(default=True, description="Extract triples when nmem saves an LTM entry (BridgeConfig default source).")
    cluster_on_full_cycle: bool = Field(default=True, description="Run clustering on the full cycle (BridgeConfig default source).")
    dreamstate_on_nightly: bool = Field(default=True, description="Run dreamstate nightly (BridgeConfig default source).")
    dreamstate_bridge_holes: bool = Field(default=True, description="Dreamstate: BRIDGE structural holes (similar-but-unconnected node pairs) by creating an edge, not just hypothesizing about them — the internal home for graph_hypothesis signals. LLM-judges each pair (relation + confidence), falling back to a similarity heuristic when no backend. Self-organizes the graph; off = today's behavior (holes only hypothesized).")
    dreamstate_bridge_heuristic_similarity: float = Field(default=0.85, description="Fallback (no-LLM) threshold: bridge a hole with a generic 'related_to' edge only when similarity >= this. Conservative so heuristic bridging can't over-connect the graph.")
    dreamstate_bridge_max_per_cycle: int = Field(default=5, description="Max holes bridged per dreamstate cycle (bounds LLM cost + edge growth).")
    emit_curiosity_for_hypotheses: bool = Field(default=True, description="Emit curiosity signals for hypotheses (BridgeConfig default source).")
    curiosity_business_impact_from_goals: bool = Field(default=True, description="Weight curiosity PRESSURE by goal-relevance: set a signal's business_impact (30% of its composite salience) to the max cosine similarity of its statement to the agent's STANDING objectives (external goals), instead of a flat 0.5. Curiosity relevant to the agent's PURPOSE then presses harder, so the drive arbiter balances inward-vs-world by relevance and the balance EMERGES per-agent from its objectives — no fixed ratio. Objectives-weighted (stable purpose), not the churning active-goal set. Off (default) or no objectives / any failure → flat 0.5 (byte-identical).")
    dream_node_backlog: int = Field(default=0, description="Young-agent self-sustain: run a FULL dreamstate cycle (self-organize + emit curiosity) once enough NEW graph nodes have accreted since the last dreamstate. Lets an agent that never builds coherence pressure still dream — and get curious — as its graph grows, closing graph→hypotheses→curiosity→new-goal without the coherence gate or a fixed clock. This value is the FLOOR (young-agent cadence); the effective threshold is max(this, nodes * dream_node_backlog_fraction) so it grows with graph size (see that knob). Keyed on the PERSISTED node count so it survives restarts; only fires while nodes are actually being added (a stable graph stays quiet). 0 = OFF (master switch — byte-identical).")
    dream_node_backlog_fraction: float = Field(default=0.15, description="Maturity scaling for dream_node_backlog: the effective backlog threshold is max(dream_node_backlog, int(node_count * this)), so a larger graph dreams only after proportionally more growth (~this fraction). This keeps the dreamstate COST-RATE roughly constant as the agent matures (dreamstate cost grows with graph size, so a fixed small threshold would churn) while the floor keeps a young agent dreaming fast. Only applies when dream_node_backlog > 0.")
    drive_tick_seconds: float = Field(default=5.0, description="Drive-loop tick cadence (seconds), read by the host drive_loop.")
    goal_lifecycle_external: bool = Field(default=False, description="B-ii D2: when True, SKIP the dreamstate-embedded goal-lifecycle (impasse-tick / decompose / detect+resolve / abandon in _dreamstate_goals + the orphaned-verify-goal reap in dreamstate) because an EXTERNAL per-agent driver owns it (agent_core _lifecycle_loop -> bridge.run_goal_lifecycle, owner-scoped). Default False = today's dreamstate-embedded lifecycle (byte-identical). Set True together with agent_core goal_lifecycle.loop_enabled at the D2 cutover so the lifecycle has exactly ONE driver (the impasse-tick is a monotonic counter). A non-agent_core consumer (e.g. a bespoke host) or a loop-off process leaves this False and keeps the dreamstate-embedded lifecycle unchanged.")
    prediction_enabled: bool = Field(default=True, description="Host gate for whether to instantiate the prediction plugin.")

    # ── LLM max_tokens budgets ───────────────────────────────
    extract_max_tokens: int = Field(default=2048, description="max_tokens for triple extraction.")
    extract_enrich_max_tokens: int = Field(default=256, description="max_tokens for the pass-2 single-edge upgrade query.")
    prediction_max_tokens: int = Field(default=2048, description="max_tokens for prediction generation.")
    hypothesis_plausibility_max_tokens: int = Field(default=512, description="max_tokens for the plausibility cascade.")
    hypothesis_abductive_max_tokens: int = Field(default=1024, description="max_tokens for the abductive candidate-causes list.")
    hypothesis_shape_max_tokens: int = Field(default=512, description="max_tokens for mechanistic/counterfactual/exception/analogical shapes.")
    procedural_enrich_max_tokens: int = Field(default=512, description="max_tokens for procedural enrichment.")

    # ── Edge-type auto-promotion (BL-1 / sweep C.a) ──────────
    extract_autopromote_edge_types_enabled: bool = Field(default=True, description="Dreamstate: autonomously promote proposed edge-types recurring across >= extract_autopromote_min_sources distinct sources into the canonical vocab (replays their held triples into edges + accepts forward via _load_canonical_edge_types). Lets an agent learn its own domain edge vocabulary. Off = proposals accumulate for manual review only.")
    extract_autopromote_min_sources: int = Field(default=3, description="Min distinct source entries that must have proposed an edge-type before auto-promotion (unproven one-offs never promote).")

    # ── Multi-turn extraction (0.7.0 Stage B) ────────────────
    extract_multi_turn_enabled: bool = Field(default=True, description="Chunked multi-turn extraction for large source content.")
    extract_chunk_threshold_chars: int = Field(default=6000, description="Content shorter than this stays single-shot even when multi-turn is on.")
    extract_chunk_max_chars: int = Field(default=3000, description="Target chars per chunk for multi-turn extraction.")

    # ── validators ───────────────────────────────────────────
    @field_validator("recipient_interests", "vllm_backends", "drives_outward_actions", mode="before")
    @classmethod
    def _split_csv(cls, v: Any) -> Any:
        """Accept a comma-separated string from env for list fields (NoDecode)."""
        if isinstance(v, str):
            return [s.strip() for s in v.split(",") if s.strip()]
        return v

    @model_validator(mode="before")
    @classmethod
    def _seed_temperament_axes(cls, data: Any) -> Any:
        """Any of the four temperament axes not explicitly provided defaults from
        the preset selected by ``temperament`` (per-axis env still overrides)."""
        if isinstance(data, dict):
            chosen = data.get("temperament")
            if chosen is None:
                chosen = os.environ.get("NMEM_SYM_TEMPERAMENT", "conscientious")
            preset = _TEMPERAMENT_PRESETS.get(str(chosen), _TEMPERAMENT_PRESETS["conscientious"])
            for axis in _TEMPERAMENT_AXES:
                if data.get(axis) is None:
                    data[axis] = preset[axis]
        return data

    @model_validator(mode="before")
    @classmethod
    def _seed_companion_temperament(cls, data: Any) -> Any:
        """Seed the companion relational knob bundle from its preset (decision #2), and the preset
        itself from the persona when unset (decision #3).

        Resolution order for the preset: explicit ``companion_temperament`` > env
        ``NMEM_SYM_COMPANION_TEMPERAMENT`` > persona-derived (``companion_persona``) > ``balanced``.
        Any knob not explicitly provided defaults from the resolved preset (per-knob env still
        overrides, because we only fill ``None``s). We also write the resolved preset name back to
        ``companion_temperament`` so the persisted/logged temperament reflects the persona seed.
        Independent of ``companion_mode`` — resolving the bundle is harmless when the lane is off.
        """
        if isinstance(data, dict):
            chosen = data.get("companion_temperament")
            if chosen is None:
                chosen = os.environ.get("NMEM_SYM_COMPANION_TEMPERAMENT")
            if chosen is None:
                chosen = _companion_preset_from_persona(
                    data.get("companion_persona")
                    or os.environ.get("NMEM_SYM_COMPANION_PERSONA"))
            if chosen is None or str(chosen) not in _COMPANION_TEMPERAMENT_PRESETS:
                chosen = "balanced"
            data["companion_temperament"] = str(chosen)
            preset = _COMPANION_TEMPERAMENT_PRESETS[str(chosen)]
            for axis in _COMPANION_KNOB_AXES:
                if data.get(axis) is None:
                    data[axis] = preset[axis]
        return data

    @model_validator(mode="after")
    def _relief_engine_requires_honest_discharge(self) -> "SymSettings":
        """A6: the relief engine's whole point is OUTCOME-gated settlement (two-stage relief,
        guard release, reconcile crediting). With honest discharge off, tick() converts every
        non-raising handler to full success — a reconcile returning 0.0 would still relieve, and
        outward stubs would release their guards without doing the work. Rather than run a
        silently-defeated engine, coerce honest discharge ON (with a warning) so the dependency
        can't be misconfigured."""
        if self.drives_relief_engine and not self.drives_honest_discharge:
            import warnings
            warnings.warn(
                "drives_relief_engine requires drives_honest_discharge — the engine's settlement "
                "is outcome-gated; enabling drives_honest_discharge automatically.",
                stacklevel=2)
            self.drives_honest_discharge = True
        return self

    @model_validator(mode="after")
    def _maturity_schedule_requires_honest_discharge(self) -> "SymSettings":
        """§7.3b: the maturity schedule's discharge-success signals (cumulative genuine discharges +
        per-drive success EWMA) are only meaningful under honest discharge. With it OFF, tick()
        converts every non-raising handler — including an explicit 0.0 no-op — into full success, so
        no-op actions would inflate the genuine-discharge count and earn setpoint headroom instead of
        being throttled as churn. Coerce honest discharge ON (with a warning) so the signal is real."""
        if self.drives_maturity_schedule and not self.drives_honest_discharge:
            import warnings
            warnings.warn(
                "drives_maturity_schedule requires drives_honest_discharge — its discharge-success "
                "signal is outcome-gated; enabling drives_honest_discharge automatically.",
                stacklevel=2)
            self.drives_honest_discharge = True
        return self

    @model_validator(mode="after")
    def _omission_guilt_requires_affective_integrity(self) -> "SymSettings":
        """Loop 2e: omission guilt is minted as an A7 `papered_over` concern and reckoned by the
        same machinery, so it needs the whole affective-integrity stack. Coerce it on HERE — this
        validator is defined BEFORE _affective_integrity_requires_relief_engine so that, once we set
        the flag, that validator (running after) coerces the rest of the chain (relief engine →
        honest discharge → concerns → persistence). Also guard the damping knobs."""
        if self.drives_omission_guilt:
            if not self.drives_affective_integrity:
                import warnings
                warnings.warn(
                    "drives_omission_guilt requires drives_affective_integrity — omission guilt is "
                    "an A7 papered_over concern reckoned by the same path; enabling it.", stacklevel=2)
                self.drives_affective_integrity = True
            if not (0.0 <= self.signal_damping_attenuation <= 1.0):
                raise ValueError(
                    "signal_damping_attenuation must be in [0,1] (fraction of a damped signal's "
                    "concern amount turned down).")
            if self.omission_guilt_factor <= 0.0:
                raise ValueError(
                    "omission_guilt_factor must be > 0 so a matured damped signal genuinely accrues "
                    "guilt (a zero factor makes willful blindness free and defeats the loop).")
            if self.damped_stamp_decay <= 0.0:
                raise ValueError(
                    "damped_stamp_decay must be > 0 so a damped-signal stamp eventually evicts (the "
                    "naivety window); a non-positive decay would make stamps immortal like guilt.")
        return self

    @model_validator(mode="after")
    def _postmortem_mode_valid_and_requires_failure_memory(self) -> "SymSettings":
        """Stage A validity + dependency. 'active' WRITES distilled lessons via record_failure,
        which no-ops unless failure_memory_enabled — so coerce it on (else 'active' silently
        writes nothing). 'canary' only reads/logs, so it doesn't need it."""
        if self.postmortem_mode not in ("off", "canary", "active"):
            raise ValueError(
                "postmortem_mode must be 'off' | 'canary' | 'active', "
                f"got {self.postmortem_mode!r}")
        if self.postmortem_mode == "active" and not self.failure_memory_enabled:
            import warnings
            warnings.warn(
                "postmortem_mode='active' requires failure_memory_enabled — Stage A writes "
                "distilled lessons into symbol_failures (record_failure no-ops otherwise); "
                "enabling failure_memory_enabled.", stacklevel=2)
            self.failure_memory_enabled = True
        return self

    @model_validator(mode="after")
    def _remedy_goals_requires_active_and_goals(self) -> "SymSettings":
        """Phase B.2 mutates goals from distilled lessons, so it needs the distiller WRITING
        (active) and the goal subsystem live. Coerce both on (with the active→failure_memory
        coercion applied here too, since the mode validator above already ran)."""
        if self.postmortem_remedy_goals:
            if self.postmortem_mode != "active":
                import warnings
                warnings.warn(
                    "postmortem_remedy_goals requires postmortem_mode='active' — remedies act on "
                    "distilled lessons; enabling active mode.", stacklevel=2)
                self.postmortem_mode = "active"
                self.failure_memory_enabled = True
            if not self.goals_enabled:
                import warnings
                warnings.warn(
                    "postmortem_remedy_goals requires goals_enabled — remedies mutate goals; "
                    "enabling goals_enabled.", stacklevel=2)
                self.goals_enabled = True
        return self

    @model_validator(mode="after")
    def _acquisition_requires_remedy_goals(self) -> "SymSettings":
        """Phase C is triggered from the remedy layer (a capability_gap with no workaround), so it
        needs Phase B.2 acting. Coerce it on (which in turn coerces active + goals). Also guard the
        one safety invariant: auto_execute with a NON-empty allowlist is the only way anything runs
        without approval — an empty allowlist (default) means auto_execute is inert, which is fine."""
        if self.capability_acquisition_enabled and not self.postmortem_remedy_goals:
            import warnings
            warnings.warn(
                "capability_acquisition_enabled requires postmortem_remedy_goals — acquisition is a "
                "capability_gap remedy; enabling postmortem_remedy_goals.", stacklevel=2)
            self.postmortem_remedy_goals = True
            if self.postmortem_mode != "active":
                self.postmortem_mode = "active"
                self.failure_memory_enabled = True
            self.goals_enabled = True
        return self

    @model_validator(mode="after")
    def _affective_integrity_requires_relief_engine(self) -> "SymSettings":
        """A7: the guilt drive + self-deception fork + reckoning live inside the relief engine's
        reconcile path, so they need it on (which in turn coerces honest discharge). Also guard the
        one hard invariant the mechanism relies on: guilt must be genuinely positive so it
        accumulates and lingers (the clawback handles the reward-hacking guarantee structurally)."""
        if self.drives_affective_integrity:
            if not self.drives_relief_engine:
                import warnings
                warnings.warn(
                    "drives_affective_integrity requires drives_relief_engine — the guilt/reckon "
                    "machinery lives in the reconcile path; enabling drives_relief_engine.",
                    stacklevel=2)
                self.drives_relief_engine = True
                if not self.drives_honest_discharge:
                    self.drives_honest_discharge = True
            if not self.concerns_enabled:
                # Guilt IS built from concerns ('papered_over'); without the concern store the whole
                # layer silently no-ops (_affective_on rejects it). Coerce it on.
                import warnings
                warnings.warn(
                    "drives_affective_integrity requires concerns_enabled — guilt is carried by "
                    "'papered_over' concerns; enabling concerns_enabled.", stacklevel=2)
                self.concerns_enabled = True
            if not getattr(self, "concern_persistence_enabled", False):
                # Guilt must SURVIVE restart (durable reckoning + stored clawback residual) — that
                # requires native-concern persistence. Coerce it on.
                import warnings
                warnings.warn(
                    "drives_affective_integrity requires concern_persistence_enabled — guilt "
                    "obligations must persist across restart; enabling it.", stacklevel=2)
                self.concern_persistence_enabled = True
            if self.guilt_debit_base <= 0.0:
                raise ValueError(
                    "guilt_debit_base must be > 0 so self-deception genuinely accrues lingering "
                    "guilt (a zero debit makes self-deception free and defeats the whole layer).")
        return self


# The singleton every consumer reads: `from nmem_sym import config; config.settings.<field>`.
settings = SymSettings()


# ══════════════════════════════════════════════════════════════
# Hardcoded engine constants (NOT env-tunable — stay module-level)
# ══════════════════════════════════════════════════════════════

EMBED_DIMENSIONS = 384

# Activation engine defaults
MAX_ACTIVATED_NODES = 50
MAX_HOPS = 3
TIMEOUT_MS = 100
DECAY_FACTOR = 0.6
SEED_TOP_K = 10
MIN_SEED_SIMILARITY = 0.05

# Entity resolution
MERGE_THRESHOLD = 0.90
ALIAS_THRESHOLD = 0.80

# Plasticity (LTP/LTD)
LTP_INCREMENT = 0.1           # ltp_score increase per useful report
# ── Edge circuit breaker: active re-evaluation of HELD edges ──
# Constants placed with the other plasticity constants; the runtime flags live on SymSettings below.
EDGE_CIRCUIT_BREAKER_LTM_SIMILARITY = 0.5   # loose candidate floor for the contradiction judge (same as the hypothesis judge)

LTD_INCREMENT = 0.05          # ltd_score increase per unused report
MYELINATION_THRESHOLD = 0.8   # ltp_score to set myelinated=TRUE
LTD_WEIGHT_FLOOR = 0.05       # minimum edge weight after LTD decay
HEBBIAN_MIN_COACTIVATIONS = 3 # co-activation count before shortcut creation
RECORD_TRAVERSALS = True      # toggle traversal bookkeeping

# Exploration activation overrides (for dreamstate deep traversal)
EXPLORATION_MAX_HOPS = 5
EXPLORATION_DECAY_FACTOR = 0.8
EXPLORATION_MAX_NODES = 100
EXPLORATION_TIMEOUT_MS = 10_000
EXPLORATION_THRESHOLD_SCALE = 0.5

# Dreamstate cycle
DREAMSTATE_INTERVAL_HOURS = 8
DREAMSTATE_HOUR_UTC = 3
DREAMSTATE_MAX_SESSION_CYCLES = 10
DREAMSTATE_CONVERGENCE_THRESHOLD = 1
DREAMSTATE_EMPTY_CYCLE_PATIENCE = 5
DREAMSTATE_SALIENCE_DECAY_FACTOR = 0.9
DREAMSTATE_SALIENCE_FLOOR = 0.1
DREAMSTATE_SALIENCE_STALE_DAYS = 30
DREAMSTATE_HOLE_MIN_SIMILARITY = 0.5
# Upper bound for structural-hole detection; defaults to MERGE_THRESHOLD so
# structural-hole detection and clustering don't overlap.
DREAMSTATE_HOLE_MAX_SIMILARITY = MERGE_THRESHOLD
DREAMSTATE_HOLE_SAMPLE_MULTIPLIER = 3

# Hypothesis generation (non-tunable stage thresholds)
HYPOTHESIS_MIN_NOVELTY = 0.3      # stage 2 filter threshold
HYPOTHESIS_MIN_PLAUSIBILITY = 0.5 # stage 3 minimum to store
HYPOTHESIS_MAX_PER_ACTIVATION = 10 # cap hypotheses per activate() call

# Prediction plugin (non-tunable defaults)
PREDICTION_MAX_HOPS = 4
PREDICTION_DECAY_FACTOR = 0.7
PREDICTION_MAX_NODES = 30
PREDICTION_TIMEOUT_MS = 200
PREDICTION_THRESHOLD_SCALE = 0.7
PREDICTION_UNCERTAIN_THRESHOLD = 0.3
PREDICTION_MAX_RECENT_ACTIONS = 10
PREDICTION_ACTION_LOOKBACK_HOURS = 24
PREDICTION_GROUNDING_LOOKBACK_HOURS = 48

# Adaptive depth (coarse-to-detailed planning)
PREDICTION_COARSE_MAX_HOPS = 2
PREDICTION_COARSE_MAX_NODES = 15
PREDICTION_COARSE_TIMEOUT_MS = 100
PREDICTION_AMBIGUITY_THRESHOLD = 0.5   # uncertain/total ratio triggering deep scan
PREDICTION_RISK_TRIGGERS_DEEP = True   # any risk in coarse scan → automatic deep

# Cross-turn deliberation
PREDICTION_DELIBERATION_TTL_HOURS = 72

# Unexperienced state exploration (counterfactual imagination)
PREDICTION_IMAGINE_LIMIT = 5
PREDICTION_IMAGINE_MIN_CAUSAL_EDGES = 2
PREDICTION_IMAGINE_MAX_ACTIVATION_COUNT = 3

# Analogy scoring weights
ANALOGY_STRUCTURAL_WEIGHT = 0.4
ANALOGY_SEMANTIC_WEIGHT = 0.4
ANALOGY_WEIGHT_WEIGHT = 0.2


# ── Edge types ──────────────────────────────────────────────
# Generic types that apply to any domain. Surfaced as actual sets so the 0.5.0
# extraction prompt can enforce a preference order:
# CAUSAL > MECHANISM > STRUCTURAL > TEMPORAL > ASSOCIATIVE.
# Also re-used by the hypothesis path-sampler weighting and bridge healthcheck.

CAUSAL_EDGE_TYPES: frozenset[str] = frozenset({
    "causes", "prevents", "increases_risk", "decreases_risk",
    "triggers", "resolves",
})

# 0.6.0 Stage C — extraction contradiction detection pairs.
CONTRADICTING_EDGE_PAIRS: frozenset[tuple[str, str]] = frozenset({
    ("causes", "prevents"),
    ("triggers", "resolves"),
    ("increases_risk", "decreases_risk"),
    ("confirms", "contradicts"),
    ("temporal_before", "temporal_after"),
})

# Theoretical / evidential relationships that bear *some* mechanism but stop
# short of direct causation.
MECHANISM_EDGE_TYPES: frozenset[str] = frozenset({
    "correlates_with", "contradicts", "supersedes",
})

STRUCTURAL_EDGE_TYPES: frozenset[str] = frozenset({
    "instance_of", "part_of", "subtype_of",
    "observed_by", "reported_by", "confirmed_by", "disputed_by",
})

TEMPORAL_EDGE_TYPES: frozenset[str] = frozenset({
    "temporal_before", "temporal_after", "concurrent_with", "preceded_by",
})

# Last-resort fallback. If >30% of an extraction corpus lands here the substrate
# is being starved — surfaced in healthcheck.
ASSOCIATIVE_EDGE_TYPES: frozenset[str] = frozenset({
    "related_to",
})

# Internal self-observation edges — used by the self-model plugin.
SELF_MODEL_EDGE_TYPES: frozenset[str] = frozenset({
    "self_observes", "self_promoted_to",
    "self_capable_of", "self_limited_by", "self_learned_from",
    "self_improves_at", "self_degrades_at",
    "self_uncertain_of", "self_covers",
})

# Procedural memory / goal-directed reasoning edges.
PROCEDURAL_EDGE_TYPES: frozenset[str] = frozenset({
    "compiled_from", "applies_to", "achieves",
    "sub_goal_of", "resolves_goal", "triggers_goal",
})

DEFAULT_EDGE_TYPES: frozenset[str] = (
    CAUSAL_EDGE_TYPES
    | MECHANISM_EDGE_TYPES
    | STRUCTURAL_EDGE_TYPES
    | TEMPORAL_EDGE_TYPES
    | ASSOCIATIVE_EDGE_TYPES
    | SELF_MODEL_EDGE_TYPES
    | PROCEDURAL_EDGE_TYPES
)

# Edge-type weights for hypothesis path quality scoring (0.5.1). Used by
# hypothesis.find_novel_paths to weight paths and reject purely-associative ones.
HYPOTHESIS_EDGE_TYPE_WEIGHTS: dict[str, float] = {
    **{t: 1.0 for t in CAUSAL_EDGE_TYPES},
    **{t: 1.0 for t in MECHANISM_EDGE_TYPES},
    **{t: 0.5 for t in STRUCTURAL_EDGE_TYPES},
    **{t: 0.5 for t in TEMPORAL_EDGE_TYPES},
    **{t: 0.2 for t in ASSOCIATIVE_EDGE_TYPES},
    **{t: 0.7 for t in SELF_MODEL_EDGE_TYPES},
    **{t: 0.7 for t in PROCEDURAL_EDGE_TYPES},
}
