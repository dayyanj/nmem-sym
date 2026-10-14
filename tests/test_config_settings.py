"""SymSettings acceptance: naming law (no aliases), default parity, renames,
the killed alias, temperament seeding, and env coercion.

Guards the P2 config-alignment migration: every flag has ONE canonical name where
env == NMEM_SYM_ + FIELD.upper(), defaults are byte-for-byte what the pre-migration
os.environ.get() code produced, and the 24 default-ON booleans stay ON.
"""
import importlib.util
from pathlib import Path

import pytest

_CONFIG_PATH = Path(__file__).resolve().parents[1] / "src/nmem_sym/config.py"


def _load():
    """Load the config module in isolation so env changes take effect per-call."""
    spec = importlib.util.spec_from_file_location("nmem_sym_config_test", _CONFIG_PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


config = _load()
SymSettings = config.SymSettings
PREFIX = SymSettings.model_config["env_prefix"]


# ── invariant: no aliases, one canonical name per flag ───────

def test_no_validation_aliases():
    """The alignment law: no field may carry a validation_alias — the env var IS
    PREFIX + field.upper(), full stop."""
    aliased = [n for n, f in SymSettings.model_fields.items() if f.validation_alias]
    assert aliased == []


@pytest.mark.parametrize("name", list(SymSettings.model_fields))
def test_canonical_env_name_roundtrips(monkeypatch, name):
    """Setting NMEM_SYM_<FIELD_UPPER> must land on <field> for every field."""
    field = SymSettings.model_fields[name]
    anno = field.annotation
    def _sample(default, *, step):
        """A value satisfying BOTH the field's own ge/gt floor AND its le/lt ceiling, else `default`.

        This test checks the env-name alignment law, not value semantics, so it
        must not fail merely because a field declares a legitimate bound (e.g.
        dreamstate_gain_window_hours is ge=25; reflection_probe_exec_cap is le=4).
        Reads the constraints rather than maintaining an exclusion list — and
        respects the CEILING too, so a small le no longer makes the sample
        overshoot into a ValidationError.
        """
        lo = hi = None
        for meta in getattr(field, "metadata", ()):  # pydantic Ge / Gt / Le / Lt
            if getattr(meta, "ge", None) is not None:
                lo = meta.ge
            if getattr(meta, "gt", None) is not None:
                lo = meta.gt + step
            if getattr(meta, "le", None) is not None:
                hi = meta.le
            if getattr(meta, "lt", None) is not None:
                hi = meta.lt - step
        val = default
        if lo is not None and lo > val:
            val = lo
        if hi is not None and hi < val:
            val = hi
        return val

    if anno is bool:
        raw, expected = "1", True
    elif anno is int:
        expected = int(_sample(7, step=1))
        raw = str(expected)
    elif anno is float:
        expected = float(_sample(0.123, step=1e-6))
        raw = repr(expected)
    else:
        raw = expected = None  # str / list / optional — covered elsewhere
    if raw is None:
        pytest.skip("non-scalar field covered by dedicated tests")
    monkeypatch.setenv(PREFIX + name.upper(), raw)
    assert getattr(SymSettings(), name) == expected


# ── default parity ───────────────────────────────────────────

_DEFAULT_ON = {
    "goal_dedup_enabled",   # graduated 2026-09-21 (§16): validated on agent_m's corpus first
    "analogy_reject_alias_pairs", "cluster_on_full_cycle", "dreamstate_on_nightly",
    "emit_curiosity_for_hypotheses", "emotion_regulation_learning", "extract_on_ltm_saved",
    "extraction_bias_causal", "extraction_require_mechanism", "hypotheses_enabled",
    "hypothesis_abductive_enabled", "hypothesis_analogical_completion_enabled",
    "hypothesis_auto_ground", "hypothesis_competition_enabled", "hypothesis_exception_enabled",
    "hypothesis_journal_dual_write", "hypothesis_mechanistic_enabled",
    "hypothesis_revalidate_grounded_enabled", "edge_circuit_breaker_enabled", "prediction_adaptive_depth",
    "prediction_confounder_detection", "prediction_dreamstate_enabled",
    "prediction_novelty_gate_enabled", "retention_enabled", "search_augmentation",
    "self_model_concept_clusters", "trace_persist_enabled",
    # §6.0 drive-homeostasis: pure-observability rich signals, intentionally default ON.
    "interoception_rich_signals",
    # Relational/ecological self — GRADUATED default-on 2026-09-12 (validated on agent_m;
    # the novelty-quota actuator makes 'active' safe by construction, and a new agent is
    # inert until it accrues grounded relationships). relational_surfacing_mode='active' is
    # a str, not a bool, so it isn't in this set.
    "relational_self_enabled", "relational_surfacing_enabled",
    # Relational decay/expiry — default-on maintenance so beliefs reflect the current world.
    "relational_decay_enabled",
    # Drive-homeostasis — GRADUATED default-on 2026-09-12 (both validated live on agent_m):
    #  novelty_concern_cap: the setpoint temper's concern-channel half — stops novelty pinning at
    #    max and starving the winner-take-all arbiter (inert unless threshold < setpoint < max).
    #  prediction_deadline_resolution: overdue predictions resolve on their deadline so the bound
    #    uncertainty concern can discharge (closes the pressure-out loop).
    "novelty_concern_cap", "prediction_deadline_resolution",
    # Drive-homeostasis Phase-1 Coherence — GRADUATED default-on 2026-09-13: feeds coherence's
    # named-contradiction concern intake (extraction.contradiction / hypothesis.disputed) now that
    # coherence has an arbitration setpoint cap and both discharge paths (reconcile + reckon) are
    # verified. See config.drive_event_envelope + _design/drives-feed-discharge-map.md §5.
    "drive_event_envelope",
    # Drive-homeostasis Phase-2 balance — §7.3c bounded arbitration aging: a service guarantee so a
    # chronically out-competed CLOSED-LOOP drive eventually wins a turn. Default-on (rank-only +
    # eligibility-gated on un-boosted pressure ⇒ NOT a pressure floor; open-loop drives never aged),
    # and the boost is 0 without accrued starvation, so an unstarved arbiter is byte-identical.
    "drives_aging_enabled",
    # Drive-homeostasis §6.4 competence contract — GRADUATED default-on 2026-09-13: proven via
    # tests/test_competence_contract_e2e.py (full lifecycle through the real arbiter/dispatch) + a
    # live forced-weak-capability trial on agent_m. DORMANT unless self_capability_enabled feeds
    # self_capability_stats AND a capability is weak; the remedy action arm additionally needs
    # postmortem_remedy_goals (else improve_capability → 'disabled', backoff-bounded). Safe default.
    "drives_contract_competence",
    # T075 default-on (2026-09-27): a weak capability's competence concern is SUSPENDED (backed off,
    # re-validating) while a durable available workaround covers it — closes an otherwise-unclosable
    # loop without a false 'recovered' or maturity credit. Gated by drives_contract_competence.
    "competence_workaround_suspend",
    # Drive-homeostasis Phase-2 balance — §7.3b situational-maturity schedule: GRADUATED default-on.
    # Modulates the per-drive arbitration setpoints by developmental stage (graph size × cumulative
    # genuine discharges) + per-drive discharge success; clamped in-band (never uncaps). It REQUIRES
    # honest discharge (the validator coerces it on — see drives_honest_discharge below), so both
    # flags are default-on together.
    "drives_maturity_schedule",
    # Coerced on by the maturity-schedule validator (its discharge-success signal is outcome-gated);
    # default-on follows from drives_maturity_schedule being default-on.
    "drives_honest_discharge",

    # Bucket-5 Phase-3 Stage-C evidence-gated close — GRADUATED default-on 2026-10-13 (validated on the
    # reference agent: 33/33 enforced redirects correct over ~6d, 0 violations; narrow + bounded + fail-open;
    # its OUTCOME_AXIS evidence dep is default-on). See config.py goal_close_gate_enforce.
    "goal_close_gate_enforce",

    # ── v1.0.0 wild-test release — BATCH founder-graduation 2026-09-15 (not per-flag
    # evidence): the proven-in-testbed capability set turned on by default for wild
    # testing. Prod agents (AGENT_A/a reference deployment) migrate to the new system FRESH, so no
    # in-situ blast radius. Proactive-speech + goal_lifecycle_external + outcome_surprise
    # + the eval/falsified/safety flags stay OFF. hypothesis_grounding_llm_enabled is
    # coerced on with the prediction-grounding flip. See config.py for per-flag docs.
    "analogy_enabled", "capability_acquisition_canon_llm", "capability_acquisition_canonicalize",
    "capability_acquisition_enabled", "concern_persistence_enabled", "concerns_enabled",
    "consolidation_enabled", "curiosity_business_impact_from_goals", "curiosity_concerns_enabled",
    "curiosity_multiaxis_mirror", "dreamstate_bridge_holes", "dreamstate_gain_budget_enabled",
    "drives_affective_integrity", "drives_contract_recall", "drives_contract_uncertainty",
    "drives_create_goals", "drives_enabled", "drives_goal_llm_enrich",
    "drives_omission_guilt", "drives_relief_engine", "emotion_enabled",
    "extract_autopromote_edge_types_enabled", "extract_multi_turn_enabled", "extraction_pass2_enrich",
    "failure_memory_enabled", "goal_planner_llm_enabled", "goal_planning_enabled",
    "goal_registry_enabled", "goal_reinforce_post_enrich", "goals_enabled",
    "hypothesis_counterfactual_enabled", "hypothesis_grounding_exclude_self_authored",
    "hypothesis_grounding_llm_enabled", "hypothesis_posterior_enabled",
    "hypothesis_supersession_requires_exclusivity",
    "metacog_live_concern_signals", "metacog_scope_source_enabled", "metacog_scoped_competence_enabled",
    "obligation_persistence_enabled", "obligations_enabled", "postmortem_remedy_goals",
    "prediction_enabled", "prediction_grounding_llm_enabled", "prediction_llm_reasoning_enabled",
    "procedure_llm_enrichment", "procedures_enabled", "recall_drive_enabled",
    "schemas_enabled", "schema_gap_goals_enabled", "self_capability_enabled", "self_model_agent_perception",
    "self_model_attention_patterns", "self_model_causal_self", "self_model_counterfactual",
    "self_model_enabled", "self_model_gap_awareness", "self_model_path_observation",
    "self_model_somatic_markers", "sensory_context_enabled", "strategy_memory_enabled",
    "surfacing_credit_enabled", "surfacing_echo_enabled", "surfacing_ledger_enabled",
    "temporal_awareness_enabled", "uncertainty_speculation_backlog", "utility_plasticity_enabled",
    "world_model_enabled",
    # Companion attunement §13 phase 2: the deviation (learned-baseline) refinement of the outreach
    # brake is default-on UNDER companion_attunement_enabled (itself default-OFF), so the whole lane is
    # inert by default; this is the kill switch to fall back to absolute braking. Not a wild-test flip.
    "companion_affect_deviation_enabled",
    # Companion attunement §13 outcome-grounded learning: the brake calibrates per-person from reception
    # outcomes. Default-on UNDER companion_attunement_enabled (default-OFF) → inert by default; kill
    # switch to freeze the brake at the configured sensitivity for everyone.
    "companion_attune_learning_enabled",
    # Chat-injected intents pursuable (9ad8213): a first-person commitment/ask in conversation becomes
    # a durable prioritised `external` goal via inject_goal so the drive loop pursues what was
    # discussed. Intentionally default-ON and DECOUPLED from companion_mode — every agent should act
    # on what it said; a mis-fire costs one deduped goal, not a breach. Set FALSE to keep chat out of
    # the goal queue.
    "chat_intent_goals_enabled",
    # T099 GRADUATED default-on 2026-09-27: the volunteered-undertaking → relational-thread bootstrap
    # (self_undertaking → note_self_undertaking → note_thread). Producer + wiring already existed; only
    # the default was off, leaving the "remember + return" lane's only organic bootstrap dormant. STILL
    # gated by companion_mode (default-OFF), so a business-only agent is byte-identical.
    "companion_self_undertaking_enabled",
    # T123 lever B (b): keep a HOLD/PROTECT self-undertaking ("keep X safe/secret") OUT of the goal
    # queue — a protect promise minted as a pursuit goal turns into a locate/expose hunt (#1039 canary).
    # Default-ON (protective); a false skip costs one un-minted goal the human can re-ask for.
    "undertaking_hold_directive_skip",
    # "Feels mechanical" arc — GRADUATED default-on 2026-09-24 (validated live on agent_m; founder call).
    # Conversant proactive VOICE (general, not companion-gated): phrase pending utterances naturally from
    # substance instead of a raw telemetry template; both inert unless a pending-utterance producer mints,
    # fail-open.
    "pending_utterance_llm_phrasing", "pending_utterance_compose_at_delivery",
    # Living interlocutor thread (companion): READ a grounded per-person block into the reply + WRITE what
    # the person shares into their Relationship. Inert unless companion_mode is on; detached + fail-open.
    "companion_live_threads_enabled", "companion_relationship_in_prompt_enabled",
    # ── Flag-graduation batch 2026-10-03 (.dev_docs/flag-graduation-map.md) ──
    # 12 flags graduated default-on after the audit: armed + healthy on all 3 reference agents,
    # deps on, tests cover the on-path, off is not the correct permanent default. Each flag's
    # config.py description carries its own "GRADUATED default-on 2026-10-03" note.
    "online_action_prediction", "action_specialized_models", "temporal_edge_writing",
    "outcome_surprise_enabled", "drives_comms_intent_no_goal", "foundational_guard_enabled",
    "goal_retention_enabled", "goal_collapse_enabled", "goal_reap_orphaned_enabled",
    "goal_admission_gate", "goal_lineage_enabled", "goal_frame_regrounding_enabled",
    # The 4 T13x surfacing flags graduated once on-path smoke tests landed
    # (tests/test_prediction_surfacing_flags.py): armed on all 3 reference agents, fail-open.
    "prediction_injection", "trajectory_seeded_activation", "path_context_enabled", "wake_subgraph_diff",
    # Chronos (endogenous temporal sense) graduated default-on 2026-10-03: sensing + bounded,
    # fail-open/additive; verified no downstream assumes it off. absence_notice stays OFF (dead +
    # proactive-message). consolidation/behaviour require drives (default-on).
    "chronos_enabled", "chronos_consolidation_enabled", "chronos_expectations_enabled",
    "chronos_behaviour_enabled",
    # Reflection PROPOSITIONAL tier graduated default-on 2026-10-03: the tick reflects + surfaces +
    # advises, but self-beliefs do NOT move — the belief-mover reflection_learning_enabled (and
    # consolidate / probe_execute / autonomous_injection / efficacy_gate) stay OFF by design.
    "reflection_enabled", "reflection_corroboration_enabled", "reflection_surface_enabled",
    "reflection_modulate_enabled", "reflection_guard_enabled", "reflection_guard_thrash_enabled",
    "reflection_probe_enabled",
    # BATCH graduation 2026-10-07 (evidence-validated against live data; see flag-graduation-map.md):
    #  foundational_self_requires_anchor — armed fleet-wide 2026-10-06, flip held (0 foundational),
    #    98/125 self-nodes faded, no harm; the rumination root-fix (dep foundational_guard_enabled on).
    #  emotion_concern_affect — healthy live affect read (frustration-not-boredom), low risk.
    #  ask_human_enabled / ask_answer_integration — proven on Michelle (10 queries answered); fleet-wide
    #    means any agent may proactively ASK the operator (accepted).
    "foundational_self_requires_anchor", "emotion_concern_affect",
    "ask_human_enabled", "ask_answer_integration",
    # T123 lever B anti-fixation — GRADUATED default-on 2026-10-08: armed on 2 reference agents for
    # weeks; the T132 phantom-auth-wall harm is resolved (no auth: give-up topics since the 09-29 fix;
    # dead-ends now route to cap:*/missing:). Off is the 1187-goal/5-5-8-2 fixation. Deps on.
    "capability_giveup_enabled",
    # Bucket 2 Phase 3 competence axis — GRADUATED default-on 2026-10-08 IN LOCKSTEP with the host
    # OUTCOME_AXIS producer (nmem actuation.py/project_tools.py absent-env→on). Validated on a reference
    # agent for a week (777+691 samples off the axis, no split-brain). The lockstep guarantees a fresh
    # agent never gets this consumer without the producer (else suppressed legacy writers get no replacement).
    "competence_axis",
    # Reflection BELIEF-MOVING pair — GRADUATED default-on 2026-10-08 (see flag-graduation-map.md +
    # reflection-learning-arm memory): learning spine + its efficacy-gate safety complement, validated
    # end-to-end on 2 independent reference agents (Gemma + Qwen) — belief-moves bounded/mixed/diverse
    # (no echo-chamber), gate demonstrably drops repeat-offender steps while keeping the stepless warning.
    # HELD OFF still: consolidate/_mint (0 procedures minted = inert), probe_execute, autonomous_injection.
    "reflection_learning_enabled", "reflection_modulate_efficacy_gate_enabled",
    # 2.8 resolver-freshness: judge newest-resolvable-first + expire the stale tail (default-on starvation
    # fix — oldest-first left the resolver permanently days behind on a busy agent). Flag is for rollback.
    "reflection_resolve_fresh_first",
}


def test_default_on_booleans_stay_on(monkeypatch):
    """The default-ON flags are exactly these — a guard against accidental flips."""
    for name in list(SymSettings.model_fields):
        monkeypatch.delenv(PREFIX + name.upper(), raising=False)
    s = SymSettings()
    on = {n for n, f in SymSettings.model_fields.items() if f.annotation is bool and getattr(s, n) is True}
    assert on == _DEFAULT_ON


def test_representative_defaults(monkeypatch):
    for name in list(SymSettings.model_fields):
        monkeypatch.delenv(PREFIX + name.upper(), raising=False)
    monkeypatch.delenv(PREFIX + "TEMPERAMENT", raising=False)
    s = SymSettings()
    assert s.db_dsn is None and s.sensory_db_dsn is None
    assert s.vllm_model == "" and s.embed_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert s.drives_enabled is True and s.goals_enabled is True  # v1.0.0 wild-test release defaults
    assert s.drives_wake_mode == "timer"
    assert s.prediction_min_confidence_to_store == pytest.approx(0.3)
    assert s.prediction_deadline_factor == pytest.approx(2.0)
    assert s.extract_max_parallel == 8 and s.extract_max_tokens == 2048
    assert s.recall_agent_id == "default"
    assert s.recipient_interests == []
    assert s.vllm_backends == []


# ── renames resolve to canonical env, killed alias is dead ───

def test_renamed_env_vars_resolve(monkeypatch):
    # a spread of the 25 renamed flags — env now uses the canonical *_ENABLED / full name
    cases = {
        "NMEM_SYM_TRACE_PERSIST_ENABLED": ("trace_persist_enabled", "0", False),
        "NMEM_SYM_SENSORY_CONTEXT_ENABLED": ("sensory_context_enabled", "1", True),
        "NMEM_SYM_UTILITY_PLASTICITY_ENABLED": ("utility_plasticity_enabled", "1", True),
        "NMEM_SYM_PREDICTION_NOVELTY_GATE_ENABLED": ("prediction_novelty_gate_enabled", "0", False),
        "NMEM_SYM_CURIOSITY_CONCERN_MIN_COMPOSITE": ("curiosity_concern_min_composite", "0.9", 0.9),
        "NMEM_SYM_CURIOSITY_CONCERN_SCALE": ("curiosity_concern_scale", "2.0", 2.0),
        "NMEM_SYM_TEMPORAL_BACKLOG_PRESSURE_PER_ENTRY": ("temporal_backlog_pressure_per_entry", "0.5", 0.5),
        "NMEM_SYM_GOAL_DECOMPOSITION_MIN_SIMILARITY": ("goal_decomposition_min_similarity", "0.7", 0.7),
        "NMEM_SYM_EMOTION_STATE_HISTORY_LIMIT": ("emotion_state_history_limit", "42", 42),
        "NMEM_SYM_SELF_MODEL_OBSERVATION_PROMOTION_COUNT": ("self_model_observation_promotion_count", "9", 9),
    }
    for env, (_field, raw, _exp) in cases.items():
        monkeypatch.setenv(env, raw)
    s = SymSettings()
    for _env, (field, _raw, exp) in cases.items():
        assert getattr(s, field) == exp, field


def test_killed_prediction_deadline_alias_is_ignored(monkeypatch):
    """The old NMEM_SYM_TEMPORAL_PREDICTION_DEADLINE_FACTOR fallback was removed;
    only the canonical name is honoured."""
    monkeypatch.delenv("NMEM_SYM_PREDICTION_DEADLINE_FACTOR", raising=False)
    monkeypatch.setenv("NMEM_SYM_TEMPORAL_PREDICTION_DEADLINE_FACTOR", "9.9")
    assert SymSettings().prediction_deadline_factor == pytest.approx(2.0)
    monkeypatch.setenv("NMEM_SYM_PREDICTION_DEADLINE_FACTOR", "3.5")
    assert SymSettings().prediction_deadline_factor == pytest.approx(3.5)


# ── temperament seeding ──────────────────────────────────────

def test_temperament_preset_seeds_axes(monkeypatch):
    for axis in config._TEMPERAMENT_AXES:
        monkeypatch.delenv(PREFIX + axis.upper(), raising=False)
    monkeypatch.setenv("NMEM_SYM_TEMPERAMENT", "detached")
    s = SymSettings()
    assert s.conscientiousness == pytest.approx(0.2)
    assert s.self_care_floor == pytest.approx(0.7)


def test_temperament_axis_env_overrides_preset(monkeypatch):
    monkeypatch.setenv("NMEM_SYM_TEMPERAMENT", "detached")
    monkeypatch.setenv("NMEM_SYM_CONSCIENTIOUSNESS", "0.55")
    s = SymSettings()
    assert s.conscientiousness == pytest.approx(0.55)   # env wins
    assert s.self_care_floor == pytest.approx(0.7)       # unset axis still from preset


def test_default_temperament_is_conscientious(monkeypatch):
    monkeypatch.delenv("NMEM_SYM_TEMPERAMENT", raising=False)
    for axis in config._TEMPERAMENT_AXES:
        monkeypatch.delenv(PREFIX + axis.upper(), raising=False)
    s = SymSettings()
    assert s.temperament == "conscientious"
    assert s.conscientiousness == pytest.approx(0.8)


# ── dynamic / list env coercion ──────────────────────────────

def test_vllm_indexed_discovery(monkeypatch):
    monkeypatch.setenv("NMEM_SYM_VLLM_0", "http://a")
    monkeypatch.setenv("NMEM_SYM_VLLM_1", "http://b")
    assert SymSettings().vllm_backends == ["http://a", "http://b"]


def test_recipient_interests_comma_split(monkeypatch):
    monkeypatch.setenv("NMEM_SYM_RECIPIENT_INTERESTS", "ai, bugs ,  , code ")
    assert SymSettings().recipient_interests == ["ai", "bugs", "code"]


def test_bool_coercion_accepts_words(monkeypatch):
    monkeypatch.setenv("NMEM_SYM_DRIVES_ENABLED", "true")
    assert SymSettings().drives_enabled is True
    monkeypatch.setenv("NMEM_SYM_DRIVES_ENABLED", "0")
    assert SymSettings().drives_enabled is False
