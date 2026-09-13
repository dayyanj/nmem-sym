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
    if anno is bool:
        raw, expected = "1", True
    elif anno is int:
        raw, expected = "7", 7
    elif anno is float:
        raw, expected = "0.123", 0.123
    else:
        raw = expected = None  # str / list / optional — covered elsewhere
    if raw is None:
        pytest.skip("non-scalar field covered by dedicated tests")
    monkeypatch.setenv(PREFIX + name.upper(), raw)
    assert getattr(SymSettings(), name) == expected


# ── default parity ───────────────────────────────────────────

_DEFAULT_ON = {
    "analogy_reject_alias_pairs", "cluster_on_full_cycle", "dreamstate_on_nightly",
    "emit_curiosity_for_hypotheses", "emotion_regulation_learning", "extract_on_ltm_saved",
    "extraction_bias_causal", "extraction_require_mechanism", "hypotheses_enabled",
    "hypothesis_abductive_enabled", "hypothesis_analogical_completion_enabled",
    "hypothesis_auto_ground", "hypothesis_competition_enabled", "hypothesis_exception_enabled",
    "hypothesis_journal_dual_write", "hypothesis_mechanistic_enabled", "prediction_adaptive_depth",
    "prediction_confounder_detection", "prediction_dreamstate_enabled",
    "prediction_novelty_gate_enabled", "retention_enabled", "search_augmentation",
    "self_model_concept_clusters", "trace_persist_enabled",
    # §6.0 drive-homeostasis: pure-observability rich signals, intentionally default ON.
    "interoception_rich_signals",
    # Relational/ecological self — GRADUATED default-on 2026-09-12 (validated on michelle;
    # the novelty-quota actuator makes 'active' safe by construction, and a new agent is
    # inert until it accrues grounded relationships). relational_surfacing_mode='active' is
    # a str, not a bool, so it isn't in this set.
    "relational_self_enabled", "relational_surfacing_enabled",
    # Relational decay/expiry — default-on maintenance so beliefs reflect the current world.
    "relational_decay_enabled",
    # Drive-homeostasis — GRADUATED default-on 2026-09-12 (both validated live on michelle):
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
    # live forced-weak-capability trial on michelle. DORMANT unless self_capability_enabled feeds
    # self_capability_stats AND a capability is weak; the remedy action arm additionally needs
    # postmortem_remedy_goals (else improve_capability → 'disabled', backoff-bounded). Safe default.
    "drives_contract_competence",
    # Drive-homeostasis Phase-2 balance — §7.3b situational-maturity schedule: GRADUATED default-on.
    # Modulates the per-drive arbitration setpoints by developmental stage (graph size × cumulative
    # genuine discharges) + per-drive discharge success; clamped in-band (never uncaps). It REQUIRES
    # honest discharge (the validator coerces it on — see drives_honest_discharge below), so both
    # flags are default-on together.
    "drives_maturity_schedule",
    # Coerced on by the maturity-schedule validator (its discharge-success signal is outcome-gated);
    # default-on follows from drives_maturity_schedule being default-on.
    "drives_honest_discharge",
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
    assert s.drives_enabled is False and s.goals_enabled is False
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
