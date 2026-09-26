"""Phase-0 step 1 — the DriveSpec registry (Stage A) equivalence + import-preservation guard.

These tests are the byte-identity gate for the registry refactor. In Stage A the registry only
*rebuilds the simple shared maps* from its specs; here we assert each rebuilt map deep-equals
today's hand-written literal, and that the declared per-drive `DriveParams` match the live
`DriveAccumulator`. When Stage B (step 5) flips the maps to be *generated* from the registry,
these same assertions are the guard that the flip changed nothing.

Import-preservation: Phase-1 and other code import a fixed set of symbols from `drives`/`relief`;
the registry refactor must keep every one resolvable from its ORIGINAL module.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym import drive_registry as reg
from nmem_sym import drives, relief
from nmem_sym.drives import DriveAccumulator, DriveParams


# ── Independent frozen snapshot of today's literals (pre-refactor) ────────────
# These are hardcoded on purpose so the equivalence assertions never go CIRCULAR (codex): in
# Stage B the live `drives.*` / `relief.*` maps become registry-DERIVED, so comparing the
# registry build against the live module would compare it against itself. We compare BOTH the
# registry build AND the live module against this independent expectation.

EXPECTED_DRIVE_ACTIONS = {
    "coherence": "dreamstate", "novelty": "explore", "uncertainty": "verify",
    "competence": "extract", "integration": "ground_sensory",
    "communication": "communicate", "social": "socialize", "recall": "recall", "guilt": "reckon",
    "maintain": "restore_capability",
}
EXPECTED_DRIVE_DEFAULT_RELIEF = {
    "coherence": "reconcile", "novelty": "explore", "uncertainty": "verify",
    "competence": "extract", "integration": "ground_sensory",
    "communication": "communicate", "social": "socialize", "recall": "recall", "guilt": "reckon",
    "maintain": "restore_capability",
}
EXPECTED_PASSIVE_PRESSURES = {
    "novelty": 0.002, "coherence": 0.001, "uncertainty": 0.001,
    "integration": 0.0005, "competence": 0.0005, "communication": 0.001, "social": 0.004,
}
EXPECTED_HOST_ACTUATED = frozenset({"ground_sensory", "communicate", "socialize"})
EXPECTED_CONCERN_KIND_RELIEF = {
    "hypothesis": "reconcile", "edge_pair": "reconcile", "prediction": "verify",
    "speculation": "verify",  # Phase-1 Uncertainty: reservoir → targeted verify
    "capability": "extract", "region": "explore", "link": "ground_sensory",
    "sensory_cluster": "ground_sensory", "recall_query": "recall",
    "curiosity_signal": "explore", "papered_over": "reckon",
    "relational_thread": "socialize",  # companion C2: due open-thread → relate
    "actuator_availability": "restore_capability",  # A8 maintain: a needed actuator went dark
}
# (threshold, decay_rate, satisfaction, cooldown, max_pressure)
EXPECTED_PARAMS = {
    "coherence": (0.8, 0.003, 0.5, 60, 3.0), "novelty": (0.7, 0.004, 0.4, 45, 3.0),
    "uncertainty": (0.9, 0.003, 0.5, 90, 3.0), "competence": (1.0, 0.002, 0.4, 60, 3.0),
    "integration": (0.8, 0.002, 0.5, 120, 3.0), "communication": (0.8, 0.002, 0.4, 30, 3.0),
    "social": (0.8, 0.002, 0.4, 120, 3.0),
    "recall": (0.9, 0.004, 0.3, 60, 3.0), "guilt": (0.6, 0.0002, 0.5, 90, 3.0),
    "maintain": (0.8, 0.002, 0.4, 300, 3.0),
}


# ── Rebuilt-map equivalence (Stage A) — registry build AND live module == frozen ─

def test_build_drive_actions_matches_frozen():
    assert reg.build_drive_actions() == EXPECTED_DRIVE_ACTIONS
    assert drives.DRIVE_ACTIONS == EXPECTED_DRIVE_ACTIONS


def test_build_drive_default_relief_matches_frozen():
    assert reg.build_drive_default_relief() == EXPECTED_DRIVE_DEFAULT_RELIEF
    assert relief.DRIVE_DEFAULT_RELIEF == EXPECTED_DRIVE_DEFAULT_RELIEF


def test_build_passive_pressures_matches_frozen():
    assert reg.build_passive_pressures() == EXPECTED_PASSIVE_PRESSURES
    assert drives.PASSIVE_PRESSURES == EXPECTED_PASSIVE_PRESSURES


def test_build_host_actuated_actions_matches_frozen():
    assert reg.build_host_actuated_actions() == EXPECTED_HOST_ACTUATED
    assert drives.HOST_ACTUATED_ACTIONS == EXPECTED_HOST_ACTUATED


def test_build_concern_kind_relief_matches_frozen():
    assert reg.build_concern_kind_relief() == EXPECTED_CONCERN_KIND_RELIEF
    assert relief.CONCERN_KIND_RELIEF == EXPECTED_CONCERN_KIND_RELIEF


# ── Declared params match the live accumulator (single-source cross-check) ────

@pytest.fixture
def all_drives_acc(monkeypatch):
    """A DriveAccumulator with every optional drive constructed, to cross-check all 8 specs.

    Set on the live settings object post-validation (bypassing the coercion chain is fine here —
    we only need the drives constructed with their params; the guilt ferment-liveness check lives
    inside the concerns-enabled block, which we leave off)."""
    monkeypatch.setattr(sym_config.settings, "communication_drive_enabled", True)
    monkeypatch.setattr(sym_config.settings, "recall_drive_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_affective_integrity", True)
    monkeypatch.setattr(sym_config.settings, "companion_mode", True)
    monkeypatch.setattr(sym_config.settings, "maintain_drive_enabled", True)
    # The cap-formula cross-check tests the BASE setpoint gate, which the §7.3b maturity schedule
    # (default-ON in production) modulates on top of; pin it OFF here so `_arbitration_cap` equals the
    # fixed setpoint the independent oracle reproduces. Maturity's dynamic caps are tested separately
    # in tests/test_drive_maturity.py.
    monkeypatch.setattr(sym_config.settings, "drives_maturity_schedule", False)
    return DriveAccumulator()


ALWAYS_ON = {"coherence", "novelty", "uncertainty", "competence", "integration"}


def test_every_registered_drive_is_constructed(all_drives_acc):
    assert set(reg.DRIVE_REGISTRY) == set(all_drives_acc.drives)


def test_default_construction_is_exactly_the_always_on_drives(monkeypatch):
    """With every optional flag OFF, exactly the un-gated drives are built — proving each declared
    `optional_flag` actually gates construction (a wrong flag would let a drive slip in/out)."""
    for flag in ("communication_drive_enabled", "recall_drive_enabled",
                 "drives_affective_integrity", "companion_mode", "maintain_drive_enabled"):
        monkeypatch.setattr(sym_config.settings, flag, False)
    acc = DriveAccumulator()
    assert set(acc.drives) == ALWAYS_ON
    # and every un-gated registry spec has no optional_flag; every gated one names a real flag
    for name, spec in reg.DRIVE_REGISTRY.items():
        if name in ALWAYS_ON:
            assert spec.optional_flag is None, name
        else:
            assert spec.optional_flag and hasattr(sym_config.settings, spec.optional_flag), name


@pytest.mark.parametrize("flag,drive", [
    ("communication_drive_enabled", "communication"),
    ("recall_drive_enabled", "recall"),
    ("drives_affective_integrity", "guilt"),
    ("companion_mode", "social"),
    ("maintain_drive_enabled", "maintain"),
])
def test_optional_flag_gates_exactly_its_drive(monkeypatch, flag, drive):
    """Toggling ONE optional flag adds EXACTLY its one drive (codex): detects a mis-assigned
    optional_flag that a construct-everything fixture would miss."""
    for f in ("communication_drive_enabled", "recall_drive_enabled",
              "drives_affective_integrity", "companion_mode", "maintain_drive_enabled"):
        monkeypatch.setattr(sym_config.settings, f, False)
    monkeypatch.setattr(sym_config.settings, flag, True)
    acc = DriveAccumulator()
    assert set(acc.drives) == ALWAYS_ON | {drive}
    assert reg.DRIVE_REGISTRY[drive].optional_flag == flag


def test_declared_params_match_live_drives(all_drives_acc):
    """WEAKENED BY DESIGN once DriveAccumulator started constructing FROM the registry: the
    accumulator now builds its params from `spec.params_kwargs`, so this is close to a tautology.
    It is kept because it still catches a constructor that TRANSFORMS a spec's params on the way in
    (a coercion, a clamp, a stale override path) rather than passing them through.

    The load-bearing guard against a wrong VALUE is
    `test_declared_params_match_frozen_including_max_pressure`, which compares the specs against
    EXPECTED_PARAMS — an INDEPENDENT frozen oracle that is not derived from the registry."""
    for name, spec in reg.DRIVE_REGISTRY.items():
        assert DriveParams(**spec.params_kwargs) == all_drives_acc.drives[name].params, name


def test_declared_params_match_frozen_including_max_pressure():
    """Cross-check the specs against the INDEPENDENT frozen values (incl. max_pressure=3.0), so a
    typo can't hide behind a matching-but-also-wrong live drive (codex)."""
    for name, (thr, decay, sat, cd, maxp) in EXPECTED_PARAMS.items():
        p = DriveParams(**reg.DRIVE_REGISTRY[name].params_kwargs)
        assert (p.threshold, p.decay_rate, p.satisfaction, p.cooldown, p.max_pressure) == (
            thr, decay, sat, cd, maxp), name


def test_declared_passive_rate_matches_live_drives(all_drives_acc):
    for name, spec in reg.DRIVE_REGISTRY.items():
        assert all_drives_acc.drives[name].passive_rate == pytest.approx(spec.passive_rate), name


# ── Setpoint resolution: the capped drives cap live from config; all others stay uncapped ──

# Drives that carry an arbitration setpoint (§7.3a). novelty: Phase-0 (flag-gated).
# communication + integration: Phase-1 Law-3 host-actuated open-loop caps. coherence + uncertainty +
# competence: Phase-1 flood caps (contradiction / speculation-backlog / capability). See
# drives-feed-discharge-map.md §5. A per-drive session appends its drive here; every drive NOT
# listed must resolve to None.
CAPPED_DRIVES = {"novelty", "communication", "coherence", "integration", "uncertainty",
                 "competence", "social", "maintain"}


def test_setpoint_only_capped_drives_have_a_setpoint(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "novelty_concern_cap", True)
    monkeypatch.setattr(sym_config.settings, "approach_novelty_setpoint", 1.2)
    monkeypatch.setattr(sym_config.settings, "communication_setpoint", 0.9)
    monkeypatch.setattr(sym_config.settings, "coherence_setpoint", 1.5)
    monkeypatch.setattr(sym_config.settings, "integration_setpoint", 0.85)
    monkeypatch.setattr(sym_config.settings, "uncertainty_setpoint", 1.5)
    monkeypatch.setattr(sym_config.settings, "competence_setpoint", 2.0)
    monkeypatch.setattr(sym_config.settings, "social_setpoint", 0.9)
    monkeypatch.setattr(sym_config.settings, "maintain_setpoint", 1.5)
    assert reg.setpoint_for("novelty") == pytest.approx(1.2)
    assert reg.setpoint_for("communication") == pytest.approx(0.9)
    assert reg.setpoint_for("coherence") == pytest.approx(1.5)
    assert reg.setpoint_for("integration") == pytest.approx(0.85)
    assert reg.setpoint_for("uncertainty") == pytest.approx(1.5)
    assert reg.setpoint_for("competence") == pytest.approx(2.0)
    assert reg.setpoint_for("social") == pytest.approx(0.9)
    for name in reg.DRIVE_REGISTRY:
        if name not in CAPPED_DRIVES:
            assert reg.setpoint_for(name) is None, name


def test_novelty_setpoint_is_live_not_frozen(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "novelty_concern_cap", False)
    assert reg.setpoint_for("novelty") is None            # no cap when the flag is off
    monkeypatch.setattr(sym_config.settings, "novelty_concern_cap", True)
    monkeypatch.setattr(sym_config.settings, "approach_novelty_setpoint", 2.5)
    assert reg.setpoint_for("novelty") == pytest.approx(2.5)   # reads config live, per call


# ── Import preservation: every consumed symbol resolves from its original module ─

def test_drives_exports_preserved():
    for sym in ("EVENT_PRESSURE_MAP", "EVENT_CONCERN_MAP", "EVENT_CONCERN_RESOLVE",
                "PASSIVE_PRESSURES", "DRIVE_ACTIONS", "HOST_ACTUATED_ACTIONS",
                "DAMPABLE_EVENTS", "DAMPED_DRIVE", "ConcernSpec", "DriveParams",
                "Drive", "DriveAccumulator", "Intent"):
        assert hasattr(drives, sym), f"drives.{sym} must stay importable"


def test_relief_exports_preserved():
    for sym in ("CONCERN_KIND_RELIEF", "DRIVE_DEFAULT_RELIEF", "RELIEF_ACTIONS",
                "select_relief_action"):
        assert hasattr(relief, sym), f"relief.{sym} must stay importable"


# ── Step 3: _arbitration_cap generalization matches the expected per-drive formula ──

def _expected_arbitration_cap(name, drive):
    """The expected `_arbitration_cap` value, reimplemented independently as the reference: each
    capped drive's live setpoint subject to the `threshold < sp < max_pressure` sanity gate, else
    max_pressure. novelty (Phase-0, flag-gated) + communication + integration + social (Law-3
    host-actuated) + coherence + uncertainty + competence (Phase-1, §5) + maintain (A8, the
    many-actuators-at-once flood); all others uncapped."""
    sp = None
    if name == "novelty" and sym_config.settings.novelty_concern_cap:
        sp = sym_config.settings.approach_novelty_setpoint
    elif name == "communication":
        sp = sym_config.settings.communication_setpoint
    elif name == "coherence":
        sp = sym_config.settings.coherence_setpoint
    elif name == "integration":
        sp = sym_config.settings.integration_setpoint
    elif name == "uncertainty":
        sp = sym_config.settings.uncertainty_setpoint
    elif name == "competence":
        sp = sym_config.settings.competence_setpoint
    elif name == "social":
        sp = sym_config.settings.social_setpoint
    elif name == "maintain":
        sp = sym_config.settings.maintain_setpoint
    if sp is not None and drive.params.threshold < sp < drive.params.max_pressure:
        return sp
    return drive.params.max_pressure


@pytest.mark.parametrize("cap_on", [True, False])
def test_arbitration_cap_matches_expected_formula_for_every_drive(monkeypatch, cap_on, all_drives_acc):
    monkeypatch.setattr(sym_config.settings, "novelty_concern_cap", cap_on)
    acc = all_drives_acc
    for name, drive in acc.drives.items():
        assert acc._arbitration_cap(name, drive) == _expected_arbitration_cap(name, drive), (name, cap_on)


@pytest.mark.parametrize("setpoint", [0.5, 0.7, 1.2, 3.0, 5.0])
def test_arbitration_cap_matches_old_formula_across_degenerate_setpoints(monkeypatch, setpoint):
    """Sweep the novelty setpoint through degenerate values (<= threshold 0.7, in-band, >=
    max_pressure 3.0): the new registry-driven cap must equal the old formula everywhere — the
    sanity gate `threshold < sp < max_pressure` still bites identically."""
    monkeypatch.setattr(sym_config.settings, "novelty_concern_cap", True)
    monkeypatch.setattr(sym_config.settings, "approach_novelty_setpoint", setpoint)
    monkeypatch.setattr(sym_config.settings, "drives_maturity_schedule", False)  # test the base gate
    acc = DriveAccumulator()
    nov = acc.drives["novelty"]
    assert acc._arbitration_cap("novelty", nov) == _expected_arbitration_cap("novelty", nov)


def test_kind_relief_covers_every_mapped_kind():
    """Sanity: the union of per-drive kind_relief is exactly the global routing table (no kind
    silently dropped or invented)."""
    assert set(reg.build_concern_kind_relief()) == set(relief.CONCERN_KIND_RELIEF)


# ── Step 6: BackoffPolicy handles name the existing drive_backoff config ──────

def test_only_ledger_backoff_drives_declare_backoff_policy():
    # A BackoffPolicy names a drive's contract over the shared drive_backoff LEDGER. social is NOT in
    # this set: its §4c graceful backoff is a time-based cadence multiplier (C3b), not a ledger
    # contract, so declaring a BackoffPolicy would falsely advertise a mechanism it doesn't use.
    have = {n for n, s in reg.DRIVE_REGISTRY.items() if s.backoff is not None}
    assert have == {"recall", "competence", "uncertainty"}


@pytest.mark.parametrize("drive,action,base,cap,flag", [
    ("recall", "recall", "recall_backoff_base_seconds", "recall_backoff_cap_seconds",
     "drives_contract_recall"),
    ("competence", "improve_capability", "competence_backoff_base_seconds",
     "competence_backoff_cap_seconds", "drives_contract_competence"),
    ("uncertainty", "verify", "uncertainty_backoff_base_seconds",
     "uncertainty_backoff_cap_seconds", "drives_contract_uncertainty"),
])
def test_backoff_policy_names_real_config_and_resolves(drive, action, base, cap, flag):
    bp = reg.DRIVE_REGISTRY[drive].backoff
    assert bp.action == action
    # assert the SETTING NAMES (not just current values — two settings could share a value today
    # and diverge later, codex), and that the policy resolves them to the live config values
    assert (bp.base_seconds_setting, bp.cap_seconds_setting, bp.flag) == (base, cap, flag)
    assert bp.base_seconds() == getattr(sym_config.settings, base)
    assert bp.cap_seconds() == getattr(sym_config.settings, cap)
    assert bp.enabled() == bool(getattr(sym_config.settings, flag))


# ── Step 5 (Stage B): the GENERATED event maps match an INDEPENDENT frozen oracle ──
# Flattened / field-wise so the comparison is neither circular (not vs the registry) nor
# class-identity-dependent (ConcernSpec is now the registry class) nor order-sensitive (no event
# feeds the same drive twice → within-event order is runtime-irrelevant). Asserted against BOTH the
# generated build_* output AND the live drives.py maps (which now consume the generators).

EXPECTED_EPM_TRIPLES = {
    ('activation.complete', 'competence', -0.03), ('analogy.found', 'coherence', -0.05),
    ('analogy.found', 'novelty', -0.1), ('bridge.curiosity', 'novelty', -0.05),
    ('bridge.curiosity', 'uncertainty', 0.03), ('bridge.grounding_confirmed', 'uncertainty', -0.05),
    ('bridge.grounding_revoked', 'integration', 0.1), ('bridge.grounding_revoked', 'uncertainty', 0.08),
    ('bridge.sensory_grounded', 'integration', -0.15), ('bridge.sensory_grounded', 'uncertainty', -0.05),
    ('communication.failure', 'communication', 0.1), ('communication.failure', 'competence', 0.1),
    ('communication.success', 'communication', -0.3), ('consolidation.promoted', 'coherence', -0.02),
    ('consolidation.promoted', 'novelty', -0.01), ('dreamstate.complete', 'coherence', -0.4),
    ('dreamstate.complete', 'novelty', -0.2), ('dreamstate.complete', 'uncertainty', -0.15),
    ('dreamstate.hypothesis', 'uncertainty', 0.08), ('extraction.triple', 'coherence', 0.02),
    ('extraction.triple', 'novelty', -0.05), ('goal.abandoned', 'uncertainty', -0.05),
    ('goal.achieved', 'coherence', -0.1), ('goal.achieved', 'competence', -0.2),
    ('goal.created', 'uncertainty', -0.05), ('goal.impasse', 'competence', 0.15),
    ('goal.impasse', 'novelty', 0.1), ('grounding.new', 'communication', 0.05),
    ('hypothesis.confirmed', 'coherence', -0.05), ('hypothesis.confirmed', 'competence', -0.1),
    ('hypothesis.confirmed', 'uncertainty', -0.15), ('hypothesis.disputed', 'coherence', 0.15),
    ('hypothesis.disputed', 'novelty', -0.05), ('hypothesis.disputed', 'uncertainty', 0.1),
    ('journal.added', 'novelty', -0.02), ('ltm.saved', 'competence', -0.01),
    ('ltm.saved', 'novelty', -0.03), ('plasticity.hebbian', 'coherence', -0.01),
    ('plasticity.hebbian', 'novelty', -0.03), ('plasticity.ltd', 'coherence', 0.01),
    ('plasticity.ltp', 'coherence', -0.02), ('procedure.applied', 'competence', -0.1),
    ('procedure.compiled', 'coherence', -0.05), ('procedure.compiled', 'competence', -0.15),
    ('procedure.coverage_gap', 'competence', 0.1), ('procedure.coverage_gap', 'novelty', 0.15),
    ('procedure.failed', 'competence', 0.1), ('procedure.failed', 'uncertainty', 0.05),
    ('procedure.myelinated', 'competence', -0.2), ('recognition.known_object', 'communication', 0.1),
    ('schema.gap_found', 'coherence', 0.03), ('schema.gap_found', 'uncertainty', 0.05),
    ('schema.promoted', 'coherence', -0.1), ('schema.promoted', 'novelty', -0.05),
    ('self_model.capability_degraded', 'coherence', 0.1),
    ('self_model.capability_degraded', 'competence', 0.15),
    ('self_model.capability_discovered', 'competence', -0.1),
    ('self_model.coverage_gap', 'novelty', 0.1),
    ('self_model.limitation_discovered', 'competence', 0.2),
    ('sensory.grounded', 'integration', -0.1), ('sensory.observation', 'novelty', -0.01),
    ('sensory.promoted', 'integration', 0.02), ('temporal.knowledge_stale', 'coherence', 0.1),
    ('temporal.knowledge_stale', 'novelty', 0.05), ('temporal.prediction_overdue', 'coherence', 0.05),
    ('temporal.prediction_overdue', 'uncertainty', 0.15),
    ('temporal.processing_backlog', 'competence', 0.1), ('temporal.silence', 'novelty', 0.2),
    ('temporal.silence', 'uncertainty', 0.1), ('temporal.silence_ended', 'novelty', -0.1),
}
EXPECTED_ECM = {   # event: (drive, kind, amount, ref_keys, label_keys)
    'bridge.grounding_revoked': ('integration', 'link', 0.1, ('cluster_id',), ()),
    'extraction.contradiction': ('coherence', 'edge_pair', 0.15, ('existing_edge_id',),
                                 ('subject_label', 'object_label')),
    'hypothesis.disputed': ('coherence', 'hypothesis', 0.15, ('hypothesis_id',), ('description',)),
    'procedure.coverage_gap': ('novelty', 'region', 0.15, ('region',), ('region',)),
    # Phase-1 Competence D7 cleanup: self_model.limitation_discovered / capability_degraded no
    # longer declare a `capability` concern here — they could never mint (emitter sends a
    # `capabilities` LIST + `count`, not the scalar `capability` ref-key), and the verified concern
    # intake is the envelope-free §6.4 projection. Their diffuse EPM deltas remain (above).
    'self_model.coverage_gap': ('novelty', 'region', 0.1, ('region',), ('region',)),
    'sensory.promoted': ('integration', 'sensory_cluster', 0.02, ('cluster_id',), ()),
    # T080: knowledge_stale now mints an object-bound novelty region concern keyed on the stale
    # node_type (→ explore actuator re-activates the stalest nodes of that type).
    'temporal.knowledge_stale': ('novelty', 'region', 0.1, ('node_type',), ('node_type',)),
    'temporal.prediction_overdue': ('uncertainty', 'prediction', 0.15, ('prediction_id',), ()),
    'temporal.speculation_backlog': ('uncertainty', 'speculation', 0.15,
                                     ('hypothesis_id',), ('description',)),
}
EXPECTED_ECR = {
    'bridge.grounding_confirmed': ('integration', 'link', ('cluster_id',)),
    'hypothesis.confirmed': ('coherence', 'hypothesis', ('hypothesis_id',)),
    'sensory.grounded': ('integration', 'sensory_cluster', ('cluster_id',)),
}
EXPECTED_DAMPABLE = {'hypothesis.disputed', 'extraction.contradiction'}


def _epm_triples(m):
    return {(e, d, round(v, 6)) for e, adjs in m.items() for d, v in adjs}


def _ecm_fields(m):
    return {e: (s.drive, s.target_kind, s.amount, s.ref_keys, s.label_keys) for e, s in m.items()}


@pytest.mark.parametrize("m", ["generated", "live"], ids=["generated", "live_module"])
def test_event_pressure_map_matches_frozen_oracle(m):
    src = reg.build_event_pressure_map() if m == "generated" else drives.EVENT_PRESSURE_MAP
    assert _epm_triples(src) == EXPECTED_EPM_TRIPLES


@pytest.mark.parametrize("m", ["generated", "live"], ids=["generated", "live_module"])
def test_event_concern_map_matches_frozen_oracle(m):
    src = reg.build_event_concern_map() if m == "generated" else drives.EVENT_CONCERN_MAP
    assert _ecm_fields(src) == EXPECTED_ECM


@pytest.mark.parametrize("m", ["generated", "live"], ids=["generated", "live_module"])
def test_event_concern_resolve_matches_frozen_oracle(m):
    src = reg.build_event_concern_resolve() if m == "generated" else drives.EVENT_CONCERN_RESOLVE
    assert src == EXPECTED_ECR


@pytest.mark.parametrize("m", ["generated", "live"], ids=["generated", "live_module"])
def test_dampable_events_matches_frozen_oracle(m):
    src = reg.build_dampable_events() if m == "generated" else drives.DAMPABLE_EVENTS
    assert set(src) == EXPECTED_DAMPABLE
