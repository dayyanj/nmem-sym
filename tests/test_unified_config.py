"""
Acceptance tests for the 0.5.5 unified config (tiered).

Covers the items in docs/0.5.5-implementation-plan.md:

  A: BridgeConfig gains typed Tier-2 fields (defaults None) and a
     Tier-3 `overrides` dict.
  B: _apply_config_overrides writes non-None values into the
     module-level config at bridge init.
  C: bridge.effective_config() returns what actually took effect.
  D: tests stop needing monkeypatch.setenv — this file demonstrates.

No real DB or LLM required.
"""
import importlib
from unittest.mock import MagicMock

import pytest

from nmem_sym import config
from nmem_sym.bridge import (
    BridgeConfig,
    SymbolBridge,
    _apply_config_overrides,
    _BRIDGE_CONFIG_FIELD_MAP,
)


def _reset_config_module():
    """Reload nmem_sym.config so previous tests' overrides don't leak."""
    importlib.reload(config)


@pytest.fixture(autouse=True)
def isolate_config_module():
    """Each test starts with a freshly-reloaded config module so the
    single-bridge-per-process caveat doesn't make tests order-dependent."""
    _reset_config_module()
    yield
    _reset_config_module()


# ──────────────────────────────────────────────────────────────
# Item A — BridgeConfig shape
# ──────────────────────────────────────────────────────────────


class TestBridgeConfigShape:

    def test_existing_tier_1_fields_unchanged(self):
        """Drivers that constructed BridgeConfig with the original 8
        positional or keyword fields must keep working."""
        bc = BridgeConfig(
            extract_on_ltm_saved=True,
            cluster_on_full_cycle=True,
            dreamstate_on_nightly=True,
            emit_curiosity_for_hypotheses=True,
            curiosity_min_confidence=0.5,
            search_augmentation=True,
            search_max_symbols=10,
            search_min_activation=0.2,
        )
        assert bc.extract_on_ltm_saved is True
        assert bc.search_max_symbols == 10

    def test_tier_2_typed_fields_default_none(self):
        """Tier-2 fields default to None so the bridge knows to inherit
        the env-var-driven default."""
        bc = BridgeConfig()
        assert bc.drives_enabled is None
        assert bc.emotion_enabled is None
        assert bc.schemas_enabled is None
        assert bc.hypothesis_min_hops is None
        assert bc.prediction_grounding_similarity is None

    def test_overrides_dict_defaults_empty(self):
        bc = BridgeConfig()
        assert bc.overrides == {}

    def test_field_map_covers_all_typed_tier_2_fields(self):
        """Belt-and-braces: every typed Tier-2 field must appear in
        _BRIDGE_CONFIG_FIELD_MAP so apply_overrides knows which config
        attribute to write. A new typed field without a map entry would
        silently fail to apply."""
        bc = BridgeConfig()
        # Tier-1 (bridge behaviour) fields aren't None-defaulted; Tier-2
        # fields are. The map should cover every None-defaulted bool/int/
        # float field.
        from dataclasses import fields
        for f in fields(bc):
            if f.name in ("overrides",):
                continue
            if f.default is None:
                # This is a Tier-2 field — must be mapped
                assert f.name in _BRIDGE_CONFIG_FIELD_MAP, (
                    f"BridgeConfig.{f.name} has no entry in "
                    f"_BRIDGE_CONFIG_FIELD_MAP — apply_overrides won't "
                    f"propagate it to nmem_sym.config"
                )


# ──────────────────────────────────────────────────────────────
# Item B — _apply_config_overrides behaviour
# ──────────────────────────────────────────────────────────────


class TestApplyConfigOverrides:

    def test_empty_bridge_config_makes_no_changes(self):
        original_drives = config.settings.drives_enabled
        applied = _apply_config_overrides(config, BridgeConfig())
        assert applied == {}
        assert config.settings.drives_enabled == original_drives

    def test_tier_2_typed_field_overrides_module_value(self):
        # v1.0.0 defaults DRIVES_ENABLED to True (no env set in this test). Setting
        # drives_enabled=False via BridgeConfig should flip the module-level value to False —
        # exercises the same tier-2 typed-field override mechanism, opposite polarity.
        assert config.settings.drives_enabled is True  # baseline (v1.0.0 default-on)
        applied = _apply_config_overrides(
            config, BridgeConfig(drives_enabled=False),
        )
        assert config.settings.drives_enabled is False
        assert applied == {"drives_enabled": False}

    def test_multiple_tier_2_fields_apply_independently(self):
        applied = _apply_config_overrides(
            config,
            BridgeConfig(
                drives_enabled=True,
                schemas_enabled=True,
                hypothesis_min_hops=5,
                prediction_grounding_similarity=0.75,
            ),
        )
        assert config.settings.drives_enabled is True
        assert config.settings.schemas_enabled is True
        assert config.settings.hypothesis_min_hops == 5
        assert config.settings.prediction_grounding_similarity == 0.75
        # And the applied dict reflects all four (canonical lowercase field names)
        assert set(applied.keys()) == {
            "drives_enabled", "schemas_enabled",
            "hypothesis_min_hops", "prediction_grounding_similarity",
        }

    def test_overrides_dict_writes_arbitrary_attributes(self):
        # Override keys are canonical lowercase settings field names.
        applied = _apply_config_overrides(
            config,
            BridgeConfig(overrides={"emotion_inertia": 0.5}),
        )
        assert config.settings.emotion_inertia == 0.5
        assert applied == {"emotion_inertia": 0.5}

    def test_overrides_dict_applies_after_typed_fields(self):
        """When both Tier-2 typed and Tier-3 overrides set the same
        attribute, the dict wins. Lets drivers override a typed value
        intentionally via the dict (corner case but well-defined)."""
        applied = _apply_config_overrides(
            config,
            BridgeConfig(
                drives_enabled=True,
                overrides={"drives_enabled": False},
            ),
        )
        assert config.settings.drives_enabled is False
        # The applied dict has the final value
        assert applied["drives_enabled"] is False

    def test_unknown_override_key_is_ignored(self):
        """An override key that isn't a known settings field is ignored
        (the settings model rejects undeclared attributes) and a warning
        is logged so typos surface. This tightened from the pre-alignment
        "apply anyway" behaviour now that config is a typed model."""
        applied = _apply_config_overrides(
            config,
            BridgeConfig(overrides={"some_future_flag": "value"}),
        )
        assert not hasattr(config.settings, "some_future_flag")
        assert applied == {}


# ──────────────────────────────────────────────────────────────
# Item C — bridge.effective_config()
# ──────────────────────────────────────────────────────────────


class TestEffectiveConfig:

    def test_effective_config_returns_applied_overrides(self):
        graph = MagicMock()
        bridge = SymbolBridge(
            graph,
            BridgeConfig(
                drives_enabled=True,
                hypothesis_min_hops=4,
                overrides={"emotion_inertia": 0.6},
            ),
        )
        effective = bridge.effective_config()
        assert effective["drives_enabled"] is True
        assert effective["hypothesis_min_hops"] == 4
        assert effective["emotion_inertia"] == 0.6

    def test_effective_config_empty_for_default_bridge_config(self):
        graph = MagicMock()
        bridge = SymbolBridge(graph)
        # No BridgeConfig passed → defaults applied, no overrides took effect
        assert bridge.effective_config() == {}

    def test_effective_config_is_a_copy_not_a_reference(self):
        """Drivers mutating the returned dict must not affect the
        bridge's internal state."""
        graph = MagicMock()
        bridge = SymbolBridge(
            graph,
            BridgeConfig(drives_enabled=True),
        )
        effective = bridge.effective_config()
        effective["drives_enabled"] = "tampered"
        # Second call returns the original value
        assert bridge.effective_config()["drives_enabled"] is True


# ──────────────────────────────────────────────────────────────
# Item D — bridge init applies overrides before subsystem read
# ──────────────────────────────────────────────────────────────


class TestBridgeInitAppliesOverrides:

    def test_bridge_init_writes_to_config_module(self):
        """The whole point of unified config: a BridgeConfig override
        must take effect BEFORE the bridge reads it during connect().
        We approximate this by checking the module state immediately
        after SymbolBridge(...) returns — before any test even tries
        to call connect()."""
        assert config.settings.drives_enabled is True   # v1.0.0 default-on
        SymbolBridge(MagicMock(), BridgeConfig(drives_enabled=False))
        # The module-level value is flipped without ever calling connect()
        assert config.settings.drives_enabled is False

    def test_bridge_init_does_not_touch_unspecified_fields(self):
        """Fields the BridgeConfig left as None must not be written —
        the env-var-driven default must still hold."""
        original_inertia = config.settings.emotion_inertia
        SymbolBridge(MagicMock(), BridgeConfig(drives_enabled=True))
        # EMOTION_INERTIA was not in the BridgeConfig; its value must be
        # exactly what the env-var default produced.
        assert config.settings.emotion_inertia == original_inertia
