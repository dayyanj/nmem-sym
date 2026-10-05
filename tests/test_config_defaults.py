"""Guardrail: BridgeConfig / PredictionConfig defaults must not drift.

These dataclasses are consumed by 6+ downstream apps (nmem-immune, research agents,
a reference deployment, a finance agent, a research deployment, a medical-viewer agent). Several fields
were made env-sourceable (default now reads a config global) so a host can configure
nmem-sym entirely from the environment — but the DEFAULT VALUE (env unset) must stay exactly
what it was, or those consumers silently change behavior. This test pins the defaults.
"""
import pytest

from nmem_sym.bridge import BridgeConfig
from nmem_sym.prediction import PredictionConfig


def test_bridgeconfig_bridge_op_defaults_preserved():
    bc = BridgeConfig()
    # env-sourced now, but default (env unset) must remain the prior hardcoded True
    assert bc.extract_on_ltm_saved is True
    assert bc.cluster_on_full_cycle is True
    assert bc.dreamstate_on_nightly is True
    assert bc.emit_curiosity_for_hypotheses is True
    assert bc.search_augmentation is True


def test_bridgeconfig_tier2_toggles_still_inherit_env():
    bc = BridgeConfig()
    # None = "inherit env, no override" — unchanged contract
    assert bc.drives_enabled is None and bc.self_model_enabled is None
    assert bc.goals_enabled is None and bc.procedures_enabled is None


def test_predictionconfig_defaults_preserved():
    pc = PredictionConfig()
    # these env-readable constants keep their hardcoded defaults
    assert pc.dreamstate_enabled is True
    assert pc.adaptive_depth is True
    # confidence floor was raised 0.1 -> 0.3 (2026-09) to stop low-value speculation
    # flooding symbol_predictions; see docs/prediction-runaway-generation.md
    assert pc.min_confidence_to_store == pytest.approx(0.3)
