"""T100 — prediction_dreamstate_enabled is honored at register_dreamstate.

The flag `config.settings.prediction_dreamstate_enabled` (→ PredictionConfig.dreamstate_enabled)
means "run prediction GENERATION during dreamstate". Before T100 it was inert: register_dreamstate
installed the generation hooks (explore/imagine) unconditionally, so disabling it did nothing in
either wiring path (AgentRuntime._wire_prediction and mcp_integration both call register_dreamstate).

Now the generation hooks are gated on the flag while grounding (+ confounder analysis, which rides
grounding) always runs — so a deploy can keep resolving outstanding predictions with generation off.
Pure unit test: a fake bridge captures which hook names get registered.
"""
from types import SimpleNamespace

from nmem_sym import PredictionConfig, PredictionPlugin


def _register_and_capture(dreamstate_enabled: bool) -> set[str]:
    names: set[str] = []
    bridge = SimpleNamespace(
        register_post_dreamstate=lambda name, fn, depends_on=None: names.append(name),
        _prediction_plugin=None,
    )
    plugin = PredictionPlugin(
        graph=SimpleNamespace(),
        config=PredictionConfig(dreamstate_enabled=dreamstate_enabled),
    )
    plugin.register_dreamstate(bridge)
    assert bridge._prediction_plugin is plugin   # back-ref always set (drive-verify path)
    return set(names)


def test_generation_hooks_registered_when_enabled():
    hooks = _register_and_capture(True)
    assert hooks == {"prediction_ground", "prediction_confounders",
                     "prediction_explore", "prediction_imagine"}


def test_generation_hooks_suppressed_when_disabled():
    hooks = _register_and_capture(False)
    # grounding + confounders still run (resolve/analyse outstanding predictions); NO generation.
    assert hooks == {"prediction_ground", "prediction_confounders"}
    assert "prediction_explore" not in hooks
    assert "prediction_imagine" not in hooks
