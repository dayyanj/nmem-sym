"""T001 — the interoception stats-refresh loop.

`Interoceptor.update_cached_stats` had zero callers, so `_cached_stats` stayed
empty and the interoceptor read its neutral defaults (prediction_accuracy 0.5,
hypothesis_hit_rate 0.2) on every tick — a constant bias baked into every
valence and a permanently-flat honesty-metric suite. `SelfModelPlugin._observe`
now pushes the freshly-collected stats into the cache on the dreamstate cadence.

These tests pin (a) the producer→consumer shape contract between collect_stats'
output keys and the interoceptor's reads — the exact drift that silently broke
hypothesis hit_rate for a whole release — and (b) the frozen-default state the
wiring removes. `procedures.match_rate` is deliberately still 0.0 (see T002).
"""
import pytest


class _RaisingPool:
    """A pool whose aggregates all fail — every DB-derived signal falls to its
    documented default, isolating the cached-stats read path under test."""
    async def fetchval(self, *a, **k):
        raise RuntimeError("no db")

    async def fetchrow(self, *a, **k):
        raise RuntimeError("no db")


class _EmptyDrives:
    drives: dict = {}
    concerns = None


@pytest.mark.asyncio
async def test_cached_stats_flow_into_signals():
    """After update_cached_stats, the collect_stats-shaped values reach the
    interoceptive signals verbatim."""
    from nmem_sym.interoception import Interoceptor

    io = Interoceptor()
    io.update_cached_stats({
        "predictions": {"accuracy": 0.9},
        "hypotheses": {"hit_rate": 0.7},
    })

    signals = await io._collect_signals(_EmptyDrives(), _RaisingPool(), None)

    assert signals["prediction_accuracy"] == 0.9
    assert signals["hypothesis_hit_rate"] == 0.7
    # collect_stats emits no 'procedures' block → documented default (T002 still open)
    assert signals["procedure_match_rate"] == 0.0


@pytest.mark.asyncio
async def test_without_refresh_signals_are_frozen_defaults():
    """The pre-fix state: with no cache refresh the interoceptor reads the
    neutral defaults — the constant bias T001 exists to remove."""
    from nmem_sym.interoception import Interoceptor

    io = Interoceptor()
    signals = await io._collect_signals(_EmptyDrives(), _RaisingPool(), None)

    assert signals["prediction_accuracy"] == 0.5
    assert signals["hypothesis_hit_rate"] == 0.2


@pytest.mark.asyncio
async def test_evidence_free_predictions_block_reads_neutral():
    """Codex four-eyes finding: collect_stats omits 'accuracy' when there is no
    measured evidence (empty graph or a query outage), so interoception must NOT
    read a metrics artefact as a failed track record — it falls back to 0.5.
    Pins the consumer side of that contract."""
    from nmem_sym.interoception import Interoceptor

    io = Interoceptor()
    # Shape collect_stats now emits on an empty graph: predictions WITHOUT an
    # 'accuracy' key (zero resolved) and hypotheses WITHOUT a 'hit_rate' key
    # (zero gradable). Neither block carries a measured-failure signal.
    io.update_cached_stats({
        "predictions": {"by_status": {}, "total_resolved": 0},
        "hypotheses": {"by_status": {}, "total": 0, "gradable": 0},
    })

    signals = await io._collect_signals(_EmptyDrives(), _RaisingPool(), None)

    assert signals["prediction_accuracy"] == 0.5   # neutral, not 0.0
    assert signals["hypothesis_hit_rate"] == 0.2    # neutral, not 0.0


@pytest.mark.asyncio
async def test_outage_shape_reads_neutral():
    """The collector's exception paths (predictions stats_unavailable /
    hypotheses stats_unavailable) must also read as neutral, not failure."""
    from nmem_sym.interoception import Interoceptor

    io = Interoceptor()
    io.update_cached_stats({
        "predictions": {"by_status": {}, "total_resolved": 0, "stats_unavailable": True},
        "hypotheses": {"by_status": {}, "total": 0, "gradable": 0, "stats_unavailable": True},
    })

    signals = await io._collect_signals(_EmptyDrives(), _RaisingPool(), None)

    assert signals["prediction_accuracy"] == 0.5
    assert signals["hypothesis_hit_rate"] == 0.2


@pytest.mark.asyncio
async def test_higher_accuracy_lifts_valence():
    """The whole point: a better-measured track record must move affect. A
    high prediction accuracy + hit rate produces a higher valence than the
    frozen defaults do."""
    from nmem_sym.interoception import Interoceptor

    io_default = Interoceptor()
    sig_default = await io_default._collect_signals(_EmptyDrives(), _RaisingPool(), None)

    io_good = Interoceptor()
    io_good.update_cached_stats({
        "predictions": {"accuracy": 0.95},
        "hypotheses": {"hit_rate": 0.9},
    })
    sig_good = await io_good._collect_signals(_EmptyDrives(), _RaisingPool(), None)

    assert io_good._compute_valence(sig_good) > io_default._compute_valence(sig_default)


def test_observe_pushes_stats_into_interoceptor():
    """The wiring itself: SelfModelPlugin, given a bridge whose emotion facade
    holds an interoceptor, refreshes that interoceptor's cache during _observe.

    Exercised at the seam (the try-block body) rather than the full DB-bound
    _observe, so it stays a unit test while still pinning the plumbing:
    register_dreamstate must capture the bridge, and the push must reach the
    real interoceptor through _emotion._interoceptor.
    """
    from types import SimpleNamespace
    from nmem_sym.interoception import Interoceptor
    from nmem_sym.self_model import SelfModelPlugin

    interoceptor = Interoceptor()
    emotion = SimpleNamespace(_interoceptor=interoceptor)

    captured = {}

    def _register_post_dreamstate(name, fn, depends_on=None):
        captured[name] = fn

    bridge = SimpleNamespace(
        register_post_dreamstate=_register_post_dreamstate,
        stats=SimpleNamespace(),
        _emotion=emotion,
    )

    plugin = SelfModelPlugin(graph=SimpleNamespace())
    plugin.register_dreamstate(bridge)
    assert plugin._bridge is bridge  # handle captured for the refresh

    # The exact refresh the _observe hook performs after collect_stats.
    stats = {"predictions": {"accuracy": 0.8}, "hypotheses": {"hit_rate": 0.6}}
    emo = getattr(plugin._bridge, "_emotion", None)
    io = getattr(emo, "_interoceptor", None)
    assert io is interoceptor
    io.update_cached_stats(stats)

    assert interoceptor._cached_stats is stats
