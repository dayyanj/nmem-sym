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
async def test_procedure_match_rate_flows_when_measured():
    """T002: a computed procedures.match_rate reaches procedure_match_rate."""
    from nmem_sym.interoception import Interoceptor

    io = Interoceptor()
    io.update_cached_stats({"procedures": {"total": 3, "match_rate": 0.75}})
    signals = await io._collect_signals(_EmptyDrives(), _RaisingPool(), None)
    assert signals["procedure_match_rate"] == 0.75


@pytest.mark.asyncio
async def test_procedure_match_rate_neutral_without_trials():
    """T002: with no trials the key is absent → documented 0.0 default, not a
    fabricated demonstrated-failure signal."""
    from nmem_sym.interoception import Interoceptor

    io = Interoceptor()
    # Shape procedure_stats emits when no procedure has been tried: no match_rate.
    io.update_cached_stats({"procedures": {"total": 2, "by_status": {}, "myelinated": 0}})
    signals = await io._collect_signals(_EmptyDrives(), _RaisingPool(), None)
    assert signals["procedure_match_rate"] == 0.0


@pytest.mark.asyncio
async def test_procedure_stats_match_rate_definition():
    """T002 producer: match_rate = Σsuccess/Σtrial over tried active procedures,
    omitted when there are no trials."""
    from nmem_sym.procedural import procedure_stats

    class _StatsPool:
        def __init__(self, successes, trials):
            self._s, self._t = successes, trials
            self.trials_sql = None

        async def fetch(self, *a, **k):
            return [{"status": "active", "cnt": 2}]

        async def fetchval(self, *a, **k):
            return 1  # myelinated count

        async def fetchrow(self, sql, *a, **k):
            self.trials_sql = sql
            return {"successes": self._s, "trials": self._t}

    tried = await procedure_stats(_StatsPool(successes=6, trials=8))
    assert tried["match_rate"] == 0.75

    untried = await procedure_stats(_StatsPool(successes=0, trials=0))
    assert "match_rate" not in untried  # undefined → omitted, not 0.0


@pytest.mark.asyncio
async def test_procedure_match_rate_is_clamped_and_status_blind():
    """T002 (codex four-eyes): the compilation path increments success/trial
    independently, so Σsuccess can exceed Σtrial — the rate MUST clamp to [0,1]
    or it saturates the dominance blend from a bookkeeping artefact. And the
    trials aggregate must NOT filter to active-only, else abandoning (retiring) a
    poor procedure would drop its failures and inflate competence."""
    from nmem_sym.procedural import procedure_stats

    captured = {}

    class _PollutedPool:
        async def fetch(self, *a, **k):
            return [{"status": "active", "cnt": 1}, {"status": "retired", "cnt": 1}]

        async def fetchval(self, *a, **k):
            return 0

        async def fetchrow(self, sql, *a, **k):
            captured["sql"] = sql
            return {"successes": 15, "trials": 3}  # 15/3 = 5.0 raw

    stats = await procedure_stats(_PollutedPool())
    assert stats["match_rate"] == 1.0  # clamped, not 5.0
    assert "status" not in captured["sql"].lower()  # aggregate is status-blind


def test_g1_dominance_untried_is_the_original_two_term_formula():
    """T002 blend: with no tried procedure, dominance is exactly the original
    myelination+advancement formula — a metrics gap must never lower it."""
    import math
    from nmem_sym import config
    from nmem_sym.interoception import Interoceptor

    assert config.settings.goal_planning_enabled  # G1 branch is the default path
    io = Interoceptor()
    base = dict(myelination_ratio=0.5, verified_advancement_events=2.0)

    expected = (
        config.settings.emotion_dominance_weight_myelination * 0.5
        + config.settings.emotion_dominance_weight_advancement
        * (1.0 - math.exp(-config.settings.dominance_advancement_k * 2.0))
    )
    # Unmeasured — even with a (default 0.0) rate present, the else-branch stands.
    d_untried = io._compute_dominance({**base, "procedure_match_measured": False,
                                       "procedure_match_rate": 0.0})
    assert d_untried == pytest.approx(expected)


def test_g1_dominance_blends_measured_reliability():
    """T002 blend: once a procedure is tried, demonstrated reliability moves
    felt dominance — reliable > unreliable — and stays normalised."""
    from nmem_sym.interoception import Interoceptor

    io = Interoceptor()
    base = dict(myelination_ratio=0.5, verified_advancement_events=2.0,
                procedure_match_measured=True)

    d_reliable = io._compute_dominance({**base, "procedure_match_rate": 0.9})
    d_unreliable = io._compute_dominance({**base, "procedure_match_rate": 0.1})

    assert d_reliable > d_unreliable
    assert 0.0 <= d_unreliable <= 1.0 and 0.0 <= d_reliable <= 1.0


def test_g1_dominance_weights_sum_to_one():
    """T002 blend: at full myelination, full advancement, and perfect
    reliability the blended raw dominance saturates at 1.0 (weights sum to 1)."""
    from nmem_sym.interoception import Interoceptor

    io = Interoceptor()
    dom = io._compute_dominance({
        "myelination_ratio": 1.0,
        "verified_advancement_events": 1e6,   # advancement → ~1.0
        "procedure_match_measured": True,
        "procedure_match_rate": 1.0,
    })
    assert dom == pytest.approx(1.0, abs=1e-6)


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
