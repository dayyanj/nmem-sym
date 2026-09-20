"""Backlog-triggered dreamstate (young-agent self-sustain): a full dreamstate cycle fires once
``dream_node_backlog`` NEW nodes have accreted since the last one, and ANY dreamstate resets the
counter. Off when the knob is 0. Pure logic test — bridge built via __new__ + a fake graph pool, so
no DB/boot; _do_dreamstate is stubbed (its real body is exercised elsewhere)."""
import asyncio

from nmem_sym.bridge import BridgeConfig, SymbolBridge


class _Pool:
    n = 0

    async def fetchval(self, q):
        return _Pool.n


class _Graph:
    pool = _Pool()


def _bridge(threshold, fraction=0.15):
    b = SymbolBridge.__new__(SymbolBridge)
    # Bypassing __init__ means every attribute a helper touches must be set here. `_agent_id`
    # is one: the memory-write paths resolve their agent identity through effective_owner(),
    # and an unset attribute raises AttributeError into a swallowing `except` — which shows up
    # as a helper silently doing nothing rather than as an error.
    b._agent_id = ""
    b._config = BridgeConfig(dream_node_backlog=threshold, dream_node_backlog_fraction=fraction)
    b._last_dream_node_count = 0
    b._graph = _Graph()
    b._fired = 0

    async def _fake_do_dreamstate(target=None):
        b._fired += 1
        b._last_dream_node_count = await b._count_symbol_nodes()   # real reset path
        return 0

    b._do_dreamstate = _fake_do_dreamstate
    return b


def test_fires_only_when_growth_crosses_threshold_and_resets():
    b = _bridge(threshold=5)

    _Pool.n = 3
    asyncio.run(b._maybe_dreamstate_on_growth())
    assert b._fired == 0                       # 3 < 5 → no fire

    _Pool.n = 6
    asyncio.run(b._maybe_dreamstate_on_growth())
    assert b._fired == 1 and b._last_dream_node_count == 6   # crossed → fired + reset

    _Pool.n = 9
    asyncio.run(b._maybe_dreamstate_on_growth())
    assert b._fired == 1                       # delta 3 since reset < 5 → no fire

    _Pool.n = 11
    asyncio.run(b._maybe_dreamstate_on_growth())
    assert b._fired == 2                        # delta 5 → fires again


def test_disabled_when_zero():
    b = _bridge(threshold=0)
    _Pool.n = 1000
    asyncio.run(b._maybe_dreamstate_on_growth())
    assert b._fired == 0                        # knob 0 → never fires, whatever the growth


def test_threshold_scales_with_graph_size():
    # Maturity scaling: on a LARGE graph the effective threshold is the fraction, not the floor —
    # so a big actively-learning agent dreams only after proportionally more growth (no churn).
    b = _bridge(threshold=5, fraction=0.15)      # floor 5, but 1000*0.15 = 150 dominates
    b._last_dream_node_count = 1000

    _Pool.n = 1100                               # +100 < int(1100*0.15)=165 → no fire (fixed-5 WOULD churn)
    asyncio.run(b._maybe_dreamstate_on_growth())
    assert b._fired == 0

    _Pool.n = 1200                               # +200 >= int(1200*0.15)=180 → fires
    asyncio.run(b._maybe_dreamstate_on_growth())
    assert b._fired == 1


def test_clustering_drop_rebaselines_not_suppresses():
    # The active-node count is non-monotonic (clustering archives merged nodes). A drop must
    # REBASELINE (not go negative and suppress dreaming); new growth after still triggers.
    b = _bridge(threshold=5, fraction=0.15)
    b._last_dream_node_count = 100

    _Pool.n = 50                                 # clustering archived ~50 → active dropped
    asyncio.run(b._maybe_dreamstate_on_growth())
    assert b._fired == 0 and b._last_dream_node_count == 50   # rebaselined, did not fire

    _Pool.n = 58                                 # +8 from the reduced baseline (thr max(5,8)=8) → fires
    asyncio.run(b._maybe_dreamstate_on_growth())
    assert b._fired == 1


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
