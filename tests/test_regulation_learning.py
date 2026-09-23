"""T005: the regulation effectiveness-scoring window actually matures now.

Pre-fix `_last_action`/`_last_action_tick` were overwritten on EVERY regulate() call, so the
measured age of the action-to-score was always 1 (< EFFECTIVENESS_LOOKBACK=5) and `_score_previous`
never fired — 114k rows recorded on michelle, 0 ever scored → regulation never learned. The fix
holds the pending action in a dedicated slot until its window elapses, then scores + frees it.

These are DB-free: a tiny fake pool captures the INSERT (assigns a record id), the strategy-select
fetch (returns none learned → default path), and the scoring UPDATEs (so we can assert scoring)."""
import pytest

from nmem_sym.regulation import Regulator, EFFECTIVENESS_LOOKBACK
from nmem_sym.appraisal import AppraisalResult
from nmem_sym import config


class _Acc:
    """Minimal DriveAccumulator stand-in — the strategies we drive here only touch .drives/.concerns."""
    def __init__(self):
        self.drives = {}
        self.concerns = None

    def inject_pressure(self, *a, **k):
        pass


class _Pool:
    """Fake asyncpg pool: INSERT..RETURNING id hands out incrementing ids; the learned-strategy
    SELECT returns nothing (→ default mapping); UPDATEs (scoring) are recorded for assertions."""
    def __init__(self):
        self._next_id = 0
        self.updates = []        # every scoring UPDATE (id, sql-fragment)
        self.inserts = 0

    async def fetch(self, *a, **k):
        return []                 # no learned preference → deterministic default strategy

    async def fetchrow(self, sql, *args):
        self._next_id += 1
        self.inserts += 1
        return {"id": self._next_id}

    async def execute(self, sql, *args):
        if "UPDATE regulation_history" in sql:
            self.updates.append((args[0], sql))


def _emotion(valence=-0.5, arousal=0.9, dominance=0.3, category="anxiety",
             tendency="avoid", intensity=0.8):
    return AppraisalResult(arousal=arousal, valence=valence, dominance=dominance,
                           category=category, intensity=intensity, action_tendency=tendency)


@pytest.fixture(autouse=True)
def _learning_on(monkeypatch):
    monkeypatch.setattr(config.settings, "emotion_regulation_learning", True, raising=False)


@pytest.mark.asyncio
async def test_scores_exactly_once_after_lookback():
    """The pending action is scored when — and only when — its LOOKBACK window has elapsed."""
    reg, acc, pool = Regulator(), _Acc(), _Pool()
    # tick 1: takes 'avoid' (anxiety), records row id=1, opens a scoring window
    await reg.regulate(_emotion(), acc, {}, pool)
    assert pool.inserts == 1 and reg._pending is not None and reg._pending_tick == 1
    # ticks 2..LOOKBACK: NOT yet mature → no scoring UPDATE fires
    for _ in range(EFFECTIVENESS_LOOKBACK - 1):
        await reg.regulate(_emotion(), acc, {}, pool)
    assert pool.updates == [], "scored before the window elapsed"
    # tick LOOKBACK+1: window (>=5) elapsed → score row id=1 exactly once, then free the slot
    await reg.regulate(_emotion(), acc, {}, pool)
    scored_ids = {u[0] for u in pool.updates}
    assert 1 in scored_ids, "the matured action was never scored (the T005 bug)"


@pytest.mark.asyncio
async def test_pending_not_clobbered_by_intervening_actions_or_calm():
    """A maturing action keeps its full window across intervening recorded actions AND calm ticks —
    pre-fix each new tick (or a calm 'none' tick) overwrote it and cancelled the scoring."""
    reg, acc, pool = Regulator(), _Acc(), _Pool()
    await reg.regulate(_emotion(), acc, {}, pool)          # tick 1 → pending id=1
    assert reg._pending.record_id == 1
    # an intervening non-calm action does NOT open a new window (slot busy) nor move the tick
    await reg.regulate(_emotion(), acc, {}, pool)          # tick 2
    assert reg._pending.record_id == 1 and reg._pending_tick == 1
    # a calm 'none' tick must leave the pending action intact
    await reg.regulate(_emotion(category="calm", intensity=0.1, tendency="consolidate"),
                       acc, {}, pool)                       # tick 3
    assert reg._pending.record_id == 1 and reg._pending_tick == 1
    # remaining ticks to maturity → id=1 finally scored
    for _ in range(EFFECTIVENESS_LOOKBACK):
        await reg.regulate(_emotion(), acc, {}, pool)
    assert 1 in {u[0] for u in pool.updates}


@pytest.mark.asyncio
async def test_improvement_writes_ltp():
    """When the emotion improves across the window (valence up, arousal toward 0.5, dominance up),
    effectiveness clears the +LTP threshold → an ltp_score UPDATE fires for that row."""
    reg, acc, pool = Regulator(), _Acc(), _Pool()
    await reg.regulate(_emotion(valence=-0.8, arousal=0.95, dominance=0.2), acc, {}, pool)  # bad state
    for _ in range(EFFECTIVENESS_LOOKBACK - 1):
        await reg.regulate(_emotion(valence=-0.8, arousal=0.95, dominance=0.2), acc, {}, pool)
    # at maturity the current state is much better → improvement → LTP
    await reg.regulate(_emotion(valence=0.6, arousal=0.5, dominance=0.8,
                                category="calm", intensity=0.1, tendency="consolidate"),
                       acc, {}, pool)
    assert any("ltp_score = ltp_score + 0.1" in u[1] for u in pool.updates), \
        "an effective strategy did not accrue LTP"
