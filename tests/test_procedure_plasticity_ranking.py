"""T025 + T026 — reward reaches the *order*, and myelination is not a ratchet.

Two coupled defects in procedural retrieval:

  T025  Retrieval sorts `myelinated DESC` FIRST, but `reinforce_procedure`'s
        failure branch never cleared `myelinated` — only the success branch ever
        set it. A once-reliable procedure that now fails every time stayed pinned
        atop retrieval forever. The failure branch now mirrors the promotion:
        when accumulated LTD crosses MYELINATION_THRESHOLD the flag is cleared.

  T026  LTP/LTD reinforcement moved `ltp_score`/`ltd_score`, but neither ever
        appeared in an ORDER BY — only the separate `reward` EWMA did. So
        explicitly reinforcing or penalizing a procedure changed nothing
        retrievable unless it happened to flip myelination. The plasticity
        balance `ltp_score - ltd_score` is now blended into the ranking key,
        bounded by `procedure_plasticity_rank_weight` and added as a MIDDLE tier
        (under `myelinated`, above similarity) so a bad run demotes but never
        removes a procedure (Michelle's safety-floor — no paralysis).

Recording/mock-pool house style (see test_utility_plasticity): assert the SQL
and args without a live Postgres.
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym import procedural
from nmem_sym.procedural import reinforce_procedure, find_matching_procedures


class RecordingPool:
    def __init__(self, *, fetchrow_ret=None, fetch_ret=None):
        self.execute_calls = []
        self.fetch_calls = []
        self._fetchrow_ret = fetchrow_ret
        self._fetch_ret = fetch_ret if fetch_ret is not None else []

    async def execute(self, sql, *args):
        self.execute_calls.append((sql, args))

    async def fetch(self, sql, *args):
        self.fetch_calls.append((sql, args))
        return self._fetch_ret

    async def fetchrow(self, sql, *args):
        return self._fetchrow_ret


_EMB = [0.1] * 384


# ── T025: demyelinate-on-failure (mirror of promotion) ───────────

@pytest.mark.asyncio
async def test_failure_branch_clears_myelination_when_ltd_crosses_threshold():
    """The failure UPDATE conditionally sets myelinated=FALSE — the once-set-only
    flag can now be cleared, so a habit gone bad drops out of the reliable tier."""
    pool = RecordingPool(fetchrow_ret=None)
    await reinforce_procedure(pool, procedure_id=7, success=False)
    assert len(pool.execute_calls) == 1
    sql, args = pool.execute_calls[0]
    assert "myelinated = CASE" in sql
    assert "WHEN ltd_score + $2 >= $3 THEN FALSE" in sql
    # $3 is the myelination threshold — the SAME constant the promotion uses,
    # so demotion is the exact mirror of promotion.
    assert args == (7, procedural.config.LTD_INCREMENT,
                    procedural.config.MYELINATION_THRESHOLD)


@pytest.mark.asyncio
async def test_success_branch_still_only_promotes():
    """Regression guard: the success path is unchanged — it sets myelinated TRUE
    on crossing, never clears it (demotion belongs only to the failure path)."""
    pool = RecordingPool(fetchrow_ret={"myelinated": False, "ltp_score": 0.2})
    await reinforce_procedure(pool, procedure_id=9, success=True)
    sql, _ = pool.execute_calls[0]
    assert "WHEN ltp_score + $2 >= $3 THEN TRUE" in sql
    assert "THEN FALSE" not in sql


# ── T026: LTP/LTD in the ranking key ─────────────────────────────

@pytest.mark.asyncio
async def test_plasticity_balance_is_in_order_when_utility_on(monkeypatch):
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", True)
    monkeypatch.setattr(sym_config.settings, "procedure_plasticity_rank_weight", 0.25)
    pool = RecordingPool(fetch_ret=[])
    await find_matching_procedures(pool, _EMB, limit=3)
    sql, args = pool.fetch_calls[0]
    # reward and plasticity share one bounded middle tier
    assert "(reward + $4::float8 * (ltp_score - ltd_score)) DESC" in sql
    # ordering: myelinated first, plasticity-blended reward second, similarity last
    assert sql.index("myelinated DESC") < sql.index("(reward +")
    assert sql.index("(reward +") < sql.rindex("trigger_embedding <=> $1")
    assert args[3] == pytest.approx(0.25)


@pytest.mark.asyncio
async def test_plasticity_balance_is_in_order_when_utility_off(monkeypatch):
    """LTP/LTD must move rank even when the utility EWMA is off — that was the
    whole finding (reinforcement invisible to retrieval)."""
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", False)
    monkeypatch.setattr(sym_config.settings, "procedure_plasticity_rank_weight", 0.25)
    pool = RecordingPool(fetch_ret=[])
    await find_matching_procedures(pool, _EMB, limit=3)
    sql, args = pool.fetch_calls[0]
    assert "($3::float8 * (ltp_score - ltd_score)) DESC" in sql
    assert "reward" not in sql          # no utility EWMA on this path
    # codex four-eyes: plasticity can outrank similarity here, so the similarity
    # threshold is applied in SQL before LIMIT (else a valid match is dropped).
    assert ">= $4" in sql
    assert args[2] == pytest.approx(0.25)   # plasticity weight
    assert args[3] == pytest.approx(sym_config.settings.procedure_similarity_threshold)


@pytest.mark.asyncio
async def test_weight_zero_utility_on_is_result_identical(monkeypatch):
    """utility-on, weight 0: the plasticity term is `+ 0*·` — present in the SQL
    text but arithmetically inert, so ordering is identical to plain `reward DESC`.
    The utility-on branch already guards the threshold in SQL, so no filter risk."""
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", True)
    monkeypatch.setattr(sym_config.settings, "procedure_plasticity_rank_weight", 0.0)
    pool = RecordingPool(fetch_ret=[])
    await find_matching_procedures(pool, _EMB, limit=3)
    sql, args = pool.fetch_calls[0]
    assert "(reward + $4::float8 * (ltp_score - ltd_score)) DESC" in sql
    assert args[3] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_weight_zero_utility_off_is_byte_identical_pre_t026(monkeypatch):
    """utility-off, weight 0: the escape hatch restores the EXACT pre-T026 SQL —
    no plasticity clause, no SQL threshold (Python-only filter), original 2-arg
    list. Preserves the codebase's default-restorable discipline."""
    monkeypatch.setattr(sym_config.settings, "utility_plasticity_enabled", False)
    monkeypatch.setattr(sym_config.settings, "procedure_plasticity_rank_weight", 0.0)
    pool = RecordingPool(fetch_ret=[])
    await find_matching_procedures(pool, _EMB, limit=3)
    sql, args = pool.fetch_calls[0]
    assert "ltp_score - ltd_score" not in sql   # no plasticity term
    assert "reward" not in sql
    assert ">=" not in sql                       # Python-only threshold, as before
    assert sql.count("myelinated DESC") == 1
    assert len(args) == 2                         # embedding, limit — byte-identical
