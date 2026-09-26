"""
Acceptance tests for 0.6.0 Stage B — closed test loop.

The Stage B contract from docs/0.6.0-implementation-plan.md:

  1. PLAUSIBILITY_PROMPT asks for a structured test_predicate alongside
     the natural-language test. Parsed by score_plausibility, normalised
     by _normalise_test_predicate (defended against partial LLM
     compliance), persisted by store_hypotheses (migration 010 column).

  2. auto_ground_hypotheses dispatches by predicate.kind:
       ltm_observation   → embedding search with polarity
       edge_appearance   → symbol_edges query
       prediction_outcome → no-op until Stage C wires the plugin
     Falls back to 0.5.4 fuzzy similarity when predicate is missing
     or unparseable.

  3. Evidence accumulates in evidence_confirming / evidence_refuting
     columns. Transitions only at N=3 (user-locked default). Refutation
     wins ties — the surprise is the more informative signal.

  4. On grounded: LTP on path edges + hypothesis.confirmed event.
     On disputed: LTD on path edges + hypothesis.disputed event.

  5. hypothesis_stats exposes hit_rate_v06 = grounded / (grounded +
     disputed), by_type breakdown, and average_evidence_score.

These tests don't need a real DB or LLM — they exercise the parsing,
dispatch, accumulation, and transition logic with mocked pools and
embedders.
"""
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from nmem_sym import config, hypothesis


# ──────────────────────────────────────────────────────────────
# Stage B.1 — Predicate parsing + normalisation
# ──────────────────────────────────────────────────────────────


class TestPredicateNormalisation:
    """The watcher trusts test_predicate's shape — partial LLM
    compliance is defended at parse time by _normalise_test_predicate."""

    def test_well_formed_predicate_passes_through(self):
        raw = {
            "kind": "ltm_observation",
            "anchors": ["metformin", "hepatic_glucose"],
            "watch_for": "metformin reduces hepatic glucose output by N%",
            "polarity": "confirms",
            "ltm_query_hint": "metformin hepatic glucose reduction",
        }
        norm = hypothesis._normalise_test_predicate(
            raw, fallback_anchors=["a", "b"], fallback_watch_for="fallback",
        )
        assert norm["kind"] == "ltm_observation"
        assert norm["anchors"] == ["metformin", "hepatic_glucose"]
        assert norm["polarity"] == "confirms"

    def test_missing_kind_defaults_to_ltm_observation(self):
        norm = hypothesis._normalise_test_predicate(
            {"watch_for": "X causes Y"},
            fallback_anchors=["X", "Y"], fallback_watch_for="fb",
        )
        assert norm["kind"] == "ltm_observation"

    def test_invalid_kind_defaults_to_ltm_observation(self):
        norm = hypothesis._normalise_test_predicate(
            {"kind": "magical_thinking", "anchors": ["X"]},
            fallback_anchors=["X", "Y"], fallback_watch_for="fb",
        )
        assert norm["kind"] == "ltm_observation"

    def test_missing_anchors_uses_fallback(self):
        norm = hypothesis._normalise_test_predicate(
            {"kind": "ltm_observation", "watch_for": "X relates to Y"},
            fallback_anchors=["X", "Y"], fallback_watch_for="fb",
        )
        assert norm["anchors"] == ["X", "Y"]

    def test_missing_watch_for_uses_fallback_test(self):
        norm = hypothesis._normalise_test_predicate(
            {"kind": "ltm_observation", "anchors": ["X", "Y"]},
            fallback_anchors=["X", "Y"],
            fallback_watch_for="check for X-Y correlation",
        )
        assert norm["watch_for"] == "check for X-Y correlation"

    def test_invalid_polarity_defaults_to_confirms(self):
        norm = hypothesis._normalise_test_predicate(
            {"kind": "ltm_observation", "polarity": "schroedinger",
             "anchors": ["X", "Y"], "watch_for": "X causes Y"},
            fallback_anchors=["X", "Y"], fallback_watch_for="fb",
        )
        assert norm["polarity"] == "confirms"

    def test_ltm_query_hint_defaults_to_watch_for(self):
        norm = hypothesis._normalise_test_predicate(
            {"kind": "ltm_observation", "anchors": ["X", "Y"],
             "watch_for": "X causes Y in temperature range Z"},
            fallback_anchors=["X", "Y"], fallback_watch_for="fb",
        )
        assert norm["ltm_query_hint"] == "X causes Y in temperature range Z"

    def test_non_dict_input_returns_empty(self):
        """Empty dict signals the watcher to use the legacy fallback
        path. This is the contract — emptiness, not exception."""
        assert hypothesis._normalise_test_predicate(
            None, fallback_anchors=["X"], fallback_watch_for="",
        ) == {}
        assert hypothesis._normalise_test_predicate(
            "not a dict", fallback_anchors=["X"], fallback_watch_for="",
        ) == {}
        assert hypothesis._normalise_test_predicate(
            [], fallback_anchors=["X"], fallback_watch_for="",
        ) == {}


# ──────────────────────────────────────────────────────────────
# Stage B.2 — Watcher dispatch by predicate.kind
# ──────────────────────────────────────────────────────────────


class _StageB_Pool:
    """Pool stub configurable for Stage B's two-outcome dispatch.

    Captures every execute / fetch / fetchrow call. Returns pending
    rows from `.pending_rows`, LTM matches from `.ltm_matches`, and
    edge appearance rows from `.edge_matches`. Recognises which call
    is which by SQL substring."""

    def __init__(self):
        self.pending_rows: list[dict] = []
        self.ltm_matches: list[dict] = []
        self.edge_matches: list[dict] = []
        self.execute_calls: list[tuple] = []
        self.fetch_calls: list[tuple] = []

    async def execute(self, sql, *args):
        self.execute_calls.append((sql, args))

    async def fetch(self, sql, *args):
        self.fetch_calls.append((sql, args))
        if "FROM symbol_hypotheses" in sql and "status = 'speculative'" in sql:
            return self.pending_rows
        if "FROM nmem_long_term_memory" in sql:
            return self.ltm_matches
        if "FROM symbol_edges" in sql:
            return self.edge_matches
        return []

    async def fetchrow(self, sql, *args):
        return None


def _mock_embedder():
    embedder = MagicMock()
    encoded = MagicMock()
    encoded.tolist = MagicMock(return_value=[0.1] * 384)
    embedder.embed = MagicMock(return_value=encoded.tolist())
    return embedder


def _pending_row(
    *, id=1, description="hyp", path_edges=None, path_nodes=None,
    test_predicate=None, evidence_confirming=0, evidence_refuting=0,
    evidence_ids=None, hypothesis_type="path_bridge",
):
    return {
        "id": id, "description": description,
        "path_edges": path_edges if path_edges is not None else [100],
        "path_nodes": path_nodes if path_nodes is not None else [50, 51],
        "created_at": "2026-06-01",
        "test_predicate": test_predicate,
        "evidence_confirming": evidence_confirming,
        "evidence_refuting": evidence_refuting,
        "evidence_ids": evidence_ids if evidence_ids is not None else [],
        "hypothesis_type": hypothesis_type,
    }


class TestPredicateDispatch:

    @pytest.mark.asyncio
    async def test_ltm_observation_kind_dispatches_to_ltm_search(self):
        """A predicate of kind=ltm_observation triggers an embedding
        search using watch_for as the query."""
        pool = _StageB_Pool()
        pool.pending_rows = [_pending_row(
            test_predicate={
                "kind": "ltm_observation",
                "anchors": ["metformin", "hepatic_glucose"],
                "watch_for": "metformin reduces hepatic output",
                "polarity": "confirms",
                "ltm_query_hint": "metformin hepatic reduction",
            },
        )]
        pool.ltm_matches = [{"id": i, "metadata": None} for i in range(3)]

        await hypothesis.auto_ground_hypotheses(pool, _mock_embedder())

        ltm_queries = [c for c in pool.fetch_calls
                       if "nmem_long_term_memory" in c[0]]
        assert ltm_queries, "ltm_observation kind must hit LTM"

    @pytest.mark.asyncio
    async def test_edge_appearance_kind_dispatches_to_symbol_edges(self):
        """A predicate of kind=edge_appearance triggers a symbol_edges
        lookup using the anchor labels — no LTM call."""
        pool = _StageB_Pool()
        pool.pending_rows = [_pending_row(
            test_predicate={
                "kind": "edge_appearance",
                "anchors": ["metformin", "hepatic_glucose"],
                "watch_for": "new causes edge appears",
                "polarity": "confirms",
                "ltm_query_hint": "metformin hepatic",
            },
        )]
        pool.edge_matches = [{"id": 1}, {"id": 2}, {"id": 3}]

        await hypothesis.auto_ground_hypotheses(pool, _mock_embedder())

        edge_queries = [c for c in pool.fetch_calls
                        if "FROM symbol_edges" in c[0]]
        assert edge_queries, "edge_appearance kind must query symbol_edges"
        ltm_queries = [c for c in pool.fetch_calls
                       if "nmem_long_term_memory" in c[0]
                       and "embedding" in c[0]]
        assert not ltm_queries, (
            "edge_appearance must not do LTM embedding search"
        )

    @pytest.mark.asyncio
    async def test_edge_appearance_filters_by_expected_edge_type(self):
        """Codex P2 (0.6.0 final): edge_appearance must filter by the
        predicted edge type, not match any edge between the anchors.
        A hypothesis predicting "A causes B" must NOT be confirmed by
        an unrelated `A related_to B` edge appearing later."""
        pool = _StageB_Pool()
        pool.pending_rows = [_pending_row(
            test_predicate={
                "kind": "edge_appearance",
                "anchors": ["A", "B"],
                "watch_for": "A causes B edge",
                "polarity": "confirms",
                "ltm_query_hint": "A B causal",
                "expected_edge_type": "causes",
            },
        )]
        pool.edge_matches = [{"id": 1}]

        await hypothesis.auto_ground_hypotheses(pool, _mock_embedder())

        # The SQL must include an edge_type filter
        edge_queries = [c for c in pool.fetch_calls
                        if "FROM symbol_edges" in c[0]]
        assert edge_queries
        sql = edge_queries[0][0]
        assert "edge_type = ANY" in sql, (
            "edge_appearance kind must filter by the predicted edge "
            "type, not match any edge between the anchors"
        )
        # And the SQL args must include the expected type
        sql_args = edge_queries[0][1]
        # last positional should be the edge_types list
        assert "causes" in sql_args[-1] or sql_args[-1] == ["causes"]

    @pytest.mark.asyncio
    async def test_prediction_outcome_kind_is_noop_in_stage_b(self):
        """Stage C/D will wire prediction_outcome to the prediction
        plugin. For now it's a zero-evidence no-op so the hypothesis
        stays speculative."""
        pool = _StageB_Pool()
        pool.pending_rows = [_pending_row(
            test_predicate={
                "kind": "prediction_outcome",
                "anchors": ["X", "Y"],
                "watch_for": "prediction Y holds",
                "polarity": "confirms",
                "ltm_query_hint": "X Y",
            },
        )]

        stats = await hypothesis.auto_ground_hypotheses(pool, _mock_embedder())
        assert stats.confirmed == 0
        assert stats.disputed == 0
        assert stats.skipped_no_evidence == 1

    @pytest.mark.asyncio
    async def test_missing_predicate_falls_back_to_fuzzy(self):
        """No test_predicate → pre-0.6.0 fuzzy similarity path runs."""
        pool = _StageB_Pool()
        pool.pending_rows = [_pending_row(test_predicate=None)]
        pool.ltm_matches = [{"id": i, "metadata": None} for i in range(3)]

        stats = await hypothesis.auto_ground_hypotheses(pool, _mock_embedder())
        assert stats.fallback_path_used == 1


# ──────────────────────────────────────────────────────────────
# Stage B.3 — Evidence accumulation + transition rules
# ──────────────────────────────────────────────────────────────


class TestEvidenceAccumulation:

    @pytest.mark.asyncio
    async def test_confirming_below_threshold_no_transition(self):
        """One match → confirming=1, no transition. Status stays
        speculative; only the count column updates."""
        pool = _StageB_Pool()
        pool.pending_rows = [_pending_row(
            test_predicate=None, evidence_confirming=0,
        )]
        pool.ltm_matches = [{"id": 1, "metadata": None}]

        stats = await hypothesis.auto_ground_hypotheses(pool, _mock_embedder())
        assert stats.confirmed == 0
        assert stats.disputed == 0
        assert stats.accumulated_confirming == 1

        # Evidence count update happened; no status update.
        ev_updates = [c for c in pool.execute_calls
                      if "evidence_confirming" in c[0]]
        assert ev_updates
        status_updates = [c for c in pool.execute_calls
                          if "SET status = $2" in c[0]]
        assert not status_updates

    @pytest.mark.asyncio
    async def test_threshold_crossing_transitions_to_grounded(self, monkeypatch):
        """Crossing HYPOTHESIS_EVIDENCE_THRESHOLD with prior accumulation
        triggers the grounded transition + LTP."""
        monkeypatch.setattr(config.settings, "hypothesis_evidence_threshold", 3)
        monkeypatch.setattr(config.settings, "hypothesis_refutation_threshold", 3)
        pool = _StageB_Pool()
        # Existing 2 confirming + 1 new = 3 → threshold met
        pool.pending_rows = [_pending_row(
            test_predicate=None, evidence_confirming=2, path_edges=[100, 101],
        )]
        pool.ltm_matches = [{"id": 1, "metadata": None}]

        ltp_calls = []
        async def fake_ltp(p, edges, strength=None):
            ltp_calls.append(list(edges))
        import nmem_sym.plasticity
        monkeypatch.setattr(nmem_sym.plasticity, "apply_ltp", fake_ltp)

        stats = await hypothesis.auto_ground_hypotheses(pool, _mock_embedder())
        assert stats.confirmed == 1
        assert stats.disputed == 0
        assert stats.ltp_edges_applied == 2
        assert ltp_calls == [[100, 101]]

    @pytest.mark.asyncio
    async def test_refutation_threshold_transitions_to_disputed(self, monkeypatch):
        """Crossing HYPOTHESIS_REFUTATION_THRESHOLD with refuting
        evidence triggers the disputed transition + LTD on path edges.

        Uses metadata.supports=false as the refutation signal — the
        existing 0.5.4 mechanism repurposed for two-outcome accumulation.
        """
        monkeypatch.setattr(config.settings, "hypothesis_evidence_threshold", 3)
        monkeypatch.setattr(config.settings, "hypothesis_refutation_threshold", 3)
        pool = _StageB_Pool()
        pool.pending_rows = [_pending_row(
            test_predicate={
                "kind": "ltm_observation",
                "anchors": ["X", "Y"],
                "watch_for": "X does not cause Y",
                "polarity": "confirms",
                "ltm_query_hint": "X Y",
            },
            evidence_refuting=2,  # one more refutation will trip the threshold
            path_edges=[200, 201],
        )]
        # An LTM row explicitly marked as refuting.
        pool.ltm_matches = [
            {"id": 99, "metadata": {"supports": False}, "content": "X did NOT cause Y"},
        ]

        ltd_calls = []
        async def fake_ltd(p, edges, strength=None, **kwargs):
            ltd_calls.append(list(edges))
        import nmem_sym.plasticity
        monkeypatch.setattr(nmem_sym.plasticity, "apply_ltd", fake_ltd)

        stats = await hypothesis.auto_ground_hypotheses(pool, _mock_embedder())
        assert stats.confirmed == 0
        assert stats.disputed == 1
        assert stats.ltd_edges_applied == 2
        assert ltd_calls == [[200, 201]]

    @pytest.mark.asyncio
    async def test_refutation_wins_ties(self, monkeypatch):
        """If a single pass would cross both thresholds (e.g. the
        polarity flips during accumulation), refutation wins. The
        surprise is the more informative signal — believe the
        negative."""
        monkeypatch.setattr(config.settings, "hypothesis_evidence_threshold", 3)
        monkeypatch.setattr(config.settings, "hypothesis_refutation_threshold", 3)

        pool = _StageB_Pool()
        # Both counts at 2 → one of each from a single batch crosses both
        pool.pending_rows = [_pending_row(
            test_predicate={
                "kind": "ltm_observation",
                "anchors": ["X", "Y"],
                "watch_for": "X causes Y",
                "polarity": "confirms",
                "ltm_query_hint": "X Y",
            },
            evidence_confirming=2,
            evidence_refuting=2,
            path_edges=[300],
        )]
        pool.ltm_matches = [
            {"id": 1, "metadata": None},                          # confirms
            {"id": 2, "metadata": {"supports": False}},           # refutes
        ]

        ltp_calls = []
        ltd_calls = []
        async def fake_ltp(p, edges, strength=None):
            ltp_calls.append(list(edges))
        async def fake_ltd(p, edges, strength=None, **kwargs):
            ltd_calls.append(list(edges))
        import nmem_sym.plasticity
        monkeypatch.setattr(nmem_sym.plasticity, "apply_ltp", fake_ltp)
        monkeypatch.setattr(nmem_sym.plasticity, "apply_ltd", fake_ltd)

        stats = await hypothesis.auto_ground_hypotheses(pool, _mock_embedder())
        # Refutation wins
        assert stats.disputed == 1
        assert stats.confirmed == 0
        assert ltd_calls == [[300]]
        assert ltp_calls == []


# ──────────────────────────────────────────────────────────────
# Stage B.3b — Evidence dedupe across cycles (codex P1 regression)
# ──────────────────────────────────────────────────────────────


class TestEvidenceDedupe:
    """Codex P1 regression. Without per-row evidence-id tracking, the
    same LTM/edge match counted as +1 on every dreamstate cycle, so
    one observation could cross the N=3 threshold after three cycles
    even though the system saw a single piece of evidence. The
    evidence_ids JSONB column persists the seen-id set; the watcher
    excludes anything in it before counting."""

    @pytest.mark.asyncio
    async def test_already_counted_evidence_not_recounted(self):
        """An LTM match whose ID is already in evidence_ids must NOT
        increment the accumulator. This is the regression — pre-fix,
        the same row would be counted on every pass."""
        pool = _StageB_Pool()
        pool.pending_rows = [_pending_row(
            test_predicate=None,
            evidence_confirming=2,
            # LTM row 700 has been counted on a previous cycle
            evidence_ids=[700],
        )]
        # Same row turns up in the LTM matches again
        pool.ltm_matches = [{"id": 700, "metadata": None}]

        stats = await hypothesis.auto_ground_hypotheses(pool, _mock_embedder())
        # No new evidence — already-seen ID was filtered out
        assert stats.accumulated_confirming == 0
        assert stats.confirmed == 0
        # And no update happened because there was no new evidence
        ev_updates = [c for c in pool.execute_calls
                      if "evidence_confirming" in c[0]]
        assert not ev_updates, (
            "evidence count must not be re-incremented when the only "
            "match is an ID that was already counted on a previous cycle"
        )

    @pytest.mark.asyncio
    async def test_new_id_increments_but_old_id_does_not(self):
        """Mixed batch — one already-seen ID, one new. Only the new
        one counts toward the threshold."""
        pool = _StageB_Pool()
        pool.pending_rows = [_pending_row(
            test_predicate=None,
            evidence_confirming=1,
            evidence_ids=[700],  # 700 already counted
        )]
        pool.ltm_matches = [
            {"id": 700, "metadata": None},  # already seen, filtered
            {"id": 701, "metadata": None},  # new, counted
        ]

        stats = await hypothesis.auto_ground_hypotheses(pool, _mock_embedder())
        assert stats.accumulated_confirming == 1  # only 701 counted

        # Evidence count update happened with the union
        ev_updates = [c for c in pool.execute_calls
                      if "evidence_confirming" in c[0]]
        assert ev_updates
        update_args = ev_updates[0][1]
        # arg 4 is the JSONB evidence_ids
        updated_seen_ids = json.loads(update_args[4])
        assert set(updated_seen_ids) == {700, 701}, (
            "seen-id set must be the union of old + new — old IDs "
            "are persisted forward so future cycles also exclude them"
        )

    @pytest.mark.asyncio
    async def test_repeated_observation_cannot_cross_threshold(self, monkeypatch):
        """End-to-end of the codex P1 regression. A single LTM
        observation, encountered three cycles in a row, must NOT
        ground the hypothesis — that would defeat the whole point of
        the N=3 user lock."""
        monkeypatch.setattr(config.settings, "hypothesis_evidence_threshold", 3)

        # Persist state across cycles by mutating the same row in
        # pending_rows after each pass.
        pool = _StageB_Pool()
        row = _pending_row(
            test_predicate=None,
            evidence_confirming=0,
            evidence_ids=[],
        )
        pool.pending_rows = [row]
        pool.ltm_matches = [{"id": 700, "metadata": None}]  # the same row each time

        # Patch the execute call to mutate our row in-place — the real
        # DB would persist evidence_confirming + evidence_ids; here we
        # mimic that so the next iteration sees the post-update state.
        async def fake_execute(sql, *args):
            pool.execute_calls.append((sql, args))
            if "evidence_confirming" in sql:
                row["evidence_confirming"] = args[1]
                row["evidence_refuting"] = args[2]
                row["evidence_ids"] = json.loads(args[4])
        pool.execute = fake_execute

        # Three cycles
        for _ in range(3):
            stats = await hypothesis.auto_ground_hypotheses(
                pool, _mock_embedder(),
            )

        # After three cycles seeing the same single observation, the
        # hypothesis must still be speculative — only one unique piece
        # of evidence was actually observed.
        assert row["evidence_confirming"] == 1, (
            f"expected 1 (the unique observation counted once), "
            f"got {row['evidence_confirming']}. Codex P1 regression — "
            f"the same observation must not accumulate across cycles."
        )


# ──────────────────────────────────────────────────────────────
# Stage B.4 — Event emission
# ──────────────────────────────────────────────────────────────


class TestEventEmission:

    @pytest.mark.asyncio
    async def test_confirmed_emits_hypothesis_confirmed(self, monkeypatch):
        """On grounded transition, the event_emitter is called with
        'hypothesis.confirmed' and the right payload."""
        monkeypatch.setattr(config.settings, "hypothesis_evidence_threshold", 1)
        pool = _StageB_Pool()
        pool.pending_rows = [_pending_row(
            test_predicate=None, evidence_confirming=0, path_edges=[1],
            id=99, hypothesis_type="path_bridge",
        )]
        pool.ltm_matches = [{"id": 700, "metadata": None}]

        events = []
        async def emitter(name, data):
            events.append((name, data))

        await hypothesis.auto_ground_hypotheses(
            pool, _mock_embedder(), event_emitter=emitter,
        )
        confirmed = [e for e in events if e[0] == "hypothesis.confirmed"]
        assert confirmed, "hypothesis.confirmed must fire on grounding"
        payload = confirmed[0][1]
        assert payload["hypothesis_id"] == 99
        assert payload["hypothesis_type"] == "path_bridge"
        assert 700 in payload["evidence_ids"]

    @pytest.mark.asyncio
    async def test_disputed_emits_hypothesis_disputed(self, monkeypatch):
        monkeypatch.setattr(config.settings, "hypothesis_refutation_threshold", 1)
        pool = _StageB_Pool()
        pool.pending_rows = [_pending_row(
            test_predicate={
                "kind": "ltm_observation", "anchors": ["X", "Y"],
                "watch_for": "X causes Y", "polarity": "confirms",
                "ltm_query_hint": "X Y",
            },
            evidence_refuting=0, path_edges=[1], id=77,
            hypothesis_type="abductive",
        )]
        pool.ltm_matches = [
            {"id": 800, "metadata": {"supports": False}},
        ]

        events = []
        async def emitter(name, data):
            events.append((name, data))

        async def noop_ltd(p, edges, strength=None):
            pass
        import nmem_sym.plasticity
        monkeypatch.setattr(nmem_sym.plasticity, "apply_ltd", noop_ltd)

        await hypothesis.auto_ground_hypotheses(
            pool, _mock_embedder(), event_emitter=emitter,
        )
        disputed = [e for e in events if e[0] == "hypothesis.disputed"]
        assert disputed
        assert disputed[0][1]["hypothesis_id"] == 77
        assert disputed[0][1]["hypothesis_type"] == "abductive"

    @pytest.mark.asyncio
    async def test_event_emitter_none_does_not_crash(self, monkeypatch):
        """Standalone path: SymbolGraph without a bridge has no event
        emitter. The loop must still close — events just aren't fired."""
        monkeypatch.setattr(config.settings, "hypothesis_evidence_threshold", 1)
        pool = _StageB_Pool()
        pool.pending_rows = [_pending_row(
            test_predicate=None, evidence_confirming=0, path_edges=[1],
        )]
        pool.ltm_matches = [{"id": 1, "metadata": None}]
        # event_emitter omitted (None default)
        stats = await hypothesis.auto_ground_hypotheses(
            pool, _mock_embedder(),
        )
        assert stats.confirmed == 1

    @pytest.mark.asyncio
    async def test_event_emitter_failure_is_swallowed(self, monkeypatch):
        """One broken emit must not block the transition."""
        monkeypatch.setattr(config.settings, "hypothesis_evidence_threshold", 1)
        pool = _StageB_Pool()
        pool.pending_rows = [_pending_row(
            test_predicate=None, evidence_confirming=0, path_edges=[1],
        )]
        pool.ltm_matches = [{"id": 1, "metadata": None}]

        async def broken_emit(name, data):
            raise RuntimeError("event bus down")
        stats = await hypothesis.auto_ground_hypotheses(
            pool, _mock_embedder(), event_emitter=broken_emit,
        )
        # Transition succeeds despite emitter failure
        assert stats.confirmed == 1


# ──────────────────────────────────────────────────────────────
# Stage B.5 — Drive event map
# ──────────────────────────────────────────────────────────────


class TestDriveEventMap:
    """The new events must be in EVENT_PRESSURE_MAP with the right
    pressure adjustments so the drive accumulator reacts to closed-loop
    transitions."""

    def test_hypothesis_confirmed_in_event_map(self):
        from nmem_sym.drives import EVENT_PRESSURE_MAP
        assert "hypothesis.confirmed" in EVENT_PRESSURE_MAP
        pressures = dict(EVENT_PRESSURE_MAP["hypothesis.confirmed"])
        # Confirmation should reduce uncertainty (belief solidified)
        assert pressures.get("uncertainty", 0) < 0
        # And signal competence (successful inference)
        assert pressures.get("competence", 0) < 0

    def test_hypothesis_disputed_in_event_map(self):
        from nmem_sym.drives import EVENT_PRESSURE_MAP
        assert "hypothesis.disputed" in EVENT_PRESSURE_MAP
        pressures = dict(EVENT_PRESSURE_MAP["hypothesis.disputed"])
        # Refutation should increase uncertainty (fresh questions)
        assert pressures.get("uncertainty", 0) > 0
        # And signal coherence pressure (graph state misaligned)
        assert pressures.get("coherence", 0) > 0


# ──────────────────────────────────────────────────────────────
# Stage B.6 — hypothesis_stats v06 metrics
# ──────────────────────────────────────────────────────────────


class TestStatsMetrics:
    """The new stats fields are exposed and consistent."""

    @pytest.mark.asyncio
    async def test_hit_rate_v06_is_grounded_over_resolved(self):
        """hit_rate_v06 = grounded / (grounded + disputed). Speculative
        rows don't drag the rate down. The legacy hit_rate stays as-is
        for backwards compatibility."""
        pool = MagicMock()
        # Mock the legacy gradable query
        async def fake_fetch(sql, *args):
            if "GROUP BY status" in sql:
                return [
                    {"status": "speculative", "cnt": 50},
                    {"status": "grounded", "cnt": 10},
                    {"status": "disputed", "cnt": 5},
                ]
            if "GROUP BY hypothesis_type" in sql:
                return [
                    {"hypothesis_type": "path_bridge", "cnt": 40},
                    {"hypothesis_type": "abductive", "cnt": 25},
                ]
            return []

        async def fake_fetchrow(sql, *args):
            if "FILTER (WHERE surprise_level IS DISTINCT FROM 'low')" in sql \
               and "grounded" in sql and "disputed" not in sql:
                # The legacy gradable + grounded query
                return {"gradable": 65, "grounded": 10}
            if "resolved" in sql:
                # The v06 query
                return {
                    "grounded": 20, "disputed": 10, "resolved": 30,
                    "avg_evidence_score": 1.2,
                }
            return None

        pool.fetch = fake_fetch
        pool.fetchrow = fake_fetchrow

        stats = await hypothesis.hypothesis_stats(pool)
        assert stats["hit_rate_v06"] == round(20 / 30, 3)
        assert stats["refutation_rate"] == round(10 / 30, 3)
        assert stats["average_evidence_score"] == 1.2
        assert stats["by_type"] == {"path_bridge": 40, "abductive": 25}
        # Legacy field still works
        assert "hit_rate" in stats

    @pytest.mark.asyncio
    async def test_hit_rate_v06_is_none_below_the_minimum_sample(self):
        """Phase 0 regression guard: 20 grounded / 0 disputed must not report 1.000.

        That is the literal number Michelle reported on 2026-09-20 — a
        "perfect" belief-revision rate from a loop that had never once
        revised a belief, because `disputed` was structurally unreachable.
        A confident rate over a degenerate denominator is worse than no rate.
        """
        pool = MagicMock()

        async def fake_fetch(sql, *args):
            if "GROUP BY status" in sql:
                return [{"status": "grounded", "cnt": 20}]
            return []

        async def fake_fetchrow(sql, *args):
            if "FILTER (WHERE surprise_level IS DISTINCT FROM 'low')" in sql \
               and "grounded" in sql and "disputed" not in sql:
                return {"gradable": 20, "grounded": 20}
            if "resolved" in sql:
                return {"grounded": 20, "disputed": 0, "resolved": 20,
                        "avg_evidence_score": 0.0}
            return None

        pool.fetch = fake_fetch
        pool.fetchrow = fake_fetchrow
        pool.fetchval = AsyncMock(return_value=0)

        from nmem_sym import config as _cfg
        assert _cfg.settings.hypothesis_min_resolved_sample == 20
        # This is Michelle's EXACT live shape on 2026-09-20: 20 grounded,
        # 0 disputed. It clears the sample floor, so a floor alone would let
        # it report a flawless 1.000. It must not: with no refutation ever
        # observed the ratio cannot tell "always right" from "cannot detect
        # wrong", and on this deployment it was demonstrably the latter.
        stats = await hypothesis.hypothesis_stats(pool)
        assert stats["hit_rate_v06"] is None
        assert stats["hit_rate_v06_reason"] == "no_refutation_observed"
        # refutation_rate is NOT suppressed — a zero rate over a real sample
        # is the finding itself, and hiding it would defeat the purpose.
        assert stats["refutation_rate"] == 0.0
        # One verdict short of the floor, it must refuse to answer.
        async def fake_fetchrow_19(sql, *args):
            if "FILTER (WHERE surprise_level IS DISTINCT FROM 'low')" in sql \
               and "grounded" in sql and "disputed" not in sql:
                return {"gradable": 19, "grounded": 19}
            if "resolved" in sql:
                return {"grounded": 19, "disputed": 0, "resolved": 19,
                        "avg_evidence_score": 0.0}
            return None

        pool.fetchrow = fake_fetchrow_19
        stats = await hypothesis.hypothesis_stats(pool)
        assert stats["hit_rate_v06"] is None
        assert stats["hit_rate_v06_reason"] == "insufficient_sample"
        assert stats["refutation_rate"] is None

    @pytest.mark.asyncio
    async def test_pre_0_6_0_schema_degrades_gracefully(self):
        """If the v06 query raises (older schema), the function still
        returns the legacy fields without crashing."""
        pool = MagicMock()

        async def fake_fetch(sql, *args):
            if "GROUP BY status" in sql:
                return [{"status": "grounded", "cnt": 1}]
            if "GROUP BY hypothesis_type" in sql:
                raise Exception("column does not exist")
            return []

        async def fake_fetchrow(sql, *args):
            if "gradable" in sql:
                return {"gradable": 1, "grounded": 1}
            if "resolved" in sql:
                raise Exception("evidence_score column does not exist")
            return None

        pool.fetch = fake_fetch
        pool.fetchrow = fake_fetchrow

        stats = await hypothesis.hypothesis_stats(pool)
        # Falls back gracefully
        # Phase 0: an uncomputable rate is None, never a fabricated 0.0 —
        # 0.0 reads as "this loop never grounds anything", which is a
        # claim we have no basis for on a schema we could not query.
        assert stats["hit_rate_v06"] is None
        assert stats["average_evidence_score"] == 0.0
        assert stats["by_type"] == {}
        # Legacy fields still populated
        assert stats["total"] == 1


# ──────────────────────────────────────────────────────────────
# Stage B.7 — Storage round-trip (HypothesisCandidate fields)
# ──────────────────────────────────────────────────────────────


class TestStorageRoundTrip:
    """The new HypothesisCandidate fields (hypothesis_type,
    test_predicate, surprise_source) round-trip through store_hypotheses
    into the migration-010 columns."""

    @pytest.mark.asyncio
    async def test_store_persists_new_fields(self):
        pool = MagicMock()
        captured: list[tuple] = []

        async def fake_fetchrow(sql, *args):
            captured.append((sql, args))
            return {"id": 42}

        pool.fetchrow = fake_fetchrow

        c = hypothesis.HypothesisCandidate(
            path_node_ids=[1, 2, 3],
            path_labels=["a", "b", "c"],
            path_edge_types=["causes", "enables"],
            path_edge_ids=[10, 20],
            hop_count=2,
            description="hypothesis text",
            novelty_score=0.7,
            plausibility=0.8,
            confidence=0.56,
            hypothesis_type="abductive",
            test_predicate={
                "kind": "ltm_observation",
                "anchors": ["a", "c"],
                "watch_for": "a leads to c",
                "polarity": "confirms",
                "ltm_query_hint": "a c",
            },
            surprise_source={"kind": "prediction_failed", "origin_id": 7},
        )
        await hypothesis.store_hypotheses(pool, [c])

        assert captured
        sql, args = captured[0]
        # Verify the new columns are in the INSERT
        assert "hypothesis_type" in sql
        assert "test_predicate" in sql
        assert "surprise_source" in sql
        # Verify the values flow through (positional args 13/14/15
        # per the INSERT shape)
        assert args[12] == "abductive"
        assert json.loads(args[13])["kind"] == "ltm_observation"
        assert json.loads(args[14])["kind"] == "prediction_failed"

    @pytest.mark.asyncio
    async def test_legacy_candidate_defaults_to_path_bridge(self):
        """Candidates that don't set hypothesis_type get 'path_bridge'
        — matches the migration's DEFAULT and prevents NULL
        hypothesis_type entries."""
        pool = MagicMock()
        captured: list[tuple] = []
        async def fake_fetchrow(sql, *args):
            captured.append(args)
            return {"id": 1}
        pool.fetchrow = fake_fetchrow

        c = hypothesis.HypothesisCandidate(
            path_node_ids=[1, 2],
            path_labels=["a", "b"],
            path_edge_types=["causes"],
            path_edge_ids=[10],
            hop_count=1,
            description="x",
        )
        await hypothesis.store_hypotheses(pool, [c])
        # hypothesis_type column (positional arg index 12)
        assert captured[0][12] == "path_bridge"
        # test_predicate and surprise_source are None (no JSONB)
        assert captured[0][13] is None
        assert captured[0][14] is None
