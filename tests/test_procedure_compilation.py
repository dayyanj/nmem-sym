"""Procedure-compilation cluster (T023/T024).

T023 — HopSignalTrace now persists node_type/label, so procedural._extract_sequences can build a
       non-empty pattern key. Before, the trace collector dropped node_type → every sequence was
       empty → NO procedure ever compiled from live reasoning (skill library stagnant).
T024 — _promote_to_procedure's reinforce path credits trial/success ONLY for traces/predictions not
       already recorded (the source_*_ids ledgers), so re-reading the overlapping trace window across
       dreamstate cycles no longer inflates counts from dream frequency.
"""
import json
from dataclasses import asdict
from unittest.mock import AsyncMock, patch

import pytest

from nmem_sym import procedural, config
from nmem_sym.self_model_types import HopSignalTrace


# ── T023 ─────────────────────────────────────────────────────────────────────

def test_hopsignaltrace_serializes_node_type_and_label():
    t = HopSignalTrace(node_id=1, hop=0, incoming_signal=0.9, threshold=0.3, margin=0.6,
                       fired=True, node_type="entity", label="metformin")
    d = asdict(t)                          # this is exactly how api.py persists the trace to JSONB
    assert d["node_type"] == "entity"
    assert d["label"] == "metformin"


def test_extract_sequences_builds_pattern_from_node_types():
    # fired entries WITH node_type → a non-empty node_type sequence (the compiler's pattern key)
    trace = {"traces": [
        {"fired": True, "hop": 0, "node_type": "entity"},
        {"fired": True, "hop": 1, "node_type": "concept"},
        {"fired": False, "hop": 1, "node_type": "entity"},   # not fired → ignored
    ]}
    edge_seq, node_seq = procedural._extract_sequences(trace)
    assert node_seq == ["entity", "concept"]
    assert edge_seq == ["entity", "concept"]   # the code keys BOTH on the node-type transition


def test_extract_sequences_empty_without_node_type():
    # a pre-T023 stored trace (no node_type) still deserializes safely → empty (no false pattern)
    trace = {"traces": [{"fired": True, "hop": 0}, {"fired": True, "hop": 1}]}
    assert procedural._extract_sequences(trace) == ([], [])


# ── T024 ─────────────────────────────────────────────────────────────────────

def _group():
    return procedural.PatternGroup(
        edge_type_sequence=["entity", "concept"],
        node_type_sequence=["entity", "concept"],
        trace_ids=[1, 2, 3],                       # 1,2 already recorded; only 3 is new
        query_texts=["q"],
        confidences=[0.9],
        confirmed_prediction_ids=[10, 11],         # 10 already recorded; only 11 is new
    )


def _reinforce_pool(existing):
    captured = {}

    async def execute(sql, *args):
        captured["args"] = args

    pool = AsyncMock()
    pool.fetchrow = AsyncMock(return_value=existing)
    pool.execute = execute
    return pool, captured


@pytest.mark.asyncio
async def test_reinforce_counts_only_new_traces_and_predictions(monkeypatch):
    monkeypatch.setattr(config.settings, "procedure_min_confidence", 0.0)
    existing = {"id": 42, "success_count": 5, "trial_count": 7,
                "source_trace_ids": "[1, 2]", "source_prediction_ids": "[10]"}
    pool, captured = _reinforce_pool(existing)

    with patch.object(procedural, "viz_emit", AsyncMock()):
        result = await procedural._promote_to_procedure(pool, object(), _group())

    assert result == "reinforced"
    # UPDATE args: (id, success_delta, trial_delta, merged_traces, merged_preds, avg_conf)
    _id, succ_delta, trial_delta, traces_json, preds_json, _avg = captured["args"]
    assert trial_delta == 1                         # only trace 3 — NOT 3 (would re-count 1,2)
    assert succ_delta == 1                          # only prediction 11
    assert json.loads(traces_json) == [1, 2, 3]     # ledgers merged (deduped, order-preserving)
    assert json.loads(preds_json) == [10, 11]


@pytest.mark.asyncio
async def test_reinforce_is_a_noop_when_window_fully_overlaps(monkeypatch):
    """Re-reading the SAME traces/predictions a second cycle must add nothing (the core T024 bug)."""
    monkeypatch.setattr(config.settings, "procedure_min_confidence", 0.0)
    existing = {"id": 42, "success_count": 5, "trial_count": 7,
                "source_trace_ids": "[1, 2, 3]", "source_prediction_ids": "[10, 11]"}
    pool, captured = _reinforce_pool(existing)

    with patch.object(procedural, "viz_emit", AsyncMock()):
        await procedural._promote_to_procedure(pool, object(), _group())

    _id, succ_delta, trial_delta, *_ = captured["args"]
    assert trial_delta == 0 and succ_delta == 0     # nothing new → no inflation
