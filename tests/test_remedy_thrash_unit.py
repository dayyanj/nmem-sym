"""Pure unit tests for the corrected thrash detector's reason normalization + same-way grouping.

These guard the 2026-10 correctness fix: `_is_thrashing` must detect SAME-way repetition, not failure
VOLUME. The old symbol_failures signature-cluster fired on three DIFFERENT failures as readily as three
identical ones (~61% of live trips, per the heuristic audit). The normalization is deliberately
UNDER-merging (the safe direction for a give-up trigger): any differing diagnostic field — including a
digit or a distinguishing suffix — keeps two failures DISTINCT. No DB / DSN needed — pure functions only.
"""
from nmem_sym.remedy import (
    _normalize_reason, _episode_reason_key, _leading_same_run)


# ── _normalize_reason: case + whitespace only; NEVER collapses digits or truncates ──

def test_normalize_case_and_whitespace():
    assert _normalize_reason("  Connection   REFUSED\n") == _normalize_reason("connection refused")


def test_normalize_keeps_digits_distinct():
    # codex P1: HTTP 401 vs 404 vs 500 must NOT merge — meaningful codes are preserved
    assert _normalize_reason("HTTP 401") != _normalize_reason("HTTP 404")
    assert _normalize_reason("exit code 1") != _normalize_reason("exit code 139")


def test_normalize_does_not_truncate():
    # codex P1: a distinguishing suffix after a shared boilerplate prefix must survive
    prefix = "the operation failed because " * 4  # > 80 chars of shared prefix
    assert _normalize_reason(prefix + "connection refused") != _normalize_reason(prefix + "file not found")


def test_normalize_blank():
    assert _normalize_reason("") == ""
    assert _normalize_reason(None) == ""  # type: ignore[arg-type]


# ── _episode_reason_key: composite over diagnostic fields; any differing field splits ──

def test_key_identical_fields_match():
    a = _episode_reason_key("boom", "verif failed", "ran it")
    b = _episode_reason_key("boom", "verif failed", "ran it")
    assert a == b and a != ""


def test_key_differing_verification_splits_generic_outcome():
    # codex P1: identical generic actual_outcome but DIFFERENT verification_reason must stay distinct
    a = _episode_reason_key("", "correlation not significant", "Task completed")
    b = _episode_reason_key("", "schema mismatch", "Task completed")
    assert a != b


def test_key_all_blank_is_empty():
    assert _episode_reason_key("", "", "") == ""
    assert _episode_reason_key(None, "   ", None) == ""  # type: ignore[arg-type]


def test_key_whitespace_only_field_does_not_mask():
    # a whitespace-only field normalizes to '' and does not manufacture sameness with a real one
    assert _episode_reason_key("real error", "  ", "") != _episode_reason_key("other error", "  ", "")


# ── _leading_same_run: contiguous run from the NEWEST failure (keys are newest-first) ──

def test_run_genuine_repeat():
    k = _episode_reason_key("same wall", "", "")
    assert _leading_same_run([k, k, k]) == 3


def test_run_diversity_is_one():
    # THE REGRESSION: three unrelated reasons → leading run is 1 (not 3)
    ks = [_episode_reason_key(r, "", "") for r in
          ("connection refused", "file not found", "permission denied")]
    assert _leading_same_run(ks) == 1


def test_run_http_codes_do_not_merge():
    ks = [_episode_reason_key(r, "", "") for r in ("HTTP 401", "HTTP 404", "HTTP 500")]
    assert _leading_same_run(ks) == 1


def test_run_recent_diversity_breaks_the_run():
    # newest-first: a DIFFERENT most-recent failure (goal trying something new) → run 1, even though an
    # older triple exists. This is the 'stale triple must not flag novelty' fix.
    same = _episode_reason_key("the same repeated failure", "", "")
    diff = _episode_reason_key("a one-off different failure", "", "")
    assert _leading_same_run([diff, same, same, same]) == 1


def test_run_interleaved_breaks():
    # newest-first [A, A, B, A, A] → leading run of A is 2 (the B breaks it), not 4
    a = _episode_reason_key("A", "", "")
    b = _episode_reason_key("B", "", "")
    assert _leading_same_run([a, a, b, a, a]) == 2


def test_run_blank_newest_is_zero():
    real = _episode_reason_key("real", "", "")
    assert _leading_same_run(["", real, real]) == 0   # newest carries no reason → cannot establish


def test_run_empty():
    assert _leading_same_run([]) == 0
