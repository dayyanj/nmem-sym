"""Tests for normalize_label v2 (investigation-dedup-analogy-waste.md, Fix A).

The dedup key must collapse morphological variants (case / separators /
whitespace) while PRESERVING digits, decimals, and percentages — because
lexical equality is the safe merge signal and embedding similarity is not.
"""
import pytest

from nmem_sym import config
from nmem_sym.graph import normalize_label


@pytest.fixture(autouse=True)
def _enable_v2(monkeypatch):
    """v2 is opt-in (default off until backfill); these tests exercise v2.
    test_v1_fallback overrides this back to False in its own body."""
    monkeypatch.setattr(config.settings, "normalize_v2", True)


@pytest.mark.parametrize("a,b", [
    # case / separator / whitespace variants MUST collapse to one key
    ("DriveEngine", "drive_engine"),
    ("DriveEngine", "Drive engine"),
    ("drive_engine", "Drive engine"),
    ("AgentDelegation", "agent delegation"),
    ("content_engine", "Content Engine"),
    ("prioritize_outreach_execution", "prioritize outreach execution"),
    ("Pipeline  failure", "pipeline failure"),      # collapsed whitespace
    ("  Trailing space  ", "trailing space"),
])
def test_variants_collapse(a, b):
    assert normalize_label(a) == normalize_label(b)


@pytest.mark.parametrize("a,b", [
    # digit / ID / value differences MUST stay distinct — these are the
    # false-merges embedding similarity produces at >=0.90 that we must avoid.
    ("curiosity_signal_3160", "curiosity_signal_30162"),
    ("dlg-2628", "dlg-2248"),
    ("accuracy: 0%", "accuracy: 1%"),
    ("5%", "5"),
    ("0%", "0"),
    ("-5%", "5%"),                                   # sign must not be stripped
    ("-5", "5"),                                     # negative != positive
    ("7 queued tasks", "3 queued tasks"),
    ("delegation #11858", "delegation #12220"),
    ("1.04", "1 04"),                                # decimal must not split
    # antonyms / negations are lexically distinct — must not collapse
    ("stuck", "not stuck"),
    ("higher average", "lower average"),
])
def test_distinct_stay_distinct(a, b):
    assert normalize_label(a) != normalize_label(b)


def test_expected_canonical_forms():
    assert normalize_label("DriveEngine") == "drive engine"
    assert normalize_label("curiosity_signal_3160") == "curiosity signal 3160"
    assert normalize_label("HTTP/2 Server") == "http 2 server"
    assert normalize_label("0%") == "0%"            # percent preserved


def test_v1_fallback(monkeypatch):
    from nmem_sym import config
    monkeypatch.setattr(config.settings, "normalize_v2", False)
    assert normalize_label("DriveEngine") == "driveengine"   # plain strip().lower()
    assert normalize_label("drive_engine") == "drive_engine"
