"""Introspection quality — a self-assessment must have a STABLE IDENTITY.

Michelle's introspection is a capability, not contamination: 31.7% of her
hypotheses are introspective-mechanistic, and that channel produced the most
valuable insight this work has surfaced. But its output was being buried under
its own near-duplicates, from one precise cause — EVIDENCE WAS WRITTEN INTO THE
IDENTITY.

`normalized_label` is half the upsert key. Baking a moving metric into the label
(an accuracy, a node count, or a synthesized "BECAUSE: avg LTP 0.13; ..." clause)
changed that key on every snapshot, so:

  * the ON CONFLICT ... groundedness + 1 machinery — already present and correct —
    never matched, and each cycle minted a fresh node instead of deepening one;
  * `synthesize_causal_self_understanding` ORPHANED the assessment it enriched,
    and the next cycle inserted a replacement for it to orphan in turn. Observed
    live on Michelle: ONE canonical row at groundedness 11 beside ELEVEN
    abandoned rows each stuck at 1;
  * the enrichment appended to labels that already carried a clause. The worst
    live label held TWENTY-FOUR "BECAUSE" clauses — and those labels are what
    seed hypothesis generation and get surfaced into the agent's own prompt.

Evidence still matters and is still kept; it lives in `metadata`, refreshed in
place. These tests pin the separation.
"""
import inspect
import re

import pytest

from nmem_sym import self_model


_SOURCE = inspect.getsource(self_model)


# ── identity: no moving metric may appear in a self-node label ──

@pytest.mark.parametrize("pattern,what", [
    (r'label=f"[^"]*accuracy:', "a prediction accuracy"),
    (r'label=f"[^"]*\{count\} total', "a node count"),
    (r'label=f"[^"]*\{prev_hit[^"]*\{curr_hit', "a before/after hit rate"),
    (r'label=f"\{lim\[.label.\]\} BECAUSE', "a synthesized causal clause"),
])
def test_no_moving_metric_is_baked_into_a_label(pattern, what):
    """Every one of these shipped, and each minted a node per snapshot."""
    assert not re.search(pattern, _SOURCE), (
        f"{what} is being written into a self-node label; it belongs in metadata "
        "because normalized_label is half the upsert key")


def test_enrichment_does_not_rewrite_the_identity():
    """The single highest-value line in this fix.

    Rewriting label/normalized_label here broke the assessment's upsert key and
    orphaned it, one row per cycle, while growing the text without bound.
    """
    src = inspect.getsource(self_model.synthesize_causal_self_understanding)
    assert "UPDATE symbol_nodes" in src
    assert "SET label" not in src, "enrichment must not rewrite the label"
    assert "normalized_label =" not in src, "nor the upsert key"
    assert "metadata = COALESCE(metadata" in src, "evidence belongs in metadata"


def test_enrichment_still_computes_and_keeps_the_causal_factors():
    """The factors are what make the introspective hypotheses mechanistic — 31.7%
    of output. Stabilising the identity must not discard them."""
    src = inspect.getsource(self_model.synthesize_causal_self_understanding)
    for factor in ("weak connections", "negative somatic markers",
                   "activation dead ends", "sparse connectivity", "thin coverage"):
        assert factor in src, f"lost the '{factor}' causal factor"
    assert "causal_factors" in src and "because" in src


def test_observation_evidence_is_persisted_to_metadata():
    """Moving the metric out of the label must not lose it."""
    src = inspect.getsource(self_model.record_observations)
    assert "obs_meta" in src
    assert "evidence" in src
    # refreshed on conflict, not only on insert
    assert re.search(r"ON CONFLICT.*?metadata = COALESCE", src, re.S), (
        "metadata must be refreshed when the observation recurs, or the evidence "
        "goes stale the moment the assessment stops being new")


def test_the_dedup_machinery_is_the_thing_that_now_works():
    """The ON CONFLICT clause was always correct; the label change is what lets it
    fire. Assert both halves, so a future label change cannot quietly un-fix it."""
    src = inspect.getsource(self_model.record_observations)
    assert "ON CONFLICT (normalized_label, node_type)" in src
    assert "groundedness = symbol_nodes.groundedness + 1" in src
