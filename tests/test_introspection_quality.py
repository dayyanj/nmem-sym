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
#
# The first version of this test matched `label=f"..."` only, and checked for a
# handful of specific templates. It therefore MISSED two live sites in the same
# file — `label=f"My integration bridge has {bridge['errors']} errors"` and
# `detect_trends`' `label = f"... (+{delta:.0%} over last {len(series)} cycles)"` —
# because one used a different spacing (`label = f`) and neither matched the
# enumerated patterns. A review caught both. This version scans EVERY label
# assignment and rejects any interpolation that looks like a measurement, so a new
# site cannot slip in the same way.

# Capture to the LAST quote on the line, not the first. The earlier `[^"']*`
# stopped at the first apostrophe, so a label containing one — including
# `{bridge['errors']}`, the very site this test was written after — was truncated
# before the metric and slipped through. Four labels in this module evaded it.
_LABEL_ASSIGN = re.compile(r"""label\s*=\s*f?["'](.*)["']""")

# Interpolations that are STABLE identity (a domain, a type, a cluster name) vs
# ones that MOVE (a count, a rate, a delta, a length). Only the latter break the
# upsert key.
_MOVING = re.compile(
    r"\{[^}]*(count|accuracy|delta|len\(|errors|total|_hit|score|avg|rate"
    r"|consecutive|_n\b|times|ratio|pressure)[^}]*\}"
    r"|:\.\d+%|:\.\d+f",
    re.I,
)


def test_no_label_assignment_interpolates_a_moving_metric():
    """Scans every label assignment in the module, not a fixed list of templates."""
    offenders = []
    for line_no, line in enumerate(_SOURCE.splitlines(), 1):
        m = _LABEL_ASSIGN.search(line)
        if not m:
            continue
        if _MOVING.search(m.group(1)):
            offenders.append(f"  self_model.py:{line_no}: {line.strip()}")
    assert not offenders, (
        "these labels interpolate a MOVING metric, which changes normalized_label "
        "(half the upsert key) and mints a node per snapshot instead of deepening "
        "one. Put the value in `data`/`metadata` and keep the label stable:\n"
        + "\n".join(offenders))


@pytest.mark.parametrize("pattern,what", [
    (r'label=f"[^"]*accuracy:', "a prediction accuracy"),
    (r'label=f"[^"]*\{count\} total', "a node count"),
    (r'label=f"[^"]*\{prev_hit[^"]*\{curr_hit', "a before/after hit rate"),
    (r'BECAUSE: \{because_clause\}', "a synthesized causal clause"),
])
def test_specific_regressions_stay_fixed(pattern, what):
    """Each of these shipped and minted a node per snapshot. Kept as named
    regressions alongside the general scan above."""
    assert not re.search(pattern, _SOURCE), (
        f"{what} is back in a self-node label")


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


def test_the_causal_detail_is_read_back_into_the_prompt_AND_the_seed():
    """Moving the factors to metadata is only half the fix.

    Nothing else reads `symbol_nodes.metadata`, so without this the mechanistic
    substance — the whole reason the introspective channel produces useful
    hypotheses — became write-only: present in the database, absent from the
    agent's prompt and from the seed text. Seed VOLUME should drop; seed CONTENT
    must not.
    """
    src = inspect.getsource(self_model.format_self_context)
    assert "metadata->>'because'" in src, "the causal factors must be selected"
    assert "BECAUSE:" in src, "and rendered alongside the label"

    # The PROMPT is only half of it. Hypothesis prompts are built from path
    # labels alone (hypothesis.score_plausibility), and self nodes really do land
    # on those paths — self_model_endpoint_rate exists to count them. Without
    # enriching the seed text too, an introspective seed reads "I struggle with
    # concept predictions" with no mechanism attached, which is the capability
    # this work exists to protect. An earlier version of this test asserted only
    # the prompt and its name claimed both.
    from nmem_sym import hypothesis as H
    seed_src = inspect.getsource(H.score_plausibility)
    assert "self_node_evidence" in seed_src, "seed text must carry the mechanism"
    ev_src = inspect.getsource(H.self_node_evidence)
    assert "metadata ? 'because'" in ev_src and "node_type LIKE 'self%'" in ev_src


def test_cluster_fallback_excludes_self_nodes():
    """A consequence of the identity fix that needed handling.

    The fallback orders by groundedness, and a self-assessment's groundedness now
    climbs every cycle by design (it counts re-observations). Unfiltered, the
    self-model would progressively crowd out the world nodes that
    cluster_concept_nodes needs — and that function excludes SELF_NODE_TYPES
    itself, so the clusters would simply empty out.
    """
    # Anchored on the query itself rather than a character window, which was
    # brittle, and no dead branch.
    idx = _SOURCE.index("top_grounded_fallback")
    window = _SOURCE[_SOURCE.rindex("SELECT id FROM symbol_nodes", 0, idx):idx]
    assert "node_type <> ALL" in window, (
        "the top-N-most-grounded fallback must exclude self_* nodes")


def test_an_obsolete_causal_clause_is_cleared_not_left_asserted():
    """`because` is rendered into the prompt AND the hypothesis seed text.

    If the factors that justified it stop holding, leaving the previous cycle's
    clause attached asserts a mechanism that is no longer supported — precisely
    the "self-reference without falsification" failure this remediation is about.
    """
    src = inspect.getsource(self_model.synthesize_causal_self_understanding)
    assert "- 'because'" in src, "an obsolete causal clause must be cleared"


def test_trend_magnitude_survives_the_label_change():
    """`self_trend` is prompt-surfaced and its delta moves by construction.

    Dropping it from the label was right; dropping it entirely was not —
    `_observe` discards the returned dict and snapshots do not record trends, so
    metadata is the only place it can live.
    """
    src = inspect.getsource(self_model.detect_trends)
    assert "trend_meta" in src
    assert '"delta"' in src and '"window_cycles"' in src
    assert "metadata = COALESCE" in src, "and refreshed on each firing"


def test_provenance_arrays_do_not_grow_forever():
    """A regression the identity fix UNMASKED rather than created.

    `source_ids = source_ids || $n` was bounded only because the enrichment bug
    orphaned the row every cycle. With a stable identity the row lives forever,
    so an append grew it by an entry per cycle — on a hot path that re-reads and
    json.loads the whole array each time. `groundedness` already carries the
    count; the array should carry the CURRENT provenance.
    """
    for fn in (self_model.derive_assessments,
               self_model.synthesize_causal_self_understanding):
        src = inspect.getsource(fn)
        assert "source_ids || " not in src, (
            f"{fn.__name__} appends to source_ids on a now-permanent row")


def test_observation_evidence_is_read_back_into_the_seed():
    """record_observations moved counts/accuracies out of the label into
    metadata.evidence — which nothing read. That is the same write-only
    regression as the assessments', one node type over: the seed text lost the
    numbers with no read-back."""
    src = inspect.getsource(self_model.record_observations)
    # A PROSE summary, not just the raw values: the seed/prompt reader renders
    # `because`, and a bare jsonb blob in key order is not prompt material.
    assert '"because"' in src and "_pairs" in src


def test_stale_clause_sweep_is_as_wide_as_the_write_path():
    """The write path is bounded (LIMIT 10 / salience > 0.2 / must have a domain).
    A clear confined to the rows this pass happens to revisit would leave an
    obsolete mechanism attached to everything outside that window — and both
    format_self_context and self_node_evidence read it regardless."""
    src = inspect.getsource(self_model.synthesize_causal_self_understanding)
    assert "NOT (id = ANY($1::bigint[]))" in src, (
        "the sweep must cover assessments this pass does not revisit")


def test_render_does_not_rechain_a_legacy_clause():
    """034 leaves a legacy ' BECAUSE:'-bearing orphan alone when it has no twin.

    Appending metadata's clause to one would re-create the chained text this
    change removed — at render time, where no migration can reach it.
    """
    src = inspect.getsource(self_model.format_self_context)
    assert 'BECAUSE:" not in' in src


def test_the_limitation_window_is_deterministic():
    """salience saturates at 1.0, so an untied LIMIT rotates between cycles and
    the stale-clause sweep strips/restores a different subset each pass."""
    src = inspect.getsource(self_model.synthesize_causal_self_understanding)
    assert "ORDER BY salience DESC, id" in src
