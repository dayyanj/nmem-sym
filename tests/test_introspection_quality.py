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
    from nmem_sym.self_model import _cluster_eligible_sql

    # Anchored on the query itself rather than a character window, which was
    # brittle, and no dead branch.
    idx = _SOURCE.index("top_grounded_fallback")
    window = _SOURCE[_SOURCE.rindex("SELECT id FROM symbol_nodes", 0, idx):idx]
    assert "_cluster_eligible_sql" in window, (
        "the top-N-most-grounded fallback must apply the shared eligibility "
        "fragment INSIDE the LIMIT — a review found that filtering the LIMIT's "
        "result lets ineligible rows spend the budget, so eligible content below "
        "the cutoff never enters clustering at all")
    # And the fragment must actually be the thing that excludes them.
    frag = _cluster_eligible_sql("$1", "$2")
    assert "node_type <> ALL" in frag and "label !~*" in frag


def test_every_cluster_candidate_site_applies_eligibility():
    """Four sites, and a filter is only as good as its least-filtered caller.

    Review finding: excluding inside `cluster_concept_nodes` alone was not enough.
    The resolved-outcome THRESHOLD was counted before exclusion, so enough
    ineligible outcomes selected that branch and suppressed the fallback whose
    input was then emptied; and the fallback's own LIMIT was applied before the
    filter. Every place that COUNTS or LIMITS candidates must use the fragment.
    """
    src = _src("self_model.py")
    # The two clustering queries, the outcome-threshold query, the fallback query.
    assert src.count("_cluster_eligible_sql(") == 5, (
        "expected 4 call sites plus the definition; a new candidate query must "
        f"apply eligibility too (found {src.count('_cluster_eligible_sql(')})")
    threshold = src[src.index("SELECT DISTINCT p.outcome_node_id"):
                    src.index("outcome_ids = [r['id'] for r in outcome_rows]")]
    assert "_cluster_eligible_sql" in threshold, (
        "the outcome threshold must count only clusterable nodes")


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


def _src(module_filename: str) -> str:
    """Source of a shipped module, by file name, WITH COMMENTS BLANKED.

    A review found the first version of these scans could be satisfied by matching
    text in a comment — and this file's comments quote the very SQL they assert on,
    so that was not hypothetical. Comments are blanked IN PLACE rather than removed,
    so line and column positions (and therefore every other assertion here) are
    unaffected.
    """
    import importlib
    import io
    import tokenize
    mod = importlib.import_module("nmem_sym." + module_filename.removesuffix(".py"))
    lines = inspect.getsource(mod).splitlines(keepends=True)
    for tok in tokenize.generate_tokens(io.StringIO("".join(lines)).readline):
        if tok.type != tokenize.COMMENT:
            continue
        row = tok.start[0] - 1
        s, e = tok.start[1], tok.end[1]
        lines[row] = lines[row][:s] + " " * (e - s) + lines[row][e:]
    return "".join(lines)


# ── Goal-keyed fragmentation (item 1) ───────────────────────────────────────

def test_both_clustering_queries_exclude_goal_keyed_labels():
    """Clustering has two branches, and both mint assessment domains.

    The over-ceiling branch is the one that only runs on a large graph — i.e.
    the one a small test graph never exercises — so it is exactly the branch an
    exclusion gets added to only once. Assert on both.
    """
    src = _src("self_model.py")
    body = src[src.index("async def cluster_concept_nodes"):]
    body = body[:body.index("\n    if len(rows) < min_size:")]
    selects = [s for s in body.split("pool.fetch(")[1:]]
    assert len(selects) == 2, f"expected 2 clustering queries, found {len(selects)}"
    for i, s in enumerate(selects):
        assert "_cluster_eligible_sql" in s, (
            f"clustering query #{i} does not apply the shared eligibility "
            f"fragment; its cluster label becomes a self-assessment domain")
        assert "_GOAL_BOOKKEEPING_SQL" in s


def test_the_goal_pattern_catches_bookkeeping_and_spares_world_knowledge():
    """The sparing half matters MORE than the catching half.

    A false positive here does not just over-clean: the node stays in the graph but
    disappears from concept-level competence and coverage assessment, silently. A
    false NEGATIVE only means a goal-keyed assessment keeps being minted, which
    `duplication` now makes visible. So this is anchored and errs toward
    under-exclusion, and the must-spare list includes the two cases a review found
    in the unanchored first version.
    """
    import re
    from nmem_sym.self_model import _GOAL_BOOKKEEPING_SQL
    rx = re.compile(_GOAL_BOOKKEEPING_SQL, re.IGNORECASE)

    for label in [
        "failure of Goal #515", "fulfillment of Goal #102",
        "predicting Goal #37 failure", "pursuit of goal #297",
        "pursued goal #208", "Goal #7", "goal # 88", "the failure of goal #4",
    ]:
        assert rx.search(label), f"must exclude bookkeeping label {label!r}"

    for label in [
        # Found by review in the unanchored version — both real world knowledge.
        "UN Sustainable Development Goal #3",
        "subgoal #7",
        # Numbered project goals belong to the domain, not to the agent.
        "Project Goal #2: reduce latency",
        "goal_priorities", "goals", "the goal of the project",
        "goal setting", "Goalkeeper", "my goal is clarity",
    ]:
        assert not rx.search(label), f"must NOT exclude content label {label!r}"


# ── Duplication metric (item 3) ─────────────────────────────────────────────

def test_duplication_is_measured_on_a_stem_not_on_the_label():
    """The obvious metric reads 1.00 on a graph with 22 rows and 5 assessments.

    Counting distinct labels cannot see any of the three fragmentation families,
    because each family VARIES the label: enrichment appends a different BECAUSE
    clause per row, the metric labels append different parentheses, and the
    goal-keyed assessments carry different goal ids. A metric that reports
    healthy on the graph that motivated the workstream is worse than none.
    """
    src = _src("self_model.py")
    blk = src[src.index("stats['introspection'] = {") - 4000:
              src.index("stats['introspection'] = {")]
    q = blk[blk.rindex("WITH s AS ("):]
    assert "COUNT(DISTINCT (stem, node_type))" in q, (
        "node_type is half the upsert key, so it is part of the identity")
    assert "COUNT(DISTINCT normalized_label)" not in q, (
        "distinct-label counting reported 4.40-worth of duplication as 1.00")
    assert "BECAUSE" in q, "the stem does not collapse enrichment chains"
    assert "goal" in q.lower(), "the stem does not collapse goal ids"
    # The legacy families must come from the ONE shared definition, so the metric
    # and the retention sweep cannot disagree about what a legacy label is.
    assert "legacy_to_canonical_sql" in q, (
        "the stem must reuse the shared legacy definition, not its own copy")


# ── Legacy label sweep (item 2) ─────────────────────────────────────────────

def test_the_legacy_self_label_sweep_archives_and_is_guarded():
    """Hygiene that DELETES is not hygiene, it is data loss.

    These rows carry the agent's observation history. The sweep must archive,
    must require a twin to exist, and must require that twin to be at least as
    grounded — or the row holding the real history is the one retired.
    """
    src = _src("dreamstate.py")
    blk = src[src.index('counts["self_legacy_labels"]'):]
    blk = blk[:blk.index("log.debug")]
    assert "archived = TRUE" in blk and "DELETE" not in blk.upper(), (
        "the sweep must archive, never delete — these rows are the agent's history")
    assert "EXISTS (" in blk, "unguarded: no twin requirement"
    assert "canon.groundedness >= cand.groundedness" in blk, (
        "without this the grounded row can be archived in favour of a fresh one")
    assert "NOT canon.archived" in blk, (
        "an already-archived row must not license archiving another")
    # The identity test must be EQUALITY against a derived label. A prefix test
    # archives a different domain's observation: `…about event` prefixes
    # `…about event_sequence (3 total)`.
    assert "canon.label = cand.canonical" in blk, (
        "the twin test must be equality against the derived canonical label")
    assert "starts_with(" not in blk and "LIKE canon.label" not in blk, (
        "prefix matching does not establish that two rows are the same observation")
    assert "legacy_to_canonical_sql" in blk, (
        "the derivation must come from the shared definition beside the writers")


def test_no_legacy_rule_is_unanchored():
    """An unanchored strip can make the equality guard unsound again.

    Every rule must be anchored — to end-of-string, or to literal template text
    around it. A rule that fires anywhere can map two DIFFERENT domains onto one
    canonical label (a cluster label is LLM-extracted, so a domain ending
    "(128 symbols)" is possible), and then the equality test archives an
    unrelated observation — exactly the class of defect the derivation replaced.
    """
    from nmem_sym.self_model import _LEGACY_METRIC_SUFFIXES
    for pattern, _replacement in _LEGACY_METRIC_SUFFIXES:
        anchored = pattern.endswith('$') or pattern.rstrip().endswith('vs')
        assert anchored, (
            f"{pattern!r} is neither end-anchored nor bounded by template text")


def test_the_derivation_covers_every_pre_fix_template():
    """Read off git history, not guessed — and asserted, so a gap is visible.

    A legacy family with no rule survives forever; two of them did, because they
    were renamed rather than suffix-stripped and no strip could reach them.
    """
    import re
    from nmem_sym.self_model import _LEGACY_METRIC_SUFFIXES, _LEGACY_RENAMES

    # (pre-fix label as written before fcc4417, the label written today)
    pairs = [
        ("I have very few nodes about event (3 total)",
         "I have very few nodes about event"),
        ("My predictions about concept are often wrong (accuracy: 40%)",
         "My predictions about concept are often wrong"),
        ("My predictions about entity are reliable (accuracy: 90%)",
         "My predictions about entity are reliable"),
        ("My accuracy on entity is improving (+23% over last 4 cycles)",
         "My accuracy on entity is improving"),
        ("My accuracy on entity is degrading (-8% over last 11 cycles)",
         "My accuracy on entity is degrading"),
        ("I'm fixated on the curiosity drive — it fired 9 times consecutively",
         "I'm fixated on the curiosity drive"),
        ("I'm neglecting the social drive — pressure was high 4 times but it never fired",
         "I'm neglecting the social drive"),
        ("My attention is skewed toward curiosity — it accounts for 61% of all drive firings",
         "My attention is skewed toward curiosity"),
        ("Agent 'michelle' is strong in a, b (30 total symbols)",
         "Agent 'michelle' is strong in a, b"),
        ("Knowledge is heavily concentrated in agent 'a' (30 symbols) vs 'b' (4 symbols)",
         "Knowledge is heavily concentrated in agent 'a' vs 'b'"),
        # The two RENAMES — no strip can reach these.
        ("My integration bridge has 4 errors",
         "My integration bridge is reporting errors"),
        ("My hypothesis hit rate dropped from 100% to 50%",
         "My hypothesis hit rate is dropping"),
    ]

    def derive(label: str) -> str:
        for pat, rep in _LEGACY_RENAMES:
            if re.search(pat, label):
                return rep
        out = label
        for pat, rep in _LEGACY_METRIC_SUFFIXES:
            out = re.sub(pat, rep, out, count=1)
        return out

    for legacy, canonical in pairs:
        assert derive(legacy) == canonical, (
            f"{legacy!r} derives to {derive(legacy)!r}, expected {canonical!r}")
        # And the canonical form must be STABLE: deriving it again changes nothing,
        # or the sweep would treat today's label as legacy and hunt for a twin.
        assert derive(canonical) == canonical, (
            f"the current label {canonical!r} is itself treated as legacy")
