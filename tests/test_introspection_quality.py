"""Introspection quality — a self-assessment must have a STABLE IDENTITY.

Agent_M's introspection is a capability, not contamination: 31.7% of her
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
    live on Agent_M: ONE canonical row at groundedness 11 beside ELEVEN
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
    src = (inspect.getsource(self_model.record_observations)
           + inspect.getsource(self_model.persist_observations))
    assert "obs_meta" in src
    assert "evidence" in src
    # refreshed on conflict, not only on insert
    assert re.search(r"ON CONFLICT.*?metadata = COALESCE", src, re.S), (
        "metadata must be refreshed when the observation recurs, or the evidence "
        "goes stale the moment the assessment stops being new")


def test_the_dedup_machinery_is_the_thing_that_now_works():
    """The ON CONFLICT clause was always correct; the label change is what lets it
    fire. Assert both halves, so a future label change cannot quietly un-fix it."""
    src = (inspect.getsource(self_model.record_observations)
           + inspect.getsource(self_model.persist_observations))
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
    frag = _cluster_eligible_sql("$1")
    assert "node_type <> ALL" in frag
    assert "label !~*" not in frag, (
        "eligibility must not screen by label: excluding a node from clustering "
        "removes it from the cluster's accuracy and can invert an assessment")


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
    src = (inspect.getsource(self_model.record_observations)
           + inspect.getsource(self_model.persist_observations))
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
            f"clustering query #{i} does not apply the shared eligibility fragment")
        # Goal bookkeeping must NOT be filtered out of cluster MEMBERSHIP: that
        # removes it from the cluster's prediction statistics and can flip a
        # limitation into a capability. It is filtered where the DOMAIN is chosen.
        assert "_GOAL_BOOKKEEPING_SQL" not in s, (
            f"clustering query #{i} excludes goal nodes from membership; a review "
            f"showed that changes an assessment's conclusion, not just its presence")


def test_a_goal_label_cannot_represent_a_cluster_but_still_counts():
    """The two halves of the fix, which must not be conflated.

    The DOMAIN must never be goal bookkeeping — that minted one capability and one
    coverage row per goal id. But the NODES must still count toward the cluster's
    prediction statistics, or an exclusion that fires on genuine external-project
    outcomes flips the verdict instead of withholding it.
    """
    src = _src("self_model.py")
    body = src[src.index("async def cluster_concept_nodes"):]
    body = body[:body.index("\n    return clusters")]
    assert "_GOAL_BOOKKEEPING_RE" in body, (
        "the representative label is not screened, so a goal id becomes a domain")
    assert '"node_ids": [m[0] for m in members]' in body, (
        "cluster membership must stay complete — accuracy is computed from it")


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

def test_the_metric_has_no_vacuous_ratio():
    """A metric that cannot report a problem is worse than none.

    `COUNT(DISTINCT normalized_label)` is guaranteed 1.0 by the partial unique
    index, so a duplication ratio built on it reads healthy on every possible
    graph — the same failure as the 1.00 that started this workstream, reached
    from the opposite direction. What the key cannot prevent is reported instead.
    """
    src = _src("self_model.py")
    blk = src[src.index("stats['introspection'] = {") - 3000:
              src.index("stats['introspection'] = {") + 900]
    assert "'duplication'" not in blk, (
        "the duplication ratio is back; the unique index makes it always 1.0")
    for needed in ("contradictions", "legacy"):
        assert needed in blk, f"the metric no longer reports {needed}"
    assert "regexp_replace" not in blk, (
        "prose parsing is back in the metric")


# ── Legacy label sweep (item 2) ─────────────────────────────────────────────

def test_retention_contains_no_label_shaped_archival_of_self_nodes():
    """Two sweeps were removed from here. Neither may come back quietly.

    Both tried to establish "these two rows are the same observation" from label
    shape — one on the metric suffix, one on the recorded cluster domain — and
    neither can, because both signals are unconstrained interpolations. The
    behavioural regression lives in test_phase0_sql_is_valid.py; this is the
    cheap source-level guard that catches a reintroduction under a new name.
    """
    src = _src("dreamstate.py")
    body = src[src.index("async def run_retention"):]
    body = body[:body.index("\n# ") if "\n# " in body else len(body)]
    for forbidden, why in [
        ("starts_with(", "prefix matching does not establish observation identity"),
        ("regexp_replace", "a label-shaped rule must not drive archival"),
        ("jsonb_array_elements(source_ids)", "the recorded domain cannot prove bookkeeping provenance"),
    ]:
        assert forbidden not in body, f"{forbidden} is back in run_retention — {why}"
    # And no UPDATE ... archived may key off a self-node label pattern.
    for node_type in ("self_observation", "self_trend", "self_capability",
                      "self_coverage", "self_limitation"):
        assert node_type not in body, (
            f"run_retention references {node_type}; self-model rows are retired by "
            f"an operator after review, not by a label heuristic")




# ── Structural identity ─────────────────────────────────────────────────────

def test_every_persisted_self_node_declares_a_kind():
    """Exhaustive by AST, because enumerating writers by regex has failed here.

    A regex scan of this module missed four producers (somatic, concern,
    reliability, counterfactual) purely because they write `label=(` with the
    f-string on the next line. Identity is not something to enumerate by pattern:
    walk the tree, find every SelfObservation/SelfAssessment construction inside
    a function that PERSISTS, and require a kind on each.
    """
    import ast
    import inspect as _inspect
    from nmem_sym import self_model as SM

    tree = ast.parse(_inspect.getsource(SM))
    src_all = _inspect.getsource(SM)
    bodies = {n.name: (ast.get_source_segment(src_all, n) or "")
              for n in ast.walk(tree)
              if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    # A producer persists if it writes, OR calls something that writes. The
    # observation path gained that indirection when the identity boundary was
    # split out, and a test that only looked for the INSERT silently stopped
    # covering the five observation producers.
    writes = {k for k, v in bodies.items() if "INSERT INTO symbol_nodes" in v}
    persisting = set(writes)
    for _ in range(3):
        persisting |= {k for k, v in bodies.items()
                       if any(f"{w}(" in v for w in persisting)}
    assert {"record_observations", "derive_assessments"} <= persisting, (
        f"the set of persisting producers moved: {sorted(persisting)}")

    def owner(node):
        best = None
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                    and n.lineno <= node.lineno <= (n.end_lineno or n.lineno) \
                    and (best is None or n.lineno > best.lineno):
                best = n
        return best.name if best else "?"

    missing = []
    for n in ast.walk(tree):
        if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id in ("SelfObservation", "SelfAssessment")):
            continue
        if owner(n) not in persisting:
            continue                      # built for drive pressure, never stored
        kinds = [k for k in n.keywords if k.arg == "kind"]
        if not kinds or (isinstance(kinds[0].value, ast.Constant)
                         and not kinds[0].value.value):
            missing.append(f"{owner(n)}:{n.lineno}")
    assert not missing, (
        f"persisted self nodes with no declared kind: {missing}. Without one the "
        f"row keys on '' and collides with every other kindless row.")


def test_the_kind_is_the_question_not_the_answer():
    """Two answers to one question must share an identity.

    "often wrong" and "reliable" are answers to `prediction_accuracy`; "dense" and
    "sparse" to `coverage`. If each answer had its own kind, a domain flipping its
    answer would mint a rival row and orphan the old one — the original bug, in
    miniature, reintroduced by the fix for it.

    Scoped to the PERSISTING producers. A first version searched the module text
    and matched inside `promote_observations`, which builds the same phrases but
    never writes a row — the same mistake as enumerating writers by regex.
    """
    import ast

    # Comments blanked: a first version matched "dense knowledge about black hole
    # thermodynamics" inside a docstring-adjacent comment. Blanking preserves
    # positions, so the AST offsets still line up.
    src = _src("self_model.py")
    tree = ast.parse(src)
    allb = {n.name: (ast.get_source_segment(src, n) or "")
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    writes = {k for k, v in allb.items() if "INSERT INTO symbol_nodes" in v}
    persisting = set(writes)
    for _ in range(3):
        persisting |= {k for k, v in allb.items()
                       if any(f"{w}(" in v for w in persisting)}
    # reality_test_prediction_beliefs (Phase E) is a CORRECTOR, not a snapshot producer: it READS the
    # "are often wrong"/"struggle" phrases in a SQL ILIKE scan and writes the POSITIVE via
    # self_identity('prediction_accuracy', ...) (the shared kind, just not the literal kind='...' this
    # text-guard looks for). It respects the one-question-one-kind rule; exclude it from the phrase scan.
    persisting.discard("reality_test_prediction_beliefs")
    bodies = {k: allb[k] for k in persisting}
    assert bodies, "found no persisting producers to check"
    joined = "\n".join(bodies.values())

    for a, b, kind in [
        ('are often wrong', 'are reliable', 'prediction_accuracy'),
        ('dense knowledge about', 'sparse coverage of', 'coverage'),
        ("I'm good at predicting", 'I struggle with', 'prediction_skill'),
    ]:
        for phrase in (a, b):
            assert phrase in joined, f"{phrase!r} is no longer written by a persister"
            i = 0
            while (i := joined.find(phrase, i)) != -1:
                assert f"kind='{kind}'" in joined[i:i + 300], (
                    f"{phrase!r} at offset {i} does not declare kind={kind!r}; "
                    f"an answer must not have its own identity")
                i += 1


def test_the_label_is_refreshed_because_it_is_no_longer_the_identity():
    """The line that could not exist before.

    While the label WAS the key, updating it on conflict was impossible — it
    changed the thing being matched. Now it is a rendering of current evidence and
    must be refreshed, or the prose freezes at whatever the first cycle said.
    """
    src = _src("self_model.py")
    upserts = src.count("INSERT INTO symbol_nodes")
    refreshes = src.count("label = $1,")
    # 4 since Phase E: the 3 snapshot upserts + reality_test_prediction_beliefs' calibrated-positive
    # upsert (also refreshes label/embedding/provenance on conflict).
    assert upserts == 4, f"expected 4 self-node upserts, found {upserts}"
    assert refreshes == 4, (
        f"{refreshes} of {upserts} upserts refresh the label; a stale rendering "
        f"is what the agent reads in its own prompt")


def test_no_self_upsert_keys_on_normalized_prose():
    """The regression that would undo the whole refactor."""
    src = _src("self_model.py")
    assert "normalize_label(obs.label)" not in src
    assert "normalize_label(assessment.label)" not in src
    assert "normalize_label(label)" not in src, (
        "a self upsert is keying on normalized prose again; every evidence "
        "update would once more be an identity change")
    for expected in ("obs.identity()", "assessment.identity()",
                     "self_identity('accuracy_trend'"):
        assert expected in src, f"{expected} missing — an upsert lost its identity"


def test_no_display_path_reads_a_structural_key():
    """Self keys must never reach a person.

    I fixed `bridge.py` and claimed it was the only display reader of
    `normalized_label`. A review showed it was not: relational surface and
    consolidator read it too, and `conflict_event_kwargs` has no node-type filter,
    so a grounded conflict with a self-node counterpart reaches them. They would
    have rendered "self:coverage:entity".
    """
    import inspect as _inspect
    import importlib

    offenders = []
    for mod_name in ("relational_surface", "relational_consolidator", "bridge",
                     "relational_producers"):
        mod = importlib.import_module(f"nmem_sym.{mod_name}")
        src = _inspect.getsource(mod)
        for i, line in enumerate(src.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith(("--", "#")):
                continue
            if "normalized_label AS label" in line and "COALESCE" not in line:
                offenders.append(f"{mod_name}:{i}")
            if 'nrow["normalized_label"]' in line:
                offenders.append(f"{mod_name}:{i}")
    assert not offenders, (
        f"these render a normalized key as display text: {offenders}. Self nodes "
        f"key structurally, so this surfaces 'self:<kind>:<scope>:<subject>'.")


def test_the_identity_refuses_a_subject_without_a_scope():
    """A subject with no scope is the collision the review demonstrated.

    `domain` is either a world node_type or a concept-cluster label, and the same
    text can be both: 100 nodes of type `concept` give "dense knowledge about
    concept" from the type path while a five-node cluster named "concept" gives
    "sparse coverage of concept" from the cluster path. Without a discriminator
    they share a key and the second silently overwrites the first.
    """
    import pytest as _pytest
    from nmem_sym.self_model import (
        self_identity, SCOPE_TYPE, SCOPE_CLUSTER)

    assert self_identity('coverage', 'concept', SCOPE_TYPE) \
        != self_identity('coverage', 'concept', SCOPE_CLUSTER), (
        "the two scopes must not collide — that is the whole point")

    with _pytest.raises(ValueError):
        self_identity('coverage', 'concept')          # no scope
    with _pytest.raises(ValueError):
        self_identity('coverage', 'concept', 'nonsense')
    with _pytest.raises(ValueError):
        self_identity('')                              # no kind

    # A singleton needs no subject and is explicitly agent-scoped.
    assert self_identity('bridge_errors').endswith(':agent')
