"""
Diagnostic CLI: `python -m nmem_sym.status`

Prints a human-readable health report by calling bridge.healthcheck()
against an in-process or DB-connected SymbolGraph. Highlights subsystems
that are enabled but not wired, and feedback channels that are empty
despite activity elsewhere — the failure modes named in
.dev-notes/cognitive-behavior-audit.md and .dev-notes/multi-deployment-synthesis.md.

This is the single command that would have caught the issues reported
in D2/D3/D4 on the first deployment, including:

  - "extract drive fires 9x/hr but extractions_completed=0"
  - "total_resolved=0 after 507 self-model snapshots"
  - "uncertainty/integration drives stuck at 0.0"
  - "AnalogyPlugin never instantiated"
  - "stuck in anxiety/avoid mode"

Usage:
    python -m nmem_sym.status                       # connect from env
    python -m nmem_sym.status --db-dsn postgresql://...
    python -m nmem_sym.status --domain healthcare
    python -m nmem_sym.status --json                # raw structured output

See .dev-notes/0.4.2-implementation-plan.md item 5 for the warning rule list.
"""
import argparse
import asyncio
import json
import sys

from nmem_sym import config


# ANSI colour helpers — no external dep so the CLI works in minimal envs.
_USE_COLOR = sys.stdout.isatty()

def _c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _USE_COLOR else text

def green(s):  return _c(s, "32")
def yellow(s): return _c(s, "33")
def red(s):    return _c(s, "31")
def bold(s):   return _c(s, "1")
def dim(s):    return _c(s, "2")


def _check(ok: bool) -> str:
    return green("✓") if ok else red("✗")


def _evaluate_warnings(health: dict) -> list[str]:
    """Produce a list of warning strings based on the same rules in
    .dev-notes/0.4.2-implementation-plan.md item 5.
    """
    warnings: list[str] = []

    # 0.5.5.1: schema preconditions (most important — missing columns
    # cause silent failures on every grounding call). Flag in red because
    # these are showstoppers, not soft warnings.
    for msg in (health.get("schema_warnings") or []):
        warnings.append(red(msg))

    # 1. Subsystem enabled but not wired
    for name, sub in health.get("subsystems", {}).items():
        if sub.get("enabled") and not sub.get("wired"):
            reason = ""
            if sub.get("requires_drives") and not health["subsystems"].get("drives", {}).get("wired"):
                reason = " — requires drives (set NMEM_SYM_DRIVES_ENABLED=1)"
            warnings.append(red(f"{name}: enabled but NOT wired{reason}"))

    # 2. Plugin enabled but not auto-instantiated
    for cls_name in health.get("plugins_pending", []):
        warnings.append(red(
            f"plugin {cls_name}: env flag set but not instantiated — "
            "call `await bridge.initialize_plugins()` after `bridge.connect(mem)`"
        ))

    # 3. Feedback channels empty despite activity
    fc = health.get("feedback_channels", {})
    preds = fc.get("predictions", {})
    if (preds.get("pending") or 0) > 50 and (preds.get("resolved") or 0) == 0:
        warnings.append(yellow(
            f"predictions: {preds['pending']} pending, 0 resolved — "
            "see prediction grounding contract in bringing-the-system-online.md "
            "(use graph.observe_outcome / confirm_prediction / refute_prediction)"
        ))
    # Added 0.4.4: the pattern "PredictionPlugin exploring but pending=0" is
    # exactly the silent-write-failure shape that the PREDICTION_DEADLINE_FACTOR
    # bug produced. If predictions_explored > 0 but pending = resolved = 0, the
    # plugin is generating outcomes that never persist — usually an exception
    # being swallowed inside store_predictions.
    stats = health.get("stats", {})
    if (stats.get("predictions_explored") or 0) > 0 and (
        (preds.get("pending") or 0) + (preds.get("resolved") or 0) == 0
    ):
        warnings.append(red(
            f"predictions: explored={stats['predictions_explored']} but "
            "nothing in symbol_predictions — PredictionPlugin.store_predictions "
            "is silently failing. Check Bridge log for 'Failed to store prediction' "
            "warnings and verify no AttributeError on missing config constants."
        ))

    hyps = fc.get("hypotheses", {})
    if (hyps.get("total") or 0) > 100 and (hyps.get("grounded") or 0) == 0:
        # 0.5.4 made auto-grounding available — refine the warning so
        # the action item is correct depending on whether the feature
        # is enabled. If disabled, suggest enabling it; if enabled,
        # suggest writing observe_hypothesis_evidence calls.
        if config.settings.hypothesis_auto_ground:
            warnings.append(yellow(
                f"hypotheses: {hyps['total']} total, 0 grounded — "
                "auto-grounding is enabled but finds no LTM matches. "
                "Either no LTM evidence is being written for these "
                "hypotheses (use `graph.observe_hypothesis_evidence` "
                "after observing supporting content), or "
                "NMEM_SYM_HYPOTHESIS_GROUNDING_SIMILARITY is too strict "
                "(default 0.6)."
            ))
        else:
            warnings.append(yellow(
                f"hypotheses: {hyps['total']} total, 0 grounded — "
                "auto-grounding is DISABLED. Set "
                "NMEM_SYM_HYPOTHESIS_AUTO_GROUND=1 to enable, or use "
                "`graph.confirm_hypothesis` / `refute_hypothesis` for "
                "explicit grading."
            ))

    plast = fc.get("plasticity", {})
    if (plast.get("hebbian_shortcuts") or 0) > 100 and (plast.get("myelinated") or 0) == 0:
        warnings.append(yellow(
            f"plasticity: {plast['hebbian_shortcuts']} Hebbian shortcuts, 0 myelinated — "
            f"MYELINATION_THRESHOLD={config.MYELINATION_THRESHOLD} may never be reached "
            "in this corpus"
        ))

    # 0.5.0.1: surface the related_to-flood pattern. ASSOCIATIVE_EDGE_TYPES
    # is documented as last-resort; if more than 30% of the graph is
    # associative, the extraction substrate is being starved (pre-0.5.0
    # behaviour, or NMEM_SYM_EXTRACTION_BIAS_CAUSAL=0 set on a deployment
    # where it shouldn't be).
    dist = fc.get("edge_distribution") or {}
    total_edges = dist.get("total") or 0
    if total_edges >= 200:
        assoc_share = (dist.get("associative") or 0) / total_edges
        causal_share = (dist.get("causal") or 0) / total_edges
        if assoc_share > 0.30:
            warnings.append(yellow(
                f"edge distribution: {assoc_share:.0%} associative "
                f"({dist['associative']}/{total_edges}) — substrate is being "
                "starved by `related_to`. Check NMEM_SYM_EXTRACTION_BIAS_CAUSAL=1 "
                "and verify the extraction prompt is the 0.5.0+ causal-bias variant. "
                "See .dev-notes/0.5.0-implementation-plan.md."
            ))
        if total_edges >= 1000 and causal_share < 0.05:
            warnings.append(yellow(
                f"edge distribution: {causal_share:.1%} causal "
                f"({dist['causal']}/{total_edges}) — below 5%. Either the corpus "
                "is genuinely observational (in which case the prompt is "
                "working as designed) or extraction is missing mechanism "
                "content. Check a sample LTM entry against the source text."
            ))
        # 0.5.5: surface the 'other' bucket when it's significant.
        # The deployment artefact showed 'other: 26.95%' which is what
        # this rule catches — without naming the actual edge types
        # leaking into 'other', operators can't tell whether the bucket
        # is custom domain types, proposal-promoted types, or noise.
        other_share = (dist.get("other") or 0) / total_edges
        other_types = dist.get("other_types") or {}
        if other_share > 0.10 and other_types:
            top_other = sorted(other_types.items(), key=lambda kv: kv[1], reverse=True)[:5]
            top_other_str = ", ".join(f"{t}({n})" for t, n in top_other)
            warnings.append(dim(
                f"edge distribution: {other_share:.0%} 'other' "
                f"({dist['other']}/{total_edges}) — types outside the seven "
                f"categorised groups. Top 5: {top_other_str}. "
                "Consider adding these to the appropriate edge-type group "
                "in config.py if they are stable domain extensions."
            ))

    if (fc.get("analogies", {}).get("total") or 0) == 0:
        schemas = fc.get("schemas", {}).get("total") or 0
        if schemas < 30:
            warnings.append(dim(
                f"analogies: 0 — but only {schemas} schemas exist; first collisions "
                "expected around 30-50 schemas (corpus-bound, not broken)"
            ))
        elif schemas >= 30:
            warnings.append(yellow(
                f"analogies: 0 despite {schemas} schemas — schemas may be too "
                "generic (pure edge-type sequences); see "
                ".dev-notes/multi-deployment-synthesis.md analogies section"
            ))

    traces = fc.get("activation_traces", {})
    if (traces.get("total") or 0) == 0:
        warnings.append(yellow(
            "activation_traces: 0 — no observations persisted. Check "
            "NMEM_SYM_TRACE_PERSIST=1 (default) and that graph.activate() is "
            "being called. Procedural memory + self-model gap awareness depend on this."
        ))

    # 4. Stats accounting gap (D2-style)
    stats = health.get("stats", {})
    errs_by = stats.get("errors_by_subsystem", {})
    if errs_by.get("drive_extract", 0) > 5 and stats.get("extractions_completed", 0) == 0:
        warnings.append(red(
            f"drive_extract: {errs_by['drive_extract']} errors, 0 completions — "
            "extraction is failing silently; check vLLM backends + LTM availability"
        ))

    # 5. Stuck-in-anxiety check
    emotion = health["subsystems"].get("emotion", {})
    cur = emotion.get("current", {})
    if cur.get("name") == "anxiety":
        warnings.append(yellow(
            "emotion: currently 'anxiety/avoid' — if this persists across many "
            "ticks, see .dev-notes/cognitive-behavior-audit.md §1 (feedback loop)"
        ))

    return warnings


def _format_human(health: dict) -> str:
    lines: list[str] = []
    lines.append(bold("nmem-sym status"))
    lines.append("=" * 60)
    lines.append(f"connected: {_check(health.get('connected'))}")

    cfg = health.get("bridge_config", {})
    lines.append(f"bridge config: extract={cfg.get('extract_on_ltm_saved')} "
                 f"cluster={cfg.get('cluster_on_full_cycle')} "
                 f"dreamstate={cfg.get('dreamstate_on_nightly')}")

    lines.append("")
    lines.append(bold("Subsystems"))
    lines.append("-" * 60)
    for name, sub in health.get("subsystems", {}).items():
        e = "yes" if sub.get("enabled") else "no"
        w = _check(sub.get("wired"))
        extras = ""
        if name == "emotion" and sub.get("current"):
            cur = sub["current"]
            extras = f"  current={cur.get('name')} ({cur.get('action_tendency','')})"
        lines.append(f"  {name:22} enabled={e:3} wired={w}{extras}")

    lines.append("")
    lines.append(bold("Plugins"))
    lines.append("-" * 60)
    plugins = health.get("plugins", {})
    pending = health.get("plugins_pending", [])
    if not plugins and not pending:
        lines.append(dim("  (none configured)"))
    for name, info in plugins.items():
        lines.append(f"  {name:30} {green('wired')}")
    for cls_name in pending:
        lines.append(f"  {cls_name:30} {red('PENDING')}  (env enabled, not instantiated)")

    lines.append("")
    lines.append(bold("Feedback channels"))
    lines.append("-" * 60)
    fc = health.get("feedback_channels", {})
    for chan, values in fc.items():
        parts = ", ".join(f"{k}={v}" for k, v in values.items())
        lines.append(f"  {chan:22} {parts}")

    lines.append("")
    lines.append(bold("Bridge stats"))
    lines.append("-" * 60)
    stats = health.get("stats", {})
    counters = {
        k: v for k, v in stats.items()
        if not k.startswith("last_") and k != "errors_by_subsystem"
    }
    for k, v in counters.items():
        lines.append(f"  {k:30} {v}")
    if stats.get("errors_by_subsystem"):
        lines.append(f"  {'errors_by_subsystem':30}")
        for sub_name, count in stats["errors_by_subsystem"].items():
            lines.append(f"    {sub_name:30} {count}")

    warnings = _evaluate_warnings(health)
    lines.append("")
    if warnings:
        lines.append(bold("Warnings"))
        lines.append("-" * 60)
        for w in warnings:
            lines.append(f"  • {w}")
    else:
        lines.append(green("No warnings."))

    return "\n".join(lines)


async def _build_and_check(db_dsn: str | None, domain: str | None) -> dict:
    """Open a SymbolGraph + Bridge against the configured DB, run healthcheck, close."""
    from nmem_sym import SymbolGraph
    from nmem_sym.bridge import SymbolBridge

    async with SymbolGraph(db_dsn=db_dsn, domain=domain) as g:
        bridge = SymbolBridge(g)
        # We don't .connect(mem) here — no nmem MemorySystem on this side.
        # initialize_plugins still works because it only needs the graph.
        await bridge.initialize_plugins()
        return await bridge.healthcheck()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnostic status report for nmem-sym.",
    )
    parser.add_argument("--db-dsn", type=str, help="Database DSN")
    parser.add_argument("--domain", type=str, help="Domain hint (loads per-domain canonical edge types)")
    parser.add_argument("--json", action="store_true", help="Emit raw JSON instead of human-readable text")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colour")
    args = parser.parse_args()

    if args.no_color:
        global _USE_COLOR
        _USE_COLOR = False

    health = asyncio.run(_build_and_check(args.db_dsn, args.domain))

    if args.json:
        # Stringify any datetime values for JSON output
        def _enc(o):
            try:
                return o.isoformat()
            except AttributeError:
                return str(o)
        print(json.dumps(health, indent=2, default=_enc))
    else:
        print(_format_human(health))


if __name__ == "__main__":
    main()
