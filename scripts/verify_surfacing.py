#!/usr/bin/env python3
"""Post-deploy functional check for the embedding-seam fix.

Exercises the exact paths that used to crash with
"object numpy.ndarray can't be used in 'await' expression":
  - SymbolGraph.connect()  -> new embedder dim-probe (proves startup won't break)
  - SymbolGraph.aembed()   -> async embed offload (the line that crashed)
  - SymbolBridge._surface_procedures / _surface_goals (the two warning sources)
  - find_matching_procedures / find_active_goals against the live graph
  - SELF-RETRIEVAL: embed an existing row's own text and confirm it retrieves
    itself at high cosine — proves the query model matches the STORED vectors
    (catches a silent model-mismatch that no crash would reveal).

READ-ONLY: only SELECTs + in-memory embeds. No writes to the graph.

Usage:
  DSN=postgresql://user:pw@host:port/db python scripts/verify_surfacing.py \
      --dsn "$DSN" --domain example-cognition --agent example-agent \
      --query "a plan that worked recently"
"""
import argparse
import asyncio
import os
import sys
import time


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", default=os.environ.get("NMEM_SYM_DB_DSN") or os.environ.get("DSN"))
    ap.add_argument("--domain", default=os.environ.get("NMEM_SYM_DOMAIN"))
    ap.add_argument("--agent", default=None, help="agent_id for owner-scoped goal surfacing")
    ap.add_argument("--query", default="a procedure that worked recently")
    args = ap.parse_args()
    if not args.dsn:
        print("FAIL: no DSN (pass --dsn or set NMEM_SYM_DB_DSN)")
        return 2

    from nmem_sym.api import SymbolGraph
    from nmem_sym.bridge import SymbolBridge
    from nmem_sym.procedural import find_matching_procedures

    ok = True

    def check(label, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {label}{(' — ' + detail) if detail else ''}")

    t0 = time.time()
    g = SymbolGraph(db_dsn=args.dsn, domain=args.domain)
    # connect() runs the NEW dim-probe BEFORE opening the pool. If the injected/
    # default provider produced a non-384 vector this raises here (loud, good).
    await g.connect()
    print(f"\nconnect() OK in {time.time()-t0:.1f}s  embedder={type(g.embedder).__name__}  "
          f"dims={g.embedder.dimensions}")

    # 1) The exact call that used to crash. If the fix regressed this raises.
    emb = await g.aembed(args.query)
    check("aembed() async offload", isinstance(emb, list) and len(emb) == 384,
          f"len={len(emb)}")

    # 2) The two bridge methods that emitted the warnings (fail-open → return "").
    for scope in (None, args.agent):
        bridge = SymbolBridge(g, agent_id=scope)
        proc_ctx = await bridge._surface_procedures(None, args.query)
        goal_ctx = await bridge._surface_goals(None, args.query)
        print(f"  [info] agent_id={scope!r}: procedure_ctx={len(proc_ctx)}B  goal_ctx={len(goal_ctx)}B")

    # 3) Raw query counts (proves data flows, not just no-crash).
    procs = await find_matching_procedures(g.pool, emb, limit=5)
    print(f"  [info] find_matching_procedures('{args.query}') -> {len(procs)} matches")

    # 4) NODE SELF-RETRIEVAL — the decisive model-match proof. A node's `embedding`
    #    is exactly embed(label), so re-embedding that label and searching must
    #    return the SAME node at cosine ~1.0. A low score would mean the query
    #    model no longer matches the stored vectors (a silent, crash-free corruption).
    import json
    nrow = await g.pool.fetchrow(
        "SELECT label FROM symbol_nodes WHERE embedding IS NOT NULL AND label <> '' LIMIT 1")
    if nrow:
        qv = json.dumps(await g.aembed(nrow["label"]))
        hit = await g.pool.fetchrow(
            "SELECT label, 1 - (embedding <=> $1::vector) AS sim "
            "FROM symbol_nodes WHERE embedding IS NOT NULL "
            "ORDER BY embedding <=> $1::vector LIMIT 1", qv)
        check("node self-retrieval (query model matches STORED vectors)",
              hit and hit["sim"] > 0.8,
              f"label {nrow['label']!r} -> nearest {hit['label']!r} sim={hit['sim']:.4f} (want >0.8)")

    # 5) GOAL self-retrieval through the real surfacing function (objective_embedding
    #    == embed(objective)); proves find_active_goals returns the right row.
    grow = await g.pool.fetchrow(
        "SELECT objective FROM symbol_goals WHERE objective_embedding IS NOT NULL "
        "AND status IN ('pending','active','decomposed','pursuing') AND objective <> '' LIMIT 1")
    if grow:
        from nmem_sym.goals import find_active_goals
        found = await find_active_goals(g.pool, await g.aembed(grow["objective"]), limit=3, owner_agent=None)
        hit = any(gg.objective == grow["objective"] for gg in found)
        check("goal self-retrieval via find_active_goals(owner=None)",
              hit, f"probe {grow['objective'][:50]!r} -> {len(found)} goals, self-present={hit}")
    else:
        print("  [skip] no active goals to self-retrieve")

    await g.close()
    print(f"\n{'ALL GOOD — surfacing paths execute end-to-end.' if ok else 'PROBLEMS ABOVE.'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
