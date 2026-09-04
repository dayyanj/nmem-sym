"""Evidence: a real read-only action executed through the FULL loop, end to end.

A (fake) curiosity drive fires an intent to fetch a real public URL. nmem-act gates it
(read-only → allowed), the real `http_get` actuator performs the network request, and
the outcome is persisted as a `symbol_episodes` row via nmem-sym's
`record_action_outcome` — closing curiosity → gated real action → outcome → episode.

Unlike the unit tests (which stub the network), this exercises a REAL HTTP GET and a
REAL Postgres write. Requires outbound HTTPS + the dev database.

Run (nmem-sym venv), with nmem-act on the path:
  NMEM_SYM_BENCH_DSN=postgresql://nmem:nmem@127.0.0.1:5433/nmem \
  PYTHONPATH=/path/to/nmem-act/src:/path/to/nmem-sym/src \
    python -m benchmarks.real_action_loop  [URL]
"""
import asyncio
import os
import sys
from types import SimpleNamespace

import asyncpg

from nmem_act import (
    AutonomyGate,
    AutonomyLevel,
    ReferenceRunner,
    default_registry,
    make_intent_handler,
)
from nmem_act.actions.web import http_get_action
from nmem_sym.episodes import EPISODES_TABLE_SQL, record_action_outcome


async def main(url: str) -> int:
    dsn = os.environ.get("NMEM_SYM_BENCH_DSN",
                         "postgresql://nmem:nmem@127.0.0.1:5433/nmem")
    base = dsn.rsplit("/", 1)[0]
    db = "real_action_evidence"

    admin = await asyncpg.connect(dsn)
    await admin.execute(f'DROP DATABASE IF EXISTS {db}')
    await admin.execute(f'CREATE DATABASE {db}')
    await admin.close()

    conn = await asyncpg.connect(f"{base}/{db}")
    try:
        await conn.execute(EPISODES_TABLE_SQL)

        # nmem-act side: register the real read-only web actuator; wire the outcome
        # sink to nmem-sym's episode persistence.
        registry = default_registry()
        registry.register(http_get_action())

        async def sink(proposal, outcome):
            await record_action_outcome(
                conn, proposal_id=proposal.id, status=outcome.status.value,
                action_type=proposal.action_type, source=proposal.source,
                actual_outcome=outcome.actual_outcome,
                predicted_outcome=proposal.predicted_outcome,
                utility=outcome.utility.as_dict())

        runner = ReferenceRunner(
            registry, gate=AutonomyGate(AutonomyLevel.READ_ONLY), outcome_sink=sink)
        handle = make_intent_handler(runner)

        # brain fires a curiosity intent
        intent = SimpleNamespace(
            action="http_get", drive_name="novelty", pressure=0.9,
            context={"reason": f"investigate {url}", "target": {"ref": {"url": url}}})
        print(f"drive 'novelty' fires → http_get {url}")
        strength = await handle(intent)

        rows = await conn.fetch(
            "SELECT proposal_id, source, action_type, status, actual_outcome, utility "
            "FROM symbol_episodes")
        print(f"discharge strength : {strength:.3f}")
        print(f"episodes persisted : {len(rows)}")
        for r in rows:
            d = dict(r)
            d["actual_outcome"] = str(d["actual_outcome"])[:90]
            print("  ", d)

        ok = (len(rows) == 1 and rows[0]["status"] == "success"
              and rows[0]["action_type"] == "http_get" and strength == 1.0)
        print("REAL-ACTION LOOP CLOSED ✓" if ok else "LOOP DID NOT CLOSE ✗",
              "(curiosity → gated real HTTP GET → outcome → persisted episode)")
        return 0 if ok else 1
    finally:
        await conn.close()
        admin = await asyncpg.connect(dsn)
        await admin.execute(f'DROP DATABASE IF EXISTS {db}')
        await admin.close()


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "https://example.com"
    raise SystemExit(asyncio.run(main(target)))
