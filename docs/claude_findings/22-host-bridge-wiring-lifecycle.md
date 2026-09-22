# 22 — nmem host: bridge wiring, lifecycle & event feeding (Round 4)

Round 4 audits the **nmem host** (`/mnt/nas_projects/apps/nmem`, `src/nmem/agent_core/`) — the
application that drives nmem-sym. Since nmem-sym always runs behind this host, whether cognition
actually closes end-to-end is decided *here*. Findings live in the nmem-sym findings dir for
continuity, but the fixes are in the **nmem** repo.

File: [runtime.py](../../../nmem/src/nmem/agent_core/runtime.py) (`AgentRuntime`), plus
[host.py](../../../nmem/src/nmem/agent_core/host.py), [mcp/server.py](../../../nmem/src/nmem/mcp/server.py).

## Two parallel bridge wirings — know which one is production

There are **two independent implementations** of "construct + wire the bridge and start the drive loop":

| | `AgentRuntime` ([runtime.py:474-640](../../../nmem/src/nmem/agent_core/runtime.py#L474)) | `wire_into_mcp` ([nmem-sym mcp_integration.py](../../src/nmem_sym/mcp_integration.py)) |
|---|---|---|
| entrypoint | `host.py` agent runtime (studio / voice / chat) — **PRODUCTION** | `mcp/server.py` MCP-server lifespan |
| drive loop | fixed `sleep(tick)` poll (`_drive_loop` [L929](../../../nmem/src/nmem/agent_core/runtime.py#L929)) | event-mode `acc.wait_next()` |
| continuity provider | ✅ wired ([L500](../../../nmem/src/nmem/agent_core/runtime.py#L500)) | ❌ |
| control provider (metacog) | ✅ wired ([L502](../../../nmem/src/nmem/agent_core/runtime.py#L502)) | ❌ |
| comms loop (on_intent) | ✅ (gated, [L598-612](../../../nmem/src/nmem/agent_core/runtime.py#L598)) | ❌ |
| prediction plugin | ✅ ([L632-639](../../../nmem/src/nmem/agent_core/runtime.py#L632)) | ❌ |
| goal lifecycle loop | ✅ (gated, [L954](../../../nmem/src/nmem/agent_core/runtime.py#L954)) | ❌ |
| MCP tools | ❌ | ✅ |

They are separate top-level entrypoints, so **no double-tick within one process** — but this is real
feature drift: an **MCP-server-only deployment gets drives + tools but not comms, continuity, metacog
actuation, prediction, or the goal-lifecycle loop.** Judge production against `AgentRuntime`. Worth
consolidating the two onto one wiring so they can't diverge further.

## Findings

### OBSERVATION — MED — the runtime drive loop is a fixed-cadence poll; event-mode efficiency is unused
`_drive_loop` ([runtime.py:929-939](../../../nmem/src/nmem/agent_core/runtime.py#L929)) does
`await bridge.tick_drives(dt=tick); await asyncio.sleep(tick)` unconditionally — it never calls
`acc.wait_next()`. So even with `drives_wake_mode=event`, the host wakes every `drive_tick_seconds`
regardless of projected pressure. Correctness is fine (event-mode `tick_drives` settles lazily to
`now` each call), but the finer event-wake cadence and the `min_maintenance_interval` cap that
`wire_into_mcp` uses are not leveraged. If `drive_tick_seconds` is large, homeostatic latency is coarse
(compounds R3-8 — a slow inline handler already stalls the loop). Low-cost fix: mirror
`wire_into_mcp`'s event-mode branch here.

### OBSERVATION — MED — the goal-lifecycle cutover footgun is live in the host
`_lifecycle_loop` ([runtime.py:954](../../../nmem/src/nmem/agent_core/runtime.py#L954)) is "gated OFF by
default during the co-land" (its own docstring). So by default the **dreamstate-embedded** lifecycle
runs, not this owner-scoped external one — matching R1 doc 06's atomic-cutover footgun
(`goal_lifecycle_external` on the sym side and `goal_lifecycle.loop_enabled` here must flip together, or
`impasse_cycles` double-increments). Two switches in two repos gating one behavior; easy to
half-enable. Recommend a single source of truth + a startup assertion that they agree.

## Checked clean / correctly wired
- **`ltm.saved` feed** is auto-wired via `bridge.connect(mem)` (the bridge subscribes to the memory
  event bus) — the host doesn't need to feed it explicitly; extraction-on-save works.
- **`record_prosody`** IS fed (fire-and-forget, [host.py:442](../../../nmem/src/nmem/agent_core/host.py#L442))
  when the voice host supplies prosody — so the companion attunement channel has real input (when
  attunement is enabled).
- **continuity + control providers** are installed on the production path, so `continuity_inputs` and
  `control_recommendations` are reachable (their *consumption* is doc 26).
- **sym failure is isolated**: graph-disabled / wiring failure logs and continues ("no cognitive
  loops") — a nmem-sym problem can't make the agent unbootable (matches the wire_into_mcp contract).
