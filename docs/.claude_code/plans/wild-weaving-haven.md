# The Doctor — fleet diagnostician agent: deployment plan

## Context

Michelle, DJ-AI and Timmy are three live nmem-studio agents. There is no agent whose
job is to understand the **nmem system itself** — how the evolving code across the
`nmem-*` repos behaves, and how that code expresses itself as behaviour (and
pathologies) in the running agents. Today that diagnostic work is done by hand by
Dayyan (the architect) with Claude Code sessions.

The **Doctor** is a fourth nmem-studio agent whose purpose is to:
1. Understand its place and purpose — the fleet's diagnostician serving the architect.
2. Learn and maintain a living model of the nmem stack (code → outcomes in the agents).
3. Diagnose the other three agents' shortcomings and turn those into **recommendations to Dayyan** for nmem improvements.
4. Surface bugs / improvement areas in the nmem codebase itself.

It runs on the **DJ-AI host (192.168.68.11)** alongside DJ-AI-v2 and Timmy, needs **no
sandbox and no vision** (it reasons over code and data, it doesn't drive a desktop),
and uses the **under-utilised DJ-AI-host vLLM** — the Qwen MoE `Qwen3-30B-A3B-AWQ` at
`http://192.168.68.11:8100/v1` (confirmed idle 2026-10-03 — Michelle moved OFF it to a
local Gemma `gemma-4-26B-A4B` on dj-ai-03/`192.168.68.54:8003`; Timmy + DJ-AI are on the
68.68:8001 `Qwen3.8-27B`). It is reachable remotely at
**doctor.dj-ai.ai** with Dayyan as the single user ("The Architect").

Intended outcome: a self-contained `apps/doctor-ai/` stack, modelled on `DJ-AI-v2`,
that boots straight into agent mode, continuously studies the repos + the three agents'
databases read-only, and proactively writes diagnosis → recommendation threads for Dayyan.

### Confirmed design decisions (from the architect)
- **DB access:** read-only Postgres role + **SSH tunnels** to each agent's DB.
- **Code tools:** **autonomous script-running** allowed (tiered autonomy allow-list, workspace-confined).
- **Peer comms:** ask-peer enabled but **T131 cooldown-guarded** (no re-send loop).

---

## Architecture at a glance

| Piece | Choice |
|---|---|
| Base | `dayyanj/nmem-studio:latest` appliance image (same as DJ/Timmy) |
| New repo | `apps/doctor-ai/` — mirrors `apps/DJ-AI-v2/` layout |
| Host | DJ-AI host `192.168.68.11` |
| Ports | studio `39400`, viz `35176` (distinct from DJ 19400/15176 & Timmy 29400/25176) |
| Brain | under-utilised DJ-AI-host MoE `http://192.168.68.11:8100/v1` (`Qwen3-30B-A3B-AWQ`), `vision:false` |
| Omitted | no `sandbox` service, no `computer_use`, no nmem-identity, no nmem-sym-sensor |
| DB in this stack | its own `postgres` (pgvector) for the Doctor's OWN memory (`agent_nmem`) |
| Cross-agent DBs | **read-only**, via an `autossh` tunnel sidecar → each agent's PG (RO role) |
| Edge | `doctor.dj-ai.ai` site block on the dj-ai-03 Caddy edge |

Four genuinely new pieces beyond "clone DJ-AI-v2": (A) read-only cross-agent DB access,
(B) a custom Doctor tool package, (C) a 4th hive member, (D) the edge site. Everything
else is reuse.

---

## 1. New repo layout — `apps/doctor-ai/`

Mirror `apps/DJ-AI-v2/` (the closest template — already read-only project tools, LAN
Qwen brain, peer exchange, no GPU):

```
apps/doctor-ai/
  docker-compose.yml                 # studio + postgres + viz + redis + db-tunnel (no sandbox)
  docker-compose.override.yml        # host-local: NAS editable lib mounts + host/infra env  (gitignored)
  .env                               # STUDIO_BIND, host ports
  scripts/initdb/01-create-dbs.sql   # create agent_nmem + pgvector (copy DJ's)
  scripts/ingest_stack_docs.py       # pre-seed nmem-* READMEs/CHANGELOGs/docs (adapt DJ's ingest_founder_docs.py)
  service/                           # bespoke Doctor tools (the diagnostic package)
    __init__.py
    actor_plugins/doctor_diagnostics.py
    agents/db.py  agents/config.py  agents/diagnostics.py
  agent/doctor/
    agent.yaml  persona.yaml  capabilities.env  hive.yaml
    secrets.env.example  secrets.env (off-repo)  doctor.key.json (off-repo)
```

---

## 2. The stack — `docker-compose.yml` + override

Start from `apps/DJ-AI-v2/docker-compose.yml` and:
- **Drop** the `sandbox` service and its `profiles: ["perception"]` block, `sandbox_artifacts` volume.
- Keep `studio`, `postgres`, `viz`, `redis`.
- Ports: `STUDIO_HOST_PORT=39400`, `VIZ_HOST_PORT=35176`.
- viz: `NMEM_VIZ_AGENT_ID: doctor`, `NMEM_VIZ_TITLE: "Doctor · brain"`, public URL `https://doctor.dj-ai.ai/brain/`.
- **Add** a `db-tunnel` service (autossh) — see §4.

`docker-compose.override.yml` (gitignored, host-local — copy DJ's and keep the NAS
editable library mounts verbatim: `nmem`, `nmem-act`, `nmem-identity`, `nmem-sym`,
`nmem-sym-sensor`, flat `nmem-exchange`). Carry the Doctor's infra env here (auth, viz
public URLs) and the extra read-only mounts:
- `/mnt/nas_projects:/projects:ro` — whole NAS tree for read-only code tools (same as DJ).
- Per-agent **config** dirs mounted read-only for the `agent_config` tool (NOT via `/projects`, because the `.env` denylist blocks `capabilities.env`):
  - `/mnt/nas_projects/apps/michelle-ai/config:/agent-configs/michelle:ro`
  - `/mnt/nas_projects/apps/timmy-ai/agent/timmy:/agent-configs/timmy:ro`
  - `/mnt/nas_projects/apps/DJ-AI-v2/agent/djai:/agent-configs/djai:ro`
- `./service:/opt/doctor-tools/service:ro` + `PYTHONPATH=/opt/doctor-tools` (DJ's pattern).

---

## 3. Agent seed — `agent/doctor/`

**`agent.yaml`** (from `DJ-AI-v2/agent/djai/agent.yaml`):
- `db.env_key: DOCTOR_DB_DSN_ASYNC`, `config_key: doctor`.
- `backends.brain`: the DJ-AI-host MoE `http://192.168.68.11:8100/v1`, `model: Qwen3-30B-A3B-AWQ`, `family: qwen`, **`vision: false`**, `reasoning_effort: high` (diagnosis benefits from deeper reasoning). Chosen to load the under-utilised 68.11 box, not the 68.68 brain Timmy + DJ already share.
- `symbol_graph`: `domain: "systems diagnosis & cognitive-architecture analysis"` (its own domain — wrong value orphans the graph); point `vllm_backends` at the same `http://192.168.68.11:8100/v1` so triple extraction also rides the under-utilised box.
- `pursuit.enabled: true` (interval 300s), `goal_lifecycle.loop_enabled: true`.
- `autonomy`: **tiered** (see §6).
- **No** `computer_use` block, **no** `actors.plugins_dir` pointing at a sandbox — set `actors.plugins_dir: /opt/doctor-tools/service/actor_plugins`.
- `hive`: identity `doctor`, keyfile `doctor.key.json`, `delegation.accepts: [ask]`.
- `directory.enabled: true` (capability-card discovery, read-only).

**`persona.yaml`** (from DJ's) — this is Goal 1 ("place and purpose"):
- `objectives` mapped to the four goals (world_model of the stack; diagnose agents; build recommendations; surface codebase issues), **plus one long-term objective:**
  `[graduation, "Learn everything required to graduate from DIAGNOSTICIAN to SURGEON of the nmem stack — what it would take to safely flip agent flags, restart services, and write to the other agents. Study the deploy/restart machinery, the autonomy/approval gates, and each mutation's blast radius; accumulate the evidence and safeguards that would justify that trust. You are NOT a surgeon yet — this is a standing study goal, not a licence to act."]` (low priority, read-only — produces recommendations toward a future Phase 2, never mutations now).
- `world_seed_topics` → `drive_intent` goals the pursuit loop actuates (e.g. "keep a current model of each nmem-* repo and what it does"; "for each agent, maintain a live read of its goal/drive/hypothesis health").
- `baseline_kb` (SHARED tier, grounding=confirmed): who the Doctor is, who Dayyan is ("The Architect"), the fleet (the three agents + roles, lifted from `hive.yaml` blurbs), the nmem-suite table (from `nmem-exchange/README.md`), and the rule *"you diagnose and recommend; you never mutate another agent."*

**`hive.yaml`** — the 4-member descriptor (see §8, keys must match across all agents).

**`secrets.env`** (off-repo) — DSNs + keys (see §4): `DOCTOR_DB_DSN_ASYNC`,
`NMEX_REDIS_URL`, and the three read-only tunnel DSNs
`MICHELLE_DB_DSN_RO` / `TIMMY_DB_DSN_RO` / `DJAI_DB_DSN_RO`.

---

## 4. Read-only cross-agent DB access (the crux)

**(a) Read-only role in each agent's Postgres.** Add a migration-style SQL run against
each live DB (and append to each agent's `scripts/initdb/01-create-dbs.sql` for future
rebuilds):
```sql
CREATE ROLE doctor_ro LOGIN PASSWORD '<per-agent-secret>';
GRANT CONNECT ON DATABASE agent_nmem TO doctor_ro;
\connect agent_nmem
GRANT USAGE ON SCHEMA public TO doctor_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO doctor_ro;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO doctor_ro;
ALTER ROLE doctor_ro SET default_transaction_read_only = on;   -- hard read-only, the real safety boundary
```
This is the safety boundary — even if a query tried to write, the role can't.

**(b) Publish each agent's Postgres on host loopback** (currently none are published).
Add to each agent's compose `postgres` service:
- Michelle (dj-ai-03): `127.0.0.1:55432:5432`
- Timmy (68.11): `127.0.0.1:55433:5432`
- DJ-AI-v2 (68.11): `127.0.0.1:55434:5432`

**(c) `db-tunnel` autossh sidecar** in the Doctor stack — maintains three persistent
SSH tunnels to the published loopback ports and re-exposes them on the compose network
as `db-tunnel:15432/15433/15434`:
- `db-tunnel:15432` → dj-ai-03 `127.0.0.1:55432` (Michelle, cross-host)
- `db-tunnel:15433` → 68.11 `127.0.0.1:55433` (Timmy, same host via its SSH)
- `db-tunnel:15434` → 68.11 `127.0.0.1:55434` (DJ-AI-v2)

Needs a dedicated Doctor SSH keypair authorized (forced-command / tunnel-only, ideally)
on dj-ai-03 and the DJ-AI host. Mount the private key read-only into the sidecar.

**(d) DSNs** in `secrets.env` point at the tunnel endpoints, e.g.
`MICHELLE_DB_DSN_RO=postgresql://doctor_ro:<pw>@db-tunnel:15432/agent_nmem`.

Both the custom tools (studio process) and the autonomous diagnostic scripts connect
here. Three independent guards: tunnel-only SSH key, `doctor_ro` SELECT-only +
`default_transaction_read_only`, and a LAN firewall.

---

## 5. Custom Doctor tool package — `service/`

Mirror `DJ-AI-v2/service/` (the `actor_plugins/spwig_web_index.py` + `web_index/`
pattern: a `register(reg)` plugin loaded via `actors.plugins_dir`, backed by a helper
module). All actions are `CapabilityClass.READ_ONLY` so they run in both autonomous
pursuit and chat. Reuse `nmem/src/nmem/agent_core/hive_doctor.py` for exchange health.

`actor_plugins/doctor_diagnostics.py` registers:
- **`fleet_agents`** — list the three agents (id, role, host, DB, viz link) from a small static descriptor + hive.yaml.
- **`agent_config`** — read a named agent's `capabilities.env` / `agent.yaml` / `persona.yaml` from `/agent-configs/<id>` and return enabled-vs-disabled flags. (Needed because `project_*` tools' `_SECRET_RE` in [project_tools.py:115](nmem/src/nmem/agent_core/project_tools.py#L115) blocks every `*.env`.)
- **`agent_db`** — run a **read-only** `SELECT` against a named agent's DB via the RO DSN (asyncpg). Validate statement is read-only (defence in depth on top of the role).
- **High-level diagnostics** built on `agent_db`, each encoding a known finding so the Doctor starts useful (see `~/.claude` fleet memories): `agent_health`, `goal_backlog`, `stranded_parents` (Bucket-5 rollup leak), `drive_discharge`, `fixation_scan`, `giveup_scan` (T132 auth-confab).

Scripts the Doctor writes autonomously live in its workspace (§6) and can `import` this
package or use the RO DSNs from env.

---

## 6. Flags — `capabilities.env` + autonomy

Start from DJ-AI-v2's `capabilities.env` (the proven-booting agent-core baseline with
the full cognitive suite: drives, concerns, hypotheses, prediction, schemas, analogy,
procedures, skills, self-model, consolidation). Then set the **Doctor-specific** surface:

**Read-only code + web (studio env / override):**
- `NMEM_PROJECT_ROOTS=/projects` — read-only file tools over the NAS.
- `NMEM_WEB_FETCH_ENABLED=1` — read public nmem docs/GitHub (open web is otherwise blocked).

**Coding tools (for writing & running diagnostic scripts):**
- `NMEM_CHAT_TOOLS_ENABLED=1` — enables the tool loop + the mutating code-tool gate.
- `NMEM_CODE_SHELL_ENABLED=1`, `NMEM_CODE_EDIT_ENABLED=1`, `NMEM_CODE_TESTS_ENABLED=1`, `NMEM_CODE_GIT_ENABLED=1` (git **read**).
- `NMEM_CODE_GIT_WRITE_ENABLED` left **off** (no commits).
- `NMEM_CODE_WORKSPACE=/data/doctor/workspace` — the ONLY writable root; repos stay `/projects:ro`.
- `NMEM_CODE_SHELL_NETWORK=1` — required so scripts can reach the DB tunnels (asyncpg/psql). Egress is firewall-limited to the tunnels + Qwen (documented tradeoff — see risks).

**Peer exchange (cooldown-guarded, per T131):**
- `NMEM_CHAT_TOOLS_ENABLED=1` (also enables `list_peers`/`ask_peer`/`agent_search`/`agent_profile`).
- `NMEM_PEER_SINGLE_USER=1` (single owner = Dayyan).
- `NMEM_SYM_COMMUNICATION_DRIVE_ENABLED=true`.
- `NMEM_SYM_DRIVES_COMMS_INTENT_NO_GOAL=1` + `NMEM_SYM_DRIVES_SOCIAL_THREAD_COOLDOWN_HOURS=6` (the exact T131 re-send-loop fixes armed on Timmy).

**Recall / viz / identity retarget:**
- `NMEM_SYM_RECALL_AGENT_ID=doctor`, `NMEM_SYM_VIZ_ENABLED=1`.

**Autonomy (tiered)** in `agent.yaml` — read-only actions are always permitted
([autonomy.py:73-88](nmem-act/src/nmem_act/autonomy.py#L73-L88)); allowlist only the
workspace-confined mutating code verbs:
```yaml
autonomy:
  level: tiered
  allow: [shell, write_file, edit_file, run_tests]   # confined to NMEM_CODE_WORKSPACE
  deny:  [git_commit]                                 # never mutate repos
```
(`agent_db`/`agent_config`/`project_*`/peer tools are READ_ONLY → auto-permitted.)

Leave `computer_use`, identity, and sensor flags at default/off.

---

## 7. Edge — `doctor.dj-ai.ai`

- Add a host-local, gitignored `nmem/docker/edge/sites/doctor.caddy` modelled on
  `timmy.caddy`: `handle` → `reverse_proxy 192.168.68.11:39400`; `/brain/*` →
  `forward_auth 192.168.68.11:39400 /auth/verify` then `reverse_proxy 192.168.68.11:35176`.
- Cloudflare DNS A/AAAA `doctor` → the edge's public IP (DNS-01 cert via the existing dj-ai.ai token).
- Auth gate ON before the edge will front it (its preflight refuses an ungated backend):
  override env `STUDIO_AUTH_USER=Dayyan`, `STUDIO_AUTH_PASSWORD=<set>`,
  `STUDIO_COOKIE_SECURE=1`, `NMEM_AUTH_SECRET=<new>`, `NMEM_AUTH_COOKIE=nmem_session`,
  `NMEM_AUTH_COOKIE_DOMAIN=doctor.dj-ai.ai` (+ WebAuthn RP id/origin like Timmy if passkeys wanted). `STUDIO_BIND=0.0.0.0` in `.env` so the cross-host edge can reach it.

---

## 8. Hive membership — regenerate the 4-member descriptor

- Generate a Doctor keypair: `python -m nmem_exchange.keygen` → `doctor.key.json` (private, off-repo) + public `sign_pub`/`box_pub`.
- Add a `doctor` member block to the `hive.yaml` in **all four** agent seeds
  (`michelle-ai/config`, `timmy-ai/agent/timmy`, `DJ-AI-v2/agent/djai`, `doctor`) — the
  verbose `exchange:`/`delegation:` wiring is derived at load, so only the member list +
  public keys need to match. Doctor blurb: *"The diagnostician — studies the nmem stack
  and the fleet's cognition, diagnoses shortcomings, recommends improvements to the
  architect."*
- Redeploy the three existing agents to pick up the new roster (`docker compose up -d studio` / Michelle restart).

---

## 9. Pre-seeding — Goal 2 bootstrap

- `scripts/ingest_stack_docs.py` (adapt `DJ-AI-v2/scripts/ingest_founder_docs.py`):
  walk each `nmem-*` repo's `README.md`, `CHANGELOG.md`, and `docs/` guides, chunk, and
  ingest into LTM as `grounding='source_material'`, `compress=False`, stable keys
  `stack:<repo>/<relpath>#<n>`. Run once in-container after boot.
- The `persona.yaml` `baseline_kb` seeds the identity + fleet map + the nmem-suite table.

---

## Rollout (ordered)

1. **Scaffold** `apps/doctor-ai/` from the DJ-AI-v2 template (compose, override, initdb, service skeleton, agent seed).
2. **Keys:** generate `doctor.key.json`; generate the Doctor SSH keypair.
3. **Read-only DB prep:** run the `doctor_ro` SQL against Michelle/Timmy/DJ live DBs; publish each PG on host loopback; authorize the Doctor SSH key (tunnel-only) on dj-ai-03 + 68.11.
4. **Hive:** add `doctor` to all four `hive.yaml`s; redeploy the three agents.
5. **Build the Doctor tools** (`service/`): `agent_db`, `agent_config`, `fleet_agents`, diagnostics.
6. **Bring up** the Doctor stack on 68.11 (`docker compose up -d`); confirm `/health`, `/tools`, tunnels, brain.
7. **Pre-seed** docs (`ingest_stack_docs.py`).
8. **Edge:** add `doctor.caddy`, DNS, reload Caddy; confirm `https://doctor.dj-ai.ai` logs in.
9. **Arm** peer flags (cooldown-guarded) + tiered autonomy; watch the first pursuit cycles.

---

## Verification

- **Boot:** `curl -s localhost:39400/health` shows agent mode + brain reachable; `/tools` lists `agent_db`, `agent_config`, `fleet_agents`, diagnostics, `shell`/`run_tests`, peer tools.
- **Read-only DB, end-to-end:** via chat, `agent_db(michelle, "SELECT count(*) FROM symbol_goals")` returns rows; a deliberate `UPDATE` is rejected (role is read-only) — proves the boundary.
- **Config read:** `agent_config(timmy)` returns the enabled/disabled flag diff (and does NOT leak `secrets.env`).
- **Peer:** `list_peers` shows michelle/djai/timmy; an `ask_peer` round-trips; confirm no re-send storm over an hour (T131 cooldown).
- **Autonomous script:** confirm a pursuit cycle writes a script into `/data/doctor/workspace` and runs it read-only; confirm it CANNOT write outside the workspace or into `/projects`.
- **Known-finding smoke test:** `stranded_parents(michelle)` reproduces the Bucket-5 open-parent leak (sanity that diagnostics encode real signal).
- **Edge:** `https://doctor.dj-ai.ai` prompts the gate, logs in as Dayyan, `/brain` loads.

---

## Open items / risks

- **`NMEM_CODE_SHELL_NETWORK=1`** widens shell egress; it's required for script→DB-tunnel. Mitigate with a host firewall restricting the Doctor's egress to the tunnels + Qwen. Alternative if too loose: route ALL DB reads through the `agent_db` tool (studio process) and keep shell network off — costs the ability to run ad-hoc psql in scripts.
- **Michelle config drift:** `michelle-ai/config/capabilities.env` is the repo seed; her LIVE flags may have been hand-edited in her named volume. `agent_config(michelle)` reflects the repo, not necessarily live — note this, or add a periodic live export.
- **SSH key hygiene:** the Doctor's tunnel key must be forced-command/tunnel-only and firewalled; it reaches two hosts.
- **Exchange migration:** README notes not every agent is on the E2E exchange yet (some still plaintext Redis). Confirm all three are on the hive descriptor before relying on `ask_peer`.
- **Brain endpoint pre-flight:** confirm `http://192.168.68.11:8100/v1` is serving `Qwen3-30B-A3B-AWQ` (`curl .../v1/models`) and has headroom alongside Michelle before boot — the exact model string is taken from `michelle-ai/config/agent.yaml` + its secrets, not re-probed here.
- **"Doctor" name overlap:** `nmem/agent_core/hive_doctor.py` already exists (a connectivity checker). Different scope; reuse it, don't rename.
- The Doctor reads but never writes the other agents — enforced at three layers (RO role, read-only tool class, autonomy deny) so a future flag flip can't silently grant mutation.

## Future — Phase 2: diagnostician → surgeon (explicitly deferred)

Not in this build. The architect's intent is that the Doctor may **eventually** graduate
from read-only diagnostician to a **surgeon** that can act on the stack — flip agent
flags, restart docker services, write to the other agents. This plan is deliberately
read-only-by-construction at three layers precisely so that graduation is a **deliberate,
reversible later decision**, not an accident.

To prepare for it without granting it now:
- The `graduation` persona objective (§3) has the Doctor *study* what surgery would
  require (the deploy/restart machinery, autonomy/approval gates, per-mutation blast
  radius) and fold that into recommendations — read-only.
- When graduating: raise `doctor_ro` → a scoped write role (or a separate privileged
  path), add the mutating verbs to the tiered autonomy `allow` **with
  `requires_approval`** (HIGH_RISK already routes through the approval gate —
  [autonomy.py:86-87](nmem-act/src/nmem_act/autonomy.py#L86-L87)), and expose
  surgeon tools (`set_agent_flag`, `restart_agent`, `write_agent_note`) as a separate,
  default-off tool package. Each change stays reversible and human-gated.
