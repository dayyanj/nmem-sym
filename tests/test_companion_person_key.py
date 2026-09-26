"""SEAM 3 — person-key alignment. The relationships lane keys by the canonical person id
(``person:<id>`` via the person-alias substrate), so a relate the voice ChannelSink delivers is
addressed by the same id the on-call speaker resolves to, and a person's several id-strings converge
on ONE Relationship."""
import json

import pytest

from nmem_sym import config as cfg
from nmem_sym import person_alias, relationships as R


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(cfg.settings, "companion_mode", True)
    monkeypatch.setattr(cfg.settings, "companion_outreach_enabled", True)
    monkeypatch.setattr(R, "_table_ready", False)
    monkeypatch.setattr(person_alias, "_table_ready", False)


class _Pool:
    """Models symbol_person_aliases (aliases_of) + symbol_relationships (get/upsert)."""

    def __init__(self, aliases=()):
        self.rels: list[dict] = []
        self.aliases = list(aliases)                 # [(ref_a, ref_b)]

    async def execute(self, sql, *a):
        if "UPDATE symbol_relationships SET person_ref" in sql:          # migrate (rename)
            canon, owner, other = a[0], a[1], a[2]
            row = next((r for r in self.rels
                        if r["owner_agent"] == owner and r["person_ref"] == other), None)
            if row is not None:
                row["person_ref"] = canon
        elif "UPDATE symbol_relationships SET open_threads" in sql:      # merge threads
            threads, owner, pref = a[0], a[1], a[2]
            row = next((r for r in self.rels
                        if r["owner_agent"] == owner and r["person_ref"] == pref), None)
            if row is not None:
                row["open_threads"] = threads
        elif "DELETE FROM symbol_relationships" in sql:
            owner, pref = a[0], a[1]
            self.rels = [r for r in self.rels
                         if not (r["owner_agent"] == owner and r["person_ref"] == pref)]
        return None                                  # CREATE TABLE / streak ops → no-op

    async def fetch(self, sql, *a):
        if "symbol_person_aliases" in sql:
            r = a[1]
            return [{"ref_a": x, "ref_b": y} for (x, y) in self.aliases if r in (x, y)]
        return [r for r in self.rels if r["owner_agent"] == a[0]]

    async def fetchrow(self, sql, *a):
        owner, pref = a[0], a[1]
        return next((r for r in self.rels
                     if r["owner_agent"] == owner and r["person_ref"] == pref), None)

    async def fetchval(self, sql, *a):
        # T083: note_thread's atomic array upsert (update-by-id-else-append), matched by its unique
        # "open_threads = CASE" fragment — routed through fetchval (RETURNING TRUE), so it does NOT
        # collide with the reconcile-merge UPDATE modelled in execute().
        if "UPDATE symbol_relationships" in sql and "open_threads = CASE" in sql:
            owner, pref, tid, entry_json = a[0], a[1], a[2], a[3]
            row = next((r for r in self.rels
                        if r["owner_agent"] == owner and r["person_ref"] == pref), None)
            if row is None:
                return None
            threads = row.get("open_threads")
            threads = json.loads(threads) if isinstance(threads, str) else list(threads or [])
            entry = json.loads(entry_json)
            for i, t in enumerate(threads):
                if t.get("id") == tid:
                    threads[i] = entry
                    break
            else:
                threads.append(entry)
            row["open_threads"] = json.dumps(threads)
            return True
        # T083: resolve_thread's atomic status set (only when it changes).
        if "UPDATE symbol_relationships" in sql and "jsonb_set(e, '{status}'" in sql:
            owner, key, tid, status = a[0], a[1], a[2], a[3]
            row = next((r for r in self.rels
                        if r["owner_agent"] == owner and r["person_ref"] == key), None)
            if row is None:
                return None
            threads = row.get("open_threads")
            threads = json.loads(threads) if isinstance(threads, str) else list(threads or [])
            changed = False
            for t in threads:
                if t.get("id") == tid and t.get("status") != status:
                    t["status"] = status
                    changed = True
            if changed:
                row["open_threads"] = json.dumps(threads)
            return True if changed else None
        if "ON CONFLICT (owner_agent, person_ref)" in sql:
            owner, pref, threads, temper, meta = a[0], a[1], a[6], a[10], a[11]
            existing = next((r for r in self.rels
                             if r["owner_agent"] == owner and r["person_ref"] == pref), None)
            if existing is None:
                self.rels.append({"owner_agent": owner, "person_ref": pref,
                                  "open_threads": threads or "[]", "last_contact_at": None,
                                  "last_reciprocated_at": None, "contact_cadence": 0.0,
                                  "reciprocation_ewma": 0.0, "intimacy_level": 0.0,
                                  "contact_cost": 0.0, "contact_cost_at": None,
                                  "temperament": temper or "{}", "created_at": 1, "updated_at": 1,
                                  "metadata": meta or "{}"})
                return True
            if threads is not None:
                existing["open_threads"] = threads
            return False
        return None


@pytest.mark.asyncio
async def test_canonical_prefers_person_id(on):
    pool = _Pool(aliases=[("alice", "person:7")])
    assert await R.canonical_person_ref(pool, owner_agent="", ref="alice") == "person:7"
    assert await R.canonical_person_ref(pool, owner_agent="", ref="person:7") == "person:7"
    # No alias → unchanged (additive: byte-identical until an alias exists).
    assert await R.canonical_person_ref(pool, owner_agent="", ref="bob") == "bob"
    # Empty → unchanged.
    assert await R.canonical_person_ref(pool, owner_agent="", ref="") == ""


@pytest.mark.asyncio
async def test_read_repair_finds_stranded_row(on):
    """If a relationship sits under a non-canonical key (reconcile hasn't run / failed / pre-existing
    alias), get_relationship still finds it under the person's other id-strings — never stranded."""
    pool = _Pool(aliases=[("alice", "person:7")])
    # Simulate a row written under the NAME with reconcile NOT applied (append directly).
    pool.rels.append({"owner_agent": "", "person_ref": "alice", "open_threads": "[]",
                      "last_contact_at": None, "last_reciprocated_at": None, "contact_cadence": 0.0,
                      "reciprocation_ewma": 0.0, "intimacy_level": 0.0, "contact_cost": 0.0,
                      "contact_cost_at": None, "temperament": "{}", "created_at": 1,
                      "updated_at": 1, "metadata": "{}"})
    # Found by the canonical id (read-repair unions the person's aliases)…
    assert await R.get_relationship(pool, owner_agent="", person_ref="person:7") is not None
    # …and by the name.
    assert await R.get_relationship(pool, owner_agent="", person_ref="alice") is not None


def _stranded(pool, person_ref, open_threads="[]"):
    pool.rels.append({"owner_agent": "", "person_ref": person_ref, "open_threads": open_threads,
                      "last_contact_at": None, "last_reciprocated_at": None, "contact_cadence": 0.0,
                      "reciprocation_ewma": 0.0, "intimacy_level": 0.0, "contact_cost": 0.0,
                      "contact_cost_at": None, "temperament": "{}", "created_at": 1,
                      "updated_at": 1, "metadata": "{}"})


@pytest.mark.asyncio
async def test_read_repair_excludes_distinct_identity(on):
    """Read-repair must NOT return a DIFFERENT terminal identity's row: person:1's relationship is
    never served for person:7 even though they're aliased (codex)."""
    pool = _Pool(aliases=[("person:7", "person:1")])
    _stranded(pool, "person:1")
    assert await R.get_relationship(pool, owner_agent="", person_ref="person:7") is None
    assert await R.get_relationship(pool, owner_agent="", person_ref="person:1") is not None


@pytest.mark.asyncio
async def test_upsert_migrates_stranded_row_no_split(on):
    """A write under the canonical id migrates a stranded old-key row instead of creating a second
    empty canonical row that shadows it (codex) — the old threads survive."""
    pool = _Pool(aliases=[("alice", "person:7")])
    _stranded(pool, "alice",
              open_threads='[{"id": "tOld", "summary": "old", "salience": 0.5, '
                           '"due_at": null, "status": "open"}]')
    await R.note_thread(pool, owner_agent="", person_ref="person:7", summary="new")
    assert [r["person_ref"] for r in pool.rels] == ["person:7"]   # migrated → ONE row, no split
    rel = await R.get_relationship(pool, owner_agent="", person_ref="person:7")
    ids = sorted(t["id"] for t in rel.open_threads)
    assert "tOld" in ids and len(ids) == 2                        # old thread preserved + new added


@pytest.mark.asyncio
async def test_whitespace_is_normalized(on):
    pool = _Pool(aliases=[("alice", "person:7")])
    assert await R.canonical_person_ref(pool, owner_agent="", ref="  alice  ") == "person:7"


@pytest.mark.asyncio
async def test_person_id_is_terminal_not_hopped(on):
    """A person:<id> is already canonical — it never hops to another person:<id> even if aliased to
    one (two identity ids is a deeper merge, not canonicalisation), so resolution stays consistent."""
    pool = _Pool(aliases=[("person:7", "person:1")])
    assert await R.canonical_person_ref(pool, owner_agent="", ref="person:7") == "person:7"
    assert await R.canonical_person_ref(pool, owner_agent="", ref="person:1") == "person:1"


@pytest.mark.asyncio
async def test_reconcile_skips_name_to_name_alias(on):
    """An alias between two NON-identity refs is not a canonicalisation — reconcile must NOT move a
    name→name relationship destructively (codex)."""
    pool = _Pool(aliases=[("alice", "nickname")])
    await R.note_thread(pool, owner_agent="", person_ref="nickname", summary="x")
    assert await R.reconcile_relationship_keys(
        pool, owner_agent="", ref_a="alice", ref_b="nickname") is False
    assert [r["person_ref"] for r in pool.rels] == ["nickname"]   # untouched


@pytest.mark.asyncio
async def test_reconcile_skips_distinct_person_ids(on):
    """Two distinct identity ids aliased (a deeper merge, not canonicalisation) must NOT strand a
    row: since person:1 stays terminal-canonical, its relationship is left where it resolves (codex)."""
    pool = _Pool(aliases=[("person:7", "person:1")])
    await R.note_thread(pool, owner_agent="", person_ref="person:1", summary="x")
    assert await R.reconcile_relationship_keys(
        pool, owner_agent="", ref_a="person:7", ref_b="person:1") is False
    assert [r["person_ref"] for r in pool.rels] == ["person:1"]   # still reachable by person:1
    assert await R.get_relationship(pool, owner_agent="", person_ref="person:1") is not None


@pytest.mark.asyncio
async def test_relationship_converges_under_canonical_key(on):
    pool = _Pool(aliases=[("alice", "person:7")])
    # A thread noted under the DECLARED NAME is stored under the canonical person:<id>.
    tid = await R.note_thread(pool, owner_agent="", person_ref="alice", summary="the interview")
    assert tid
    assert [r["person_ref"] for r in pool.rels] == ["person:7"]
    # And it's found by EITHER of the person's id-strings — the shadows converge to one row.
    assert await R.get_relationship(pool, owner_agent="", person_ref="person:7") is not None
    assert await R.get_relationship(pool, owner_agent="", person_ref="alice") is not None
    # A DIFFERENT person (no alias) stays separate.
    assert await R.get_relationship(pool, owner_agent="", person_ref="person:9") is None


@pytest.mark.asyncio
async def test_reconcile_renames_stranded_row(on):
    """A relationship written under a declared name BEFORE the alias existed is migrated onto the
    canonical person:<id> when the alias appears — its accumulated state isn't stranded (codex P1)."""
    pool = _Pool()                                   # no alias yet
    tid = await R.note_thread(pool, owner_agent="", person_ref="alice", summary="the interview")
    assert [r["person_ref"] for r in pool.rels] == ["alice"]      # stored under the name
    pool.aliases = [("alice", "person:7")]           # …then the voice layer resolves + aliases her
    assert await R.reconcile_relationship_keys(
        pool, owner_agent="", ref_a="alice", ref_b="person:7") is True
    assert [r["person_ref"] for r in pool.rels] == ["person:7"]   # migrated, not orphaned
    rel = await R.get_relationship(pool, owner_agent="", person_ref="alice")   # found via canon
    assert rel is not None and [t["id"] for t in rel.open_threads] == [tid]


@pytest.mark.asyncio
async def test_reconcile_merges_when_both_rows_exist(on):
    """If a person somehow has rows under BOTH ids when aliased, reconcile unions the threads onto
    the canonical row and drops the other — no thread lost, one row per person."""
    pool = _Pool()                                   # no alias yet → two separate rows form
    await R.note_thread(pool, owner_agent="", person_ref="alice", summary="B")
    await R.note_thread(pool, owner_agent="", person_ref="person:7", summary="A")
    assert {r["person_ref"] for r in pool.rels} == {"alice", "person:7"}
    pool.aliases = [("alice", "person:7")]
    assert await R.reconcile_relationship_keys(
        pool, owner_agent="", ref_a="alice", ref_b="person:7") is True
    assert [r["person_ref"] for r in pool.rels] == ["person:7"]   # alice dropped
    rel = await R.get_relationship(pool, owner_agent="", person_ref="person:7")
    assert len(rel.open_threads) == 2                            # both threads preserved (union)


@pytest.mark.asyncio
async def test_thread_id_is_canonical_so_name_and_id_dedup(on):
    """The same commitment noted under the name and under the resolved person:<id> is ONE thread
    (the id is derived from the canonical ref), so reciprocation resolves the right one."""
    pool = _Pool(aliases=[("alice", "person:7")])
    t_name = await R.note_thread(pool, owner_agent="", person_ref="alice", summary="the interview")
    t_id = await R.note_thread(pool, owner_agent="", person_ref="person:7", summary="the interview")
    assert t_name == t_id
    rel = await R.get_relationship(pool, owner_agent="", person_ref="person:7")
    assert len(rel.open_threads) == 1                # deduped, not two threads for one thing
