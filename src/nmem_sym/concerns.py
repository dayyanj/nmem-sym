"""
Per-problem pressure — "Concerns" for nmem-sym.  (see .dev-notes/0.8.0)

A Concern is object-bound pressure: *this specific problem* needs attention.
Concerns sit between raw events and the global drives:

    event w/ provenance ─► Concern(drive, target, pressure)   (dedups, decays)
                               │
    drive.total = diffuse + saturating_aggregate(its concerns)
                               │
    arbiter picks winning drive → then its TOP concern → action targets it

When a drive fires, the highest-pressure concern for that drive names the
specific referent the action should address — so pressure raised by problem X
drives work on problem X, not a random or generic stand-in. Acting relieves
that one concern (resolving it when drained), which is also what makes pressure
relief reflect real work.

Pure in-memory + arithmetic — no DB, no LLM. Constructed only when
NMEM_SYM_CONCERNS_ENABLED=1 (which requires NMEM_SYM_DRIVES_ENABLED=1); when
absent, drives behave exactly as in 0.7.0.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

log = logging.getLogger(__name__)


# Persistence table for native concerns (0.8.0 Phase 3 #3). Idempotent, created
# on first load — matches how emotional_states / regulation_history / goals are
# set up. Timestamps are wall-clock epoch seconds so away-time decay works.
CONCERNS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS symbol_concerns (
    key              TEXT PRIMARY KEY,
    drive            TEXT NOT NULL,
    target_kind      TEXT NOT NULL,
    target_ref       JSONB NOT NULL DEFAULT '{}',
    description      TEXT NOT NULL DEFAULT '',
    pressure         DOUBLE PRECISION NOT NULL,
    times_reinforced INTEGER NOT NULL DEFAULT 0,
    times_acted      INTEGER NOT NULL DEFAULT 0,
    created_at       DOUBLE PRECISION NOT NULL,
    last_reinforced  DOUBLE PRECISION NOT NULL,
    activation_hint  TEXT NOT NULL DEFAULT '',
    -- Kept in lockstep with migration 017 (owner_agent agency scoping). On a FRESH
    -- DB this lazy CREATE runs AFTER 017's `ALTER TABLE IF EXISTS`, so 017 no-ops and
    -- the column must be declared here too; on existing DBs `IF NOT EXISTS` skips this
    -- CREATE entirely (017 already added the column). Nullable in the declaration (isolated-
    -- agent convention), but promoted to NOT NULL below when it joins the composite primary key.
    owner_agent      TEXT,
    -- T040: wall-clock epoch at which `pressure` was last persisted (the flush moment). Load uses it
    -- to apply ONLY the downtime decay (now − pressure_saved_at); the stored pressure already
    -- reflects all in-session decay up to the flush. Kept in lockstep with migration 042. Nullable:
    -- legacy rows written before this column fall back to last_reinforced on load (pre-T040 behaviour
    -- for one boot, until the next flush stamps it).
    pressure_saved_at DOUBLE PRECISION,
    -- T078: the epoch (wall-clock) until which this concern is SUSPENDED (Law-5 backoff /
    -- _settle_uncertainty_backoff). Persisted so a suspension survives a restart — without it the
    -- field reset to 0.0 on reload and the concern re-fired its (LLM-costed) action once per boot
    -- before re-suspending. Nullable; legacy/absent → 0.0 (not suspended). Lockstep with migration 055.
    suspended_until  DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS idx_symbol_concerns_drive ON symbol_concerns (drive);

-- T040: upgrade an EXISTING table on the lazy path too (codex). When the migration runner is
-- unavailable, SymbolGraph._run_migrations() SKIPS migration 042, and the CREATE above no-ops on an
-- existing table — so the column would be missing and concern load/flush would raise on
-- `pressure_saved_at`. This idempotent ALTER (mirroring the composite-PK DO-block below, which runs
-- on every concern-load) adds it independent of the migration runner. A fresh DB already has it from
-- the CREATE; an existing DB with the migration runner gets it from migration 042 — this covers the
-- third path (existing DB, no migration runner).
ALTER TABLE IF EXISTS symbol_concerns ADD COLUMN IF NOT EXISTS pressure_saved_at DOUBLE PRECISION;
-- T078: same lazy-path guard for the suspension deadline (migration 055 covers the runner path).
ALTER TABLE IF EXISTS symbol_concerns ADD COLUMN IF NOT EXISTS suspended_until DOUBLE PRECISION;

-- T055: composite ownership key. This table was born PRIMARY KEY (key) alone, so on a shared/
-- hive graph two agents' identical concern keys collided and the flush's ON CONFLICT (key)
-- reassigned the row to the last writer (and the prune ran globally). Move the identity to
-- (owner_agent, key) so each owner keeps its own concern. Idempotent + self-contained so it
-- applies on any boot (this DDL runs unconditionally on the concern-load path) as well as via
-- migration 036: backfill the legacy nullable owner to '' (a PK column can't be NULL — the
-- isolated fold separately migrates ''→effective_owner), then swap the PK only while it is
-- still the single-column form. Resolve the relation via to_regclass so introspection is scoped
-- to the search_path table, never a same-named table in another schema.
DO $$
DECLARE rel regclass := to_regclass('symbol_concerns'); pk_name text; pk_cols int;
BEGIN
    IF rel IS NULL THEN
        RETURN;
    END IF;
    EXECUTE format('UPDATE %s SET owner_agent = '''' WHERE owner_agent IS NULL', rel);
    SELECT c.conname, array_length(c.conkey, 1) INTO pk_name, pk_cols
    FROM pg_constraint c WHERE c.conrelid = rel AND c.contype = 'p';
    IF pk_name IS NULL THEN
        EXECUTE format('ALTER TABLE %s ADD PRIMARY KEY (owner_agent, key)', rel);
    ELSIF pk_cols = 1 THEN
        EXECUTE format('ALTER TABLE %s DROP CONSTRAINT %I', rel, pk_name);
        EXECUTE format('ALTER TABLE %s ADD PRIMARY KEY (owner_agent, key)', rel);
    END IF;
END $$;
"""


def _canonical(target_ref: dict) -> str:
    """Deterministic string form of a target reference, for dedup keying."""
    return ",".join(f"{k}={target_ref[k]}" for k in sorted(target_ref))


def concern_key(drive: str, target_kind: str, target_ref: dict) -> str:
    """Stable identity for a concern: same problem → same key → one concern."""
    return f"{drive}:{target_kind}:{_canonical(target_ref)}"


@dataclass
class Concern:
    """A single object-bound pressure."""
    drive: str
    target_kind: str          # 'hypothesis' | 'edge_pair' | 'node' | 'region' | ...
    target_ref: dict          # {'hypothesis_id': 45} | {'node_label': 'x'} | ...
    description: str = ""      # human-readable; names the targeted action + viz
    pressure: float = 0.0
    times_reinforced: int = 0
    created_at: float = field(default_factory=time.time)
    last_reinforced: float = field(default_factory=time.time)
    # Mirrored concerns (pressure tracks an external score, e.g. an nmem
    # curiosity signal) are resolved outright when acted on — a single action
    # is "handled it, reported back" — rather than partially relieved like a
    # native concern that may need several passes.
    resolve_on_action: bool = False
    # Free-form text the targeted action should act on when the target_ref is
    # only an opaque id (e.g. a curiosity signal's summary → what to activate).
    activation_hint: str = ""
    # How many times a fired intent actually targeted this concern. A concern
    # reinforced many times but never acted on (times_acted == 0) is *neglected*
    # — the object-level analogue of drive neglect (self-model #4).
    times_acted: int = 0
    # A6 in-flight guard (in-memory only — NOT persisted; an in-flight action does
    # not survive a restart). While an action for this concern is running the concern
    # is 'acting' and is skipped by top(), so it is neither re-selected nor
    # re-dispatched — the start-relief + this guard together stop the churn. Cleared
    # on completion, or auto-expired after drives_acting_timeout_s (an async world
    # action can fail silently; the concern must not stay guarded forever).
    acting: bool = False
    acting_since: float = 0.0
    # §10/R4 recall backoff: a wall-clock epoch until which this concern is SUSPENDED from firing
    # eligibility (excluded from aggregate/top, never decay-evicted) WITHOUT being resolved — so a
    # backed-off recall query stops re-firing every cooldown but the pending need is preserved and
    # becomes eligible again at expiry. 0.0 = not suspended (default → byte-identical when unused).
    suspended_until: float = 0.0
    # §10/R5 isolation: this concern is governed by a drive CONTRACT (e.g. the recall-drive contract),
    # so ONLY its own authorized settlement (a genuine surface → resolve(authorized=True)) or backoff
    # may move it — legacy relief paths (reconcile, on_event resolve_target, no-handler relief,
    # stamp-retire, cap/relieve eviction) must NOT silently remove it. False (default) = an ordinary
    # concern, all paths behave exactly as before (byte-identical when unused).
    is_contract: bool = False
    # Part II slice 3a (ASK-human): this concern names a gap the agent can't resolve alone, so its
    # relief is to SEEK the answer outward (communicate/ask a person), not internal explore — see
    # select_relief_action. Set only by the curiosity mirror when ask_human_enabled AND the signal's
    # uncertainty clears the gate (bridge._sync_curiosity_concerns), so it is implicitly flag-gated.
    # In-memory only (NOT persisted — like resolve_on_action; re-derived on the next sync). False
    # (default) = an ordinary concern, routed by its target_kind (byte-identical when unused).
    needs_outward: bool = False

    @property
    def key(self) -> str:
        return concern_key(self.drive, self.target_kind, self.target_ref)

    def is_suspended(self, now: float) -> bool:
        """True while this concern is under a backoff suspension (wall-clock ``now`` epoch)."""
        return self.suspended_until > now

    def mark_acting(self) -> None:
        self.acting = True
        self.acting_since = time.monotonic()

    def clear_acting(self) -> None:
        self.acting = False
        self.acting_since = 0.0

    def is_guarded(self, timeout_s: float) -> bool:
        """True while an in-flight action guards this concern (within the timeout)."""
        if not self.acting:
            return False
        if time.monotonic() - self.acting_since >= timeout_s:
            # Stale guard — the action never reported back. Release so the concern
            # becomes re-selectable (start-relief is NOT auto-restored; it re-fires
            # and, if still unmet, gets re-dispatched fresh).
            self.clear_acting()
            return False
        return True

    def reinforce(self, amount: float, max_pressure: float) -> None:
        self.pressure = max(0.0, min(max_pressure, self.pressure + amount))
        self.times_reinforced += 1
        self.last_reinforced = time.time()

    def decay(self, dt: float, rate: float) -> None:
        if self.pressure > 0:
            self.pressure = max(0.0, self.pressure - rate * dt)

    def to_dict(self) -> dict:
        return {
            "drive": self.drive,
            "target_kind": self.target_kind,
            "target_ref": self.target_ref,
            "description": self.description,
            "pressure": round(self.pressure, 4),
            "times_reinforced": self.times_reinforced,
        }

    def to_row(self) -> dict:
        """Full serialization for persistence (wall-clock timestamps)."""
        return {
            "key": self.key,
            "drive": self.drive,
            "target_kind": self.target_kind,
            "target_ref": dict(self.target_ref),
            "description": self.description,
            "pressure": self.pressure,
            "times_reinforced": self.times_reinforced,
            "times_acted": self.times_acted,
            "created_at": self.created_at,
            "last_reinforced": self.last_reinforced,
            "activation_hint": self.activation_hint,
            # T078: persist the suspension deadline so backoff survives a restart.
            "suspended_until": self.suspended_until,
        }

    @classmethod
    def from_row(cls, row: dict) -> "Concern":
        return cls(
            drive=row["drive"],
            target_kind=row["target_kind"],
            target_ref=dict(row["target_ref"] or {}),
            description=row.get("description", ""),
            pressure=row["pressure"],
            times_reinforced=row.get("times_reinforced", 0),
            times_acted=row.get("times_acted", 0),
            created_at=row["created_at"],
            last_reinforced=row["last_reinforced"],
            resolve_on_action=False,      # only native concerns are persisted
            activation_hint=row.get("activation_hint", ""),
            # T078: restore the suspension deadline (epoch); legacy rows / absent → 0.0 (not suspended).
            suspended_until=float(row.get("suspended_until") or 0.0),
        )


class ConcernStore:
    """Holds all live concerns, keyed by identity, indexed by drive."""

    def __init__(self, *, floor: float, max_per_drive: int, decay_rate: float,
                 drive_decay_overrides: dict[str, float] | None = None,
                 durable_ferment_rate: float = 0.0, durable_ferment_ceiling: float = 0.0,
                 slow_decay_overrides: dict[str, float] | None = None,
                 retain_decay_overrides: dict[str, float] | None = None):
        self._floor = floor
        self._max_per_drive = max_per_drive
        self._decay_rate = decay_rate
        # A7: per-drive decay overrides. Guilt concerns ('papered_over' under the guilt drive) are
        # DURABLE — never evicted, and instead of decaying away they FESTER: slowly rise toward the
        # ferment ceiling so even a lone below-threshold obligation eventually forces a reckoning
        # (and repays its coherence clawback). The global concern_decay would instead evaporate a
        # small guilt debit in seconds, silently defeating the whole layer.
        self._drive_decay_overrides: dict[str, float] = dict(drive_decay_overrides or {})
        self._durable_ferment_rate = durable_ferment_rate
        self._durable_ferment_ceiling = durable_ferment_ceiling
        # Loop 2e: SLOW decay overrides — a decay-RATE-only slowdown that is NOT durable. The
        # '_damped' stamp drive lives here: it lingers far longer than an ephemeral concern (the
        # naivety window) but, crucially unlike guilt, it is still EVICTED at the floor when the
        # window closes. Kept separate from _drive_decay_overrides so none of the durable
        # special-casing (never-evict / fester / cap+scale+away-load exemptions) applies to it.
        self._slow_decay_overrides: dict[str, float] = dict(slow_decay_overrides or {})
        # RC2: RETAIN decay overrides — a decay-RATE-only slowdown like slow_decay_overrides, but WITHOUT
        # the suppression/eviction exemptions. Starved-drive simmer (coherence/uncertainty/competence)
        # lives here: their concerns should decay SLOWER (linger to accumulate) yet stay fully subject to
        # emotional suppression (scale_all), capping and normal eviction — i.e. only retention changes,
        # regulation is untouched. Kept separate from _slow_decay_overrides precisely because that dict
        # ALSO exempts its drives from scale_all (right for the '_damped' evidence stamp, wrong here —
        # codex P2). Honored ONLY by decay_rate_for.
        self._retain_decay_overrides: dict[str, float] = dict(retain_decay_overrides or {})
        self._concerns: dict[str, Concern] = {}
        # #6 (LTP-coupled drive-decay cap): concern TARGET LABELS whose graph path shows RECENT
        # success-gated potentiation (host-supplied, off the hot path), + the decay modifier ∈ (0,1]
        # to apply to those concerns so a drive powering productive learning isn't decayed away
        # mid-learning. Empty set / modifier 1.0 = no effect (byte-identical). Config-free by design:
        # the host reads the flag/window and calls set_ltp_protection only when armed.
        self._ltp_protected_labels: set[str] = set()
        self._ltp_decay_modifier: float = 1.0

    def set_ltp_protection(self, labels, modifier: float = 1.0) -> None:
        """#6: the host supplies concern TARGET LABELS whose graph path shows RECENT success-gated
        potentiation (e.g. nodes on recently-CONFIRMED prediction paths — rumination-safe: refuted/
        failed paths are excluded, so this protects learning that is paying off, not a fixation loop),
        plus a decay modifier ∈ (0,1] to slow those concerns' decay. Labels are lower-cased for
        case-insensitive match; modifier is clamped to (0,1] and FLOORED above 0 so a protected drive
        still decays (never a new non-decaying fixation source). Empty labels / modifier 1.0 = no
        effect. Off the hot path: the host refreshes this periodically, decay reads it cheaply."""
        self._ltp_protected_labels = {str(l).strip().lower() for l in (labels or []) if str(l).strip()}
        self._ltp_decay_modifier = min(1.0, max(0.01, float(modifier)))

    @staticmethod
    def _concern_target_label(c: "Concern") -> str | None:
        """The graph label a concern targets (region / node_label / label), lower-cased — the same refs
        the targeted relief action resolves to a node. None for a concern with no label-bearing target
        (e.g. a hypothesis-id or edge-pair concern → never LTP-protected)."""
        ref = c.target_ref or {}
        lbl = ref.get('region') or ref.get('node_label') or ref.get('label')
        return str(lbl).strip().lower() if lbl else None

    def decay_rate_for(self, drive: str) -> float:
        """Decay rate for a drive's concerns — a durable (guilt) override, else a slow ('_damped')
        override, else a RETAIN (RC2 starved-simmer) override, else the global rate. The three
        override tiers are disjoint by construction; retain differs from slow in that it does NOT
        exempt its drives from suppression (scale_all) or eviction — only the decay rate changes."""
        if drive in self._drive_decay_overrides:
            return self._drive_decay_overrides[drive]
        if drive in self._slow_decay_overrides:
            return self._slow_decay_overrides[drive]
        if drive in self._retain_decay_overrides:      # RC2 simmer: slower decay, suppression intact
            return self._retain_decay_overrides[drive]
        return self._decay_rate

    def is_durable_drive(self, drive: str) -> bool:
        """A7: a decay-override drive (guilt) whose concerns are DURABLE obligations — never
        evicted by decay/cap/scale/away-load, removed only by honest reckoning."""
        return drive in self._drive_decay_overrides

    @property
    def floor(self) -> float:
        return self._floor

    @property
    def decay_rate(self) -> float:
        return self._decay_rate

    # ── mutation ──────────────────────────────────────────────

    def reinforce(
        self,
        drive: str,
        target_kind: str,
        target_ref: dict,
        amount: float,
        description: str,
        max_pressure: float,
    ) -> Concern:
        """Create the concern or bump an existing one with the same identity."""
        key = concern_key(drive, target_kind, target_ref)
        c = self._concerns.get(key)
        if c is None:
            c = Concern(
                drive=drive, target_kind=target_kind,
                target_ref=dict(target_ref), description=description,
            )
            self._concerns[key] = c
        elif description:
            c.description = description  # keep the freshest phrasing
        c.reinforce(amount, max_pressure)
        self._enforce_cap(drive)
        return c

    def mirror(
        self,
        drive: str,
        target_kind: str,
        target_ref: dict,
        pressure: float,
        description: str,
        max_pressure: float,
        activation_hint: str = "",
        is_contract: bool = False,
    ) -> Concern:
        """Upsert a concern whose pressure MIRRORS an external score.

        Unlike reinforce(), this *sets* pressure rather than adding, so
        re-syncing an unchanged source (e.g. an nmem curiosity signal whose
        composite hasn't moved) is idempotent. Mirrored concerns are flagged
        resolve_on_action so a single targeted action clears them.

        ``is_contract`` (§10/R5): mark the concern as contract-governed. Set it BEFORE
        ``_enforce_cap`` below — the cap is contract-immune, so a not-yet-marked new concern in a
        bucket full of contract concerns would be the only evictable entry and get dropped here
        before the caller could flag it (codex). Never unset an existing mark.
        """
        key = concern_key(drive, target_kind, target_ref)
        c = self._concerns.get(key)
        if c is None:
            c = Concern(
                drive=drive, target_kind=target_kind,
                target_ref=dict(target_ref), description=description,
                resolve_on_action=True, activation_hint=activation_hint,
            )
            self._concerns[key] = c
        else:
            if description:
                c.description = description
            if activation_hint:
                c.activation_hint = activation_hint
        c.pressure = max(0.0, min(max_pressure, pressure))
        c.last_reinforced = time.time()
        if is_contract:
            c.is_contract = True
        self._enforce_cap(drive)
        return c

    def scale_all(self, factor: float) -> None:
        """Multiply every concern's pressure by `factor`.

        Used by emotional regulation's `suppress` strategy so that object-bound
        pressure is dampened alongside diffuse pressure — otherwise an
        overwhelmed system could never actually calm its concerns. Concerns
        pushed to/below the floor are evicted.
        """
        drained: list[str] = []
        now = time.time()
        for key, c in self._concerns.items():
            # §10/R4: a SUSPENDED (backed-off) concern is parked — exempt from suppression AND
            # eviction so its pending need survives the backoff window at full pressure and retries
            # at expiry (codex: decaying/evicting it means a once-seeded query never retries).
            if c.is_suspended(now):
                continue
            # A7: concerns of a decay-override drive (guilt) are DURABLE obligations — exempt from
            # emotional suppression. You can't feel-good your way out of a conscience: emotion's
            # 'suppress' strategy (scale_all) must not erase a guilt concern (and its stored
            # coherence residual) before it's honestly reckoned. Loop 2e: the '_damped' stamp (a
            # slow-decay drive) is EVIDENCE, not a felt pressure, so it is likewise exempt — else an
            # overwhelmed (suppressing) agent could shrink the naivety-alibi record and dodge the
            # omission guilt it should incur (a reward-hacking hole).
            if c.drive in self._drive_decay_overrides or c.drive in self._slow_decay_overrides:
                continue
            c.pressure = max(0.0, c.pressure * factor)
            # §10/R5 (T038): a CONTRACT concern is governed ONLY by its contract's authorized
            # settlement/backoff — it must not be silently evicted by an emotion-suppression scale,
            # exactly as `resolve` refuses unauthorized removal and `_enforce_cap` skips it. Its
            # pressure may drop, but the row survives until the contract machinery settles it.
            if c.pressure <= self._floor and not c.acting and not c.is_contract:
                drained.append(key)
        for key in drained:
            self._concerns.pop(key, None)

    def keys_of_kind(self, target_kind: str) -> set[str]:
        """All concern keys of a given target_kind (for reconcile/eviction)."""
        return {k for k, c in self._concerns.items() if c.target_kind == target_kind}

    def concern_signals(self) -> tuple[float | None, float | None, bool]:
        """Live ``(uncertainty, coherence, named_contradiction)`` summarised from the CURRENT
        store — the in-memory twin of ``metacog._read_concern_signals``, but reading the
        agent's ACTUAL live pressure (INCLUDING mirrored concerns) instead of the persisted
        native-only slice that source reads (§18.8: an agent's real pressure never reaches
        ``symbol_concerns``). uncertainty/coherence = max pressure over concerns of that
        drive; named = any coherence concern bound to a named contradiction. No owner scoping
        — the store is already this agent's own. Returns raw pressures (the caller clamps)."""
        unc = coh = None
        named = False
        for c in self._concerns.values():
            if c.drive == "uncertainty":
                unc = c.pressure if unc is None else max(unc, c.pressure)
            elif c.drive == "coherence":
                coh = c.pressure if coh is None else max(coh, c.pressure)
                if c.target_kind in ("edge_pair", "hypothesis"):
                    named = True
        return unc, coh, named

    # ── persistence support (native concerns only) ───────────

    def serialize_native(self) -> list[dict]:
        """Rows for concerns worth persisting.

        Mirrored concerns (resolve_on_action) are excluded — they are re-derived
        from their durable source (e.g. nmem's curiosity table) on the next sync,
        so persisting them would double-source.
        """
        return [c.to_row() for c in self._concerns.values() if not c.resolve_on_action]

    def native_keys(self) -> set[str]:
        return {k for k, c in self._concerns.items() if not c.resolve_on_action}

    def rehydrate(self, concerns: list[Concern]) -> int:
        """Insert already-built concerns (from persistence), skipping duplicates.

        Caller is responsible for away-time decay and target validation before
        calling. Respects the per-drive cap.
        """
        added = 0
        for c in concerns:
            if c.key in self._concerns:
                continue
            self._concerns[c.key] = c
            added += 1
        for drive in {c.drive for c in concerns}:
            self._enforce_cap(drive)
        return added

    def relieve(self, key: str, amount: float) -> Concern | None:
        """Reduce one concern's pressure; drop it if drained below floor.

        Returns the concern if it survives, else None (resolved).
        """
        c = self._concerns.get(key)
        if c is None:
            return None
        c.pressure = max(0.0, c.pressure - amount)
        # A6: never evict an IN-FLIGHT (acting) concern — its action is still outstanding (e.g. an
        # outward action reporting partial internal credit while the host works), and evicting it
        # would drop the in-flight guard and permit a duplicate dispatch. It becomes evictable once
        # the guard is released (completion / discharge / acting-timeout). Mirrors decay_all().
        # §10/R5: never relief-evict a CONTRACT concern either — only its own settlement/backoff moves it.
        if c.pressure <= self._floor and not c.acting and not c.is_contract:
            self._concerns.pop(key, None)
            return None
        return c

    def resolve(self, key: str, *, authorized: bool = False) -> Concern | None:
        """Remove a concern outright (the problem is gone).

        §10/R5 boundary authorization: a CONTRACT concern (``is_contract`` — e.g. a recall-drive
        contract concern) may be removed ONLY by its own authorized settlement — a genuine surface
        clears it via ``resolve_on_action`` which passes ``authorized=True``. Every legacy relief
        path (``resolve_target``/on_event, no-handler relief, reconcile, stamp-retire) calls with the
        default ``authorized=False`` and is REFUSED for a contract concern, so only the contract
        machinery governs it (codex §9.1 positive authorization at the store boundary; protects
        against a missed site, unlike guarding each caller). A non-contract concern is unaffected."""
        c = self._concerns.get(key)
        if c is not None and c.is_contract and not authorized:
            return None                      # refuse — legacy path may not move a contract concern
        return self._concerns.pop(key, None)

    def resolve_target(self, drive: str, target_kind: str, target_ref: dict) -> Concern | None:
        return self.resolve(concern_key(drive, target_kind, target_ref))

    def get(self, key: str) -> Concern | None:
        """Fetch a concern by key (None if resolved/evicted)."""
        return self._concerns.get(key)

    def _signal_siblings(self, c: Concern) -> list[Concern]:
        """Other concerns mirrored from the SAME curiosity signal. Multi-axis mirroring
        (bridge._sync_curiosity_concerns) creates one concern per scored axis, all keyed by
        the same ``curiosity_signal_id``; they must SHARE the in-flight guard so the signal's
        action dispatches ONCE, not once per axis (codex P2). Empty for any concern without a
        ``curiosity_signal_id`` (native concerns, winner-take-all) → byte-identical there."""
        sid = (c.target_ref or {}).get("curiosity_signal_id")
        if sid is None:
            return []
        return [o for o in self._concerns.values()
                if o is not c and (o.target_ref or {}).get("curiosity_signal_id") == sid]

    def mark_acting(self, key: str) -> Concern | None:
        """A6: mark a concern's action in flight (in-flight guard). No-op if gone. Also guards
        sibling axis-concerns of the same curiosity signal so top() won't re-dispatch them."""
        c = self._concerns.get(key)
        if c is not None:
            c.mark_acting()
            for o in self._signal_siblings(c):
                o.mark_acting()
        return c

    def clear_acting(self, key: str) -> Concern | None:
        """A6: release the in-flight guard once the action completed/failed. No-op if gone.
        Releases sibling axis-concerns of the same curiosity signal together."""
        c = self._concerns.get(key)
        if c is not None:
            c.clear_acting()
            for o in self._signal_siblings(c):
                o.clear_acting()
        return c

    def decay_all(self, dt: float) -> None:
        """Decay every concern; evict any that fall to/below the floor.

        A6: an IN-FLIGHT (acting) concern is NEVER evicted here — its action is running and its
        two-stage settlement (discharge the remainder, or REFUND the start payment on failure)
        still needs the row. A start payment can leave a concern a hair above the floor, and an
        event arriving mid-action would otherwise decay it away before settlement, so the refund
        would boost() a missing key and permanently lose an unmet need. It becomes evictable again
        once the guard is released (settlement / discharge / acting-timeout) on a later pass.
        """
        drained: list[str] = []
        now = time.time()
        for key, c in self._concerns.items():
            # §10/R4: a SUSPENDED (backed-off) recall concern is parked — skip decay AND eviction
            # entirely so its pending need survives the backoff window at FULL pressure and fires
            # at expiry (codex: decaying it to the floor means a once-seeded query never retries).
            # KNOWN EDGE (codex, event-wake hosts only): the FIRST decay_all AFTER expiry applies the
            # full elapsed interval (incl. suspended time) in one shot, so a long backoff + high
            # decay can still over-decay a once-seeded query before it retries. Does NOT affect a
            # TIMER-wake host (e.g. 5s ticks → tiny per-tick dt); a full fix needs
            # suspended-interval accounting in settle_all. Safe direction (under-retry, never churn).
            if c.is_suspended(now):
                continue
            if c.drive in self._drive_decay_overrides:
                # A7: a DURABLE obligation (guilt) — never decay-evicted (that would delete the
                # guilt AND its stored clawback residual without a reckoning). It does not decay
                # away; it FESTERS: an outstanding guilt slowly RISES toward the ferment ceiling
                # (set above the firing threshold), so even a lone below-threshold obligation
                # eventually forces a reckoning and repays its coherence clawback. Removed ONLY by
                # honest reckoning (resolve). Kept at least at a small positive minimum.
                target = max(self._floor + 1e-6, self._durable_ferment_ceiling)
                if self._durable_ferment_rate > 0.0 and c.pressure < target:
                    c.pressure = min(target, c.pressure + self._durable_ferment_rate * dt)
                elif c.pressure < self._floor + 1e-6:
                    c.pressure = self._floor + 1e-6
                continue
            # #6: a concern whose target path shows recent success-gated potentiation decays SLOWER, so
            # a drive powering productive learning isn't eroded away mid-learning. Empty protection set
            # (default / flag-off) → modifier never applies → byte-identical.
            rate = self.decay_rate_for(c.drive)
            if self._ltp_protected_labels and self._ltp_decay_modifier < 1.0:
                tl = self._concern_target_label(c)
                if tl is not None and tl in self._ltp_protected_labels:
                    rate *= self._ltp_decay_modifier
            c.decay(dt, rate)                           # normal concerns decay/evict as before
            # §10/R5 (T038): a CONTRACT concern is not decay-evictable — only its contract's
            # authorized settlement/backoff may remove it (mirrors `resolve`/`_enforce_cap`). It
            # still decays in pressure, but the row persists until the contract settles it.
            if c.pressure <= self._floor and not c.acting and not c.is_contract:
                drained.append(key)
        for key in drained:
            self._concerns.pop(key, None)

    # ── queries ───────────────────────────────────────────────

    def aggregate(self, drive: str, max_pressure: float, *,
                  exclude_guarded_timeout: float | None = None) -> float:
        """Saturating sum of a drive's concern pressures.

        A6: with `exclude_guarded_timeout` given, concerns whose action is in flight
        (`is_guarded`) are omitted — used for FIRING eligibility so a drive doesn't re-fire on
        pressure that is only from already-dispatched (guarded) work. None → full sum (for viz).
        """
        now = time.time()
        total = sum(
            c.pressure for c in self._concerns.values()
            if c.drive == drive and not c.is_suspended(now) and not (
                exclude_guarded_timeout is not None and c.is_guarded(exclude_guarded_timeout)))
        return min(max_pressure, total)

    def top(self, drive: str, *, exclude_guarded_timeout: float | None = None) -> Concern | None:
        """Highest-pressure concern for a drive, or None.

        A6 in-flight guard: when `exclude_guarded_timeout` is given (the relief engine
        is on), a concern with an action in flight — `is_guarded(timeout)` — is skipped,
        so it is not re-selected or re-dispatched while its action runs. Passing None
        (engine off) preserves the legacy behaviour byte-identically.
        """
        best: Concern | None = None
        now = time.time()
        for c in self._concerns.values():
            if c.drive != drive:
                continue
            if c.is_suspended(now):          # §10/R4: backed-off → not selectable (but preserved)
                continue
            if (exclude_guarded_timeout is not None
                    and c.is_guarded(exclude_guarded_timeout)):
                continue
            if best is None or c.pressure > best.pressure:
                best = c
        return best

    def all(self) -> list[Concern]:
        """Every live concern (for neglect analysis / inspection)."""
        return list(self._concerns.values())

    def boost(self, key: str, amount: float, max_pressure: float) -> Concern | None:
        """Add pressure to a specific concern (self-model neglect correction)."""
        c = self._concerns.get(key)
        if c is None:
            return None
        c.pressure = max(0.0, min(max_pressure, c.pressure + amount))
        return c

    def count(self) -> int:
        return len(self._concerns)

    def snapshot(self, limit_per_drive: int = 5) -> dict:
        by_drive: dict[str, list[Concern]] = {}
        for c in self._concerns.values():
            by_drive.setdefault(c.drive, []).append(c)
        out: dict[str, list[dict]] = {}
        for drive, items in by_drive.items():
            items.sort(key=lambda c: c.pressure, reverse=True)
            out[drive] = [c.to_dict() for c in items[:limit_per_drive]]
        return out

    # ── internal ──────────────────────────────────────────────

    def _enforce_cap(self, drive: str) -> None:
        # A7: a decay-override drive (guilt) carries DURABLE obligations — never cap-evict them
        # (that would silently erase a guilt concern and its stored coherence residual before it's
        # reckoned). The pile is bounded instead by reckoning + shame, not by silent deletion.
        if drive in self._drive_decay_overrides:
            return
        items = [c for c in self._concerns.values() if c.drive == drive]
        overflow = len(items) - self._max_per_drive
        if overflow <= 0:
            return
        # Never evict an in-flight (acting) concern — its action is outstanding and dropping the
        # row would lose the guard (a later reinforce/mirror would recreate it unguarded → duplicate
        # dispatch). Enforce the cap among the evictable (non-acting) concerns, lowest pressure
        # first; if too few are evictable, the cap is briefly exceeded until guards release.
        # §10/R5: a CONTRACT concern is not cap-evictable either (its contract governs removal); the
        # pile is bounded instead by the contract's dedup/settlement + ordinary decay of pending ones.
        evictable = sorted((c for c in items if not c.acting and not c.is_contract),
                           key=lambda c: c.pressure)
        for c in evictable[:overflow]:
            log.info(
                "Concern cap for '%s' (%d > %d): evicting '%s' (pressure %.3f)",
                drive, len(items), self._max_per_drive, c.key, c.pressure,
            )
            self._concerns.pop(c.key, None)
