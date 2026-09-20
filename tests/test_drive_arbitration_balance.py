"""Phase 2 — end-to-end drive-arbitration balance harness (map §9.3, final bullet).

This is the cross-drive fairness gate Phase-2 tuning must not regress, plus the no-starvation
target the bounded aging term (§7.3c) will turn green. It is deliberately a *pure-arbitration*
harness: a full ``DriveAccumulator`` (every optional drive on) with the concern store off, diffuse pressure set
directly, so it exercises ``_total_pressure`` / ``_fire_pressure`` and the winner-take-all arbiter
(``peek_ready``) WITHOUT the LLM/bridge. That keeps it deterministic and lets it assert the balance
laws directly on the mechanism that enforces them.

The setpoint oracle is IMPORTED from ``test_drive_registry`` (``_expected_arbitration_cap``) rather
than re-derived here, so there is exactly ONE independent oracle for the cap formula (map §9.3 note:
if Phase-2 makes caps dynamic, that oracle — not this file — must reproduce the dynamic formula).

Invariants:
  A. Overtakeability — no capped drive can dominate a drive with genuine pressure above its
     setpoint (the generalization of the novelty-only "no starve" guarantee to every capped drive).
  B. Cap ceiling — a saturated drive's ARBITRATION total equals its setpoint (capped) / max (not).
  C. Open-loop signal-not-dominate — integration/communication are capped just above threshold.
  D. No starvation over a run — RED until the §7.3c bounded aging term lands (xfail, strict).
"""
import pytest

from nmem_sym import config as sym_config
from nmem_sym import drives as drives_mod
from nmem_sym.drives import DriveAccumulator

# ONE oracle for the cap formula — imported, never re-derived (map §9.3 note).
from tests.test_drive_registry import _expected_arbitration_cap, CAPPED_DRIVES


@pytest.fixture
def full_acc(monkeypatch):
    """A full accumulator (all optional drives on, novelty cap on), concern store off.

    Mirrors ``test_drive_registry.all_drives_acc`` but also turns on ``novelty_concern_cap`` so
    novelty is one of the capped drives under test. Concerns stay off, so every arbitration total
    is exactly ``min(cap, drive.pressure)`` — diffuse pressure set directly is the whole input."""
    monkeypatch.setattr(sym_config.settings, "communication_drive_enabled", True)
    monkeypatch.setattr(sym_config.settings, "recall_drive_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_affective_integrity", True)
    monkeypatch.setattr(sym_config.settings, "companion_mode", True)  # construct the capped social drive
    monkeypatch.setattr(sym_config.settings, "maintain_drive_enabled", True)  # A8, also capped
    monkeypatch.setattr(sym_config.settings, "novelty_concern_cap", True)
    # This harness tests the BASE cap + §7.3c aging, which are maturity-independent; pin the §7.3b
    # maturity schedule OFF (it is default-ON in production) so caps equal the fixed setpoints here.
    # The maturity ON-path is covered by tests/test_drive_maturity.py.
    monkeypatch.setattr(sym_config.settings, "drives_maturity_schedule", False)
    return DriveAccumulator()


# ── B. Cap ceiling: a saturated drive's ARBITRATION total is bounded at its setpoint ──────────

def test_arbitration_total_capped_at_setpoint_for_every_drive(full_acc):
    """Saturate each drive's diffuse pressure to ``max_pressure``; its arbitration total must equal
    the setpoint (capped drives) or ``max_pressure`` (uncapped) — the structural ceiling that makes
    domination impossible. Arbitration-total-level companion to test_drive_registry's unit check on
    ``_arbitration_cap`` (this asserts the cap actually flows through ``_total_pressure``)."""
    acc = full_acc
    for name, drive in acc.drives.items():
        drive.pressure = drive.params.max_pressure
        total = acc._total_pressure(name, drive)
        assert total == _expected_arbitration_cap(name, drive), name
        if name in CAPPED_DRIVES:
            assert total < drive.params.max_pressure, f"{name} must be capped below max_pressure"
        else:
            assert total == drive.params.max_pressure, f"{name} must be uncapped"


# ── A. Overtakeability: a capped drive is beaten by genuine pressure above its setpoint ───────

@pytest.mark.parametrize("capped", sorted(CAPPED_DRIVES))
def test_capped_drive_is_overtaken_by_genuine_higher_pressure(full_acc, capped):
    """The anti-domination law for EVERY capped drive (§7.2 gap #1): saturate the capped drive so
    its arbitration total pins at its setpoint, then give an uncapped drive (guilt) real pressure
    just above that setpoint — the arbiter must pick the overtaker, not the saturated capped drive.
    This is the ex-novelty 'starve everyone' pathology proven impossible for coherence, uncertainty,
    competence, integration, communication AND novelty at once."""
    acc = full_acc
    capped_drive = acc.drives[capped]
    cap = acc._arbitration_cap(capped, capped_drive)
    capped_drive.pressure = capped_drive.params.max_pressure  # → arbitration total == setpoint

    overtaker = "guilt"  # uncapped (setpoint None), threshold 0.6 — can rise above any setpoint
    assert overtaker != capped and overtaker not in CAPPED_DRIVES
    acc.drives[overtaker].pressure = cap + 0.2  # genuine pressure above the capped drive's ceiling

    winner = acc.peek_ready()
    assert winner is not None and winner[0] == overtaker, (
        f"{capped} (cap={cap}) must be overtaken by {overtaker}, got {winner}")


# ── Piece-1 decision: the baseline relative priority is intentional (locked) ──────────────────

def test_relative_setpoint_priority_ordering_is_intentional(full_acc):
    """Phase-2 piece-1 decision (kept as-is; the maturity schedule re-weights this dynamically when
    on): the maturity-OFF BASELINE relative priority among the capped drives is INTENTIONAL, not the
    incidental by-product of independent Phase-1 tuning — so lock it, making any future change
    deliberate. competence > coherence == uncertainty > novelty, and ALL open-loop drives
    (integration, communication, social) sit strictly below every closed-loop capped drive so they
    can signal but never out-rank genuine in-repo needs (Law 3)."""
    acc = full_acc
    sp = {n: acc._arbitration_cap(n, acc.drives[n]) for n in (
        "competence", "coherence", "uncertainty", "novelty", "communication", "integration",
        "social")}
    # closed-loop capped hierarchy
    assert sp["competence"] > sp["coherence"] and sp["competence"] > sp["uncertainty"]
    assert sp["coherence"] == pytest.approx(sp["uncertainty"])
    assert sp["coherence"] > sp["novelty"] and sp["uncertainty"] > sp["novelty"]
    # open-loop drives below every closed-loop capped drive (signal-not-dominate baseline)
    closed_loop_min = min(sp["competence"], sp["coherence"], sp["uncertainty"], sp["novelty"])
    assert sp["communication"] < closed_loop_min
    assert sp["integration"] < closed_loop_min
    assert sp["social"] < closed_loop_min


# ── C. Open-loop drives signal but never dominate (Law 3) ─────────────────────────────────────

@pytest.mark.parametrize("open_loop", ["integration", "communication", "social"])
def test_open_loop_drive_capped_just_above_threshold(full_acc, open_loop):
    """Host-actuated open-loop drives must be able to SIGNAL (setpoint > threshold ⇒ can fire) but
    are capped 'just above' threshold so external pressure they cannot in-repo relieve can never let
    them dominate the arbiter (Law 3). This locks the *intent* of their absolute setpoints so Phase-2
    relative tuning doesn't accidentally promote an open loop into a dominator."""
    d = full_acc.drives[open_loop]
    sp = full_acc._arbitration_cap(open_loop, d)
    assert d.params.threshold < sp < d.params.max_pressure, (open_loop, sp)
    assert sp - d.params.threshold <= 0.2, (
        f"{open_loop} setpoint {sp} sits too far above threshold {d.params.threshold} "
        f"for a signal-not-dominate open loop")


# ── §7.3c aging-boost boundary properties (unit) ──────────────────────────────────────────────

@pytest.mark.parametrize("open_loop", ["integration", "communication", "social"])
def test_open_loop_drives_are_never_aged(full_acc, open_loop):
    """Law 3: an open-loop (host-actuated) drive is NEVER aged — boosting a drive that cannot
    in-repo relieve itself would manufacture unrelievable work. Even with heavy accrued starvation
    its boost stays 0."""
    acc = full_acc
    acc._starved_ticks[open_loop] = 10_000
    assert acc._aging_boost(open_loop, acc.drives[open_loop]) == 0.0


def test_configured_outward_action_drive_is_never_aged(full_acc, monkeypatch):
    """Law 3 under runtime config (codex finding 8): a drive whose relief action is made
    host-actuated via `drives_outward_actions` (e.g. novelty's 'explore' dispatched to nmem-act) is
    open-loop just like a statically host_actuated one, so it must never accrue an aging boost — even
    though its registry spec.host_actuated is False. Mirrors tick()'s async_action classification."""
    monkeypatch.setattr(sym_config.settings, "drives_outward_actions", ["explore"])
    acc = full_acc
    acc._starved_ticks["novelty"] = 10_000  # novelty's action is 'explore' → now outward/open-loop
    assert acc._aging_boost("novelty", acc.drives["novelty"]) == 0.0


def test_relief_engine_selected_outward_action_excludes_aging(full_acc, monkeypatch):
    """Law 3 under the relief engine (codex finding 9): open-loop classification must use the
    drive's ACTUALLY-selected relief action, not its registry default. With the engine on, if the
    action the relief selector picks for competence is configured outward, competence must not be
    aged — even though its spec default ('extract') is in-repo. Derives competence's selected action
    so the test is robust to relief.py's mapping rather than hardcoding it."""
    from nmem_sym.relief import select_relief_action
    monkeypatch.setattr(sym_config.settings, "drives_relief_engine", True)
    acc = full_acc
    action = select_relief_action("competence", None).action  # what the engine would dispatch
    monkeypatch.setattr(sym_config.settings, "drives_outward_actions", [action])
    acc._starved_ticks["competence"] = 10_000
    assert acc._relief_is_outward("competence", acc.drives["competence"]) is True
    assert acc._aging_boost("competence", acc.drives["competence"]) == 0.0


def test_aging_boost_disabled_is_zero(full_acc, monkeypatch):
    monkeypatch.setattr(sym_config.settings, "drives_aging_enabled", False)
    acc = full_acc
    acc._starved_ticks["uncertainty"] = 50
    assert acc._aging_boost("uncertainty", acc.drives["uncertainty"]) == 0.0


def test_aging_boost_is_zero_without_accrued_starvation(full_acc):
    """No accrued starvation ⇒ no boost ⇒ arbiter byte-identical to pure winner-take-all."""
    acc = full_acc
    for name, drive in acc.drives.items():
        assert acc._starved_ticks[name] == 0
        assert acc._aging_boost(name, drive) == 0.0


def test_aging_boost_grows_by_rate_then_saturates_at_cap(full_acc, monkeypatch):
    """Boost == min(cap, rate * starved_ticks): linear in starvation until it saturates at the cap
    (bounded — it guarantees a turn, never unbounded dominance)."""
    monkeypatch.setattr(sym_config.settings, "drives_aging_enabled", True)
    monkeypatch.setattr(sym_config.settings, "drives_aging_rate", 0.1)
    monkeypatch.setattr(sym_config.settings, "drives_aging_cap", 0.5)
    acc = full_acc
    d = acc.drives["uncertainty"]  # closed-loop
    for starved, expected in [(0, 0.0), (1, 0.1), (3, 0.3), (5, 0.5), (50, 0.5)]:
        acc._starved_ticks["uncertainty"] = starved
        assert acc._aging_boost("uncertainty", d) == pytest.approx(expected), starved


# ── D. No starvation over a run — the §7.3c bounded aging service guarantee ───────────────────
#
# End-to-end through the REAL arbiter loop (``tick``). To model a *persistent* unmet need (so the
# scenario is genuine starvation, not the winner being relieved and stepping aside), an honest no-op
# handler returns 0.0 for every intent — nothing discharges, so the dominant keeps its pressure and
# would win forever under pure winner-take-all. Time is advanced past every cooldown each round so
# both competitors are always eligible; dt=0 means no decay, so the only thing that changes across
# rounds is the accrued starvation ledger. The two tests are a matched pair: aging OFF ⇒ the starved
# drive never wins (the pathology); aging ON ⇒ it wins within a bounded number of rounds.

async def _run_arbitration(acc, monkeypatch, pressures, *, aging: bool, rounds: int):
    """Pin each named drive's diffuse pressure, run `rounds` real ticks with an honest no-op handler
    (returns 0.0 ⇒ nothing discharges ⇒ pressures hold steady) under a clock past every cooldown,
    and return the per-drive win Counter. The only thing that changes across rounds is the accrued
    starvation ledger — so these runs isolate the §7.3c aging dynamic."""
    from collections import Counter

    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)  # honor handler's 0.0
    monkeypatch.setattr(sym_config.settings, "drives_aging_enabled", aging)

    async def noop_handler(_intent):
        return 0.0  # acted, achieved nothing → no relief → the need persists

    acc.on_intent(noop_handler)

    clock = [10_000.0]
    monkeypatch.setattr(drives_mod.time, "monotonic", lambda: clock[0])
    for name, pressure in pressures.items():
        acc.drives[name].pressure = pressure

    wins: Counter = Counter()
    for _ in range(rounds):
        intents = await acc.tick(0.0)
        if intents:
            wins[intents[0].drive_name] += 1
        clock[0] += 100.0  # > every drive's cooldown → the pinned competitors are eligible each round
    return wins


@pytest.mark.asyncio
async def test_out_competed_closed_loop_drive_eventually_wins(full_acc, monkeypatch):
    """§7.3c: with aging ON, a chronically out-competed CLOSED-LOOP drive (uncertainty) must win a
    turn within a bounded number of rounds despite a persistent dominant (competence)."""
    wins = await _run_arbitration(
        full_acc, monkeypatch, {"competence": 3.0, "uncertainty": 1.2}, aging=True, rounds=60)
    assert wins["competence"] > 0, "competence should still win most rounds (it dominates)"
    assert wins["uncertainty"] > 0, (
        f"uncertainty must get a turn under bounded aging — no starvation: {dict(wins)}")


@pytest.mark.asyncio
async def test_without_aging_the_out_competed_drive_starves(full_acc, monkeypatch):
    """The matched control: with aging OFF, pure winner-take-all starves uncertainty for the whole
    run — proving the aging boost (not some incidental dynamic) is what buys the turn above."""
    wins = await _run_arbitration(
        full_acc, monkeypatch, {"competence": 3.0, "uncertainty": 1.2}, aging=False, rounds=60)
    assert wins["uncertainty"] == 0, (
        f"without aging the out-competed drive must starve (pure winner-take-all): {dict(wins)}")
    assert wins["competence"] == 60, f"competence should win every round with aging off: {dict(wins)}"


@pytest.mark.asyncio
async def test_all_closed_loop_capped_drives_rotate_under_contention(full_acc, monkeypatch):
    """§9.3 end-to-end balance: with all four closed-loop CAPPED drives saturated at once, aging +
    the relative setpoints must rotate attention so NONE starves and NONE monopolizes the whole run —
    the anti-domination law generalized from pairwise to the full intrinsic set. (The relative SHARES
    still reflect the setpoint hierarchy — competence's higher setpoint wins more often — which is the
    intended relative priority, not starvation.)"""
    from collections import Counter
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    acc = full_acc

    async def noop(_i):
        return 0.0
    acc.on_intent(noop)
    clk = [10_000.0]
    monkeypatch.setattr(drives_mod.time, "monotonic", lambda: clk[0])
    contenders = ["novelty", "coherence", "uncertainty", "competence"]
    for n in contenders:
        acc.drives[n].pressure = acc.drives[n].params.max_pressure  # each → capped at its setpoint

    wins: Counter = Counter()
    ROUNDS = 400
    for _ in range(ROUNDS):
        intents = await acc.tick(0.0)
        if intents:
            wins[intents[0].drive_name] += 1
        clk[0] += 200.0  # past every cooldown → all contend every round
    for n in contenders:
        assert wins[n] > 0, f"{n} starved over {ROUNDS} rounds — aging must give every genuine need a turn: {dict(wins)}"
    assert max(wins.values()) < ROUNDS * 0.8, f"a drive monopolized the run: {dict(wins)}"


@pytest.mark.asyncio
async def test_open_loop_never_out_competes_saturated_closed_loop(full_acc, monkeypatch):
    """Law 3 end-to-end: integration/communication (open-loop, capped just above threshold, never
    aged) SIGNAL but never win against saturated closed-loop drives — they can't monopolize attention
    on pressure they cannot in-repo relieve."""
    from collections import Counter
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    acc = full_acc

    async def noop(_i):
        return 0.0
    acc.on_intent(noop)
    clk = [10_000.0]
    monkeypatch.setattr(drives_mod.time, "monotonic", lambda: clk[0])
    for n in ("novelty", "coherence", "uncertainty", "competence", "integration", "communication"):
        acc.drives[n].pressure = acc.drives[n].params.max_pressure

    wins: Counter = Counter()
    for _ in range(200):
        intents = await acc.tick(0.0)
        if intents:
            wins[intents[0].drive_name] += 1
        clk[0] += 200.0
    assert wins["integration"] == 0 and wins["communication"] == 0, (
        f"open-loop drives must not out-compete saturated closed-loop drives: {dict(wins)}")


@pytest.mark.asyncio
async def test_maxed_guilt_keeps_right_of_way_under_aging(full_acc, monkeypatch):
    """Right-of-way invariant (codex finding 1): NO amount of accrued aging can let a capped drive
    overtake a genuinely-maxed UNCAPPED guilt — guilt 'must be able to seize the wheel'. Guilt sits
    at max (3.0) and wins every tick, so competence (capped 2.0) accrues starvation credit round
    after round; the max_pressure rank clamp + genuine-pressure tie-break must keep guilt winning
    EVERY tick regardless. (The bug: an unclamped boost let competence reach rank 3.05 > 3.0.)"""
    wins = await _run_arbitration(
        full_acc, monkeypatch, {"guilt": 3.0, "competence": 3.0}, aging=True, rounds=60)
    assert wins["guilt"] == 60, f"maxed guilt must keep right-of-way every tick: {dict(wins)}"
    assert "competence" not in wins, (
        f"an aged capped drive must never overtake a maxed guilt: {dict(wins)}")


@pytest.mark.asyncio
async def test_right_of_way_holds_with_unequal_max_pressure(full_acc, monkeypatch):
    """Right-of-way with unequal ceilings (codex finding 5): giving competence a custom
    max_pressure of 4.0 (setpoint still 2.0) must NOT let its aged rank climb past a saturated
    guilt at 3.0. The bound is the min max_pressure among UNCAPPED drives (guilt/recall = 3.0), not
    the aged drive's own ceiling, so guilt keeps right-of-way regardless of competence's ceiling."""
    acc = full_acc
    acc.drives["competence"].params.max_pressure = 4.0  # custom ceiling; arbitration setpoint stays 2.0
    wins = await _run_arbitration(
        acc, monkeypatch, {"guilt": 3.0, "competence": 4.0}, aging=True, rounds=60)
    assert wins["guilt"] == 60, f"maxed guilt must keep right-of-way despite unequal ceilings: {dict(wins)}"
    assert "competence" not in wins, (
        f"an aged high-ceiling capped drive must not overtake a saturated uncapped guilt: {dict(wins)}")


def test_meta_arbiter_bid_uses_boosted_rank_while_peek_ready_stays_genuine(full_acc):
    """Meta-arbiter bid vs introspection (codex findings 4 + 6): when aging elevates a low-pressure
    but heavily-starved drive to winner, the meta-arbiter must see its aging-boosted RANK (so an
    obligation can't perpetually preempt and — with reset-on-preempt — starve it), while the
    introspection/display path must still report the winner's GENUINE pressure (consistent with the
    per-drive state). Same winner from both; different reported value."""
    acc = full_acc
    acc.drives["competence"].pressure = 3.0   # genuine dominant, capped at 2.0
    acc.drives["novelty"].pressure = 0.75     # low genuine, over its 0.7 threshold
    acc._starved_ticks["novelty"] = 100        # heavily aged → outranks competence

    bid = acc.peek_arbitration_bid()
    assert bid is not None and bid[0] == "novelty", bid
    assert bid[1] > 2.0, f"meta-arbiter bid must be novelty's boosted rank, not 0.75: {bid}"

    peek = acc.peek_ready()
    assert peek is not None and peek[0] == "novelty", peek
    assert peek[1] == pytest.approx(0.75), (
        f"introspection must report novelty's GENUINE pressure, not the aging rank: {peek}")


@pytest.mark.asyncio
async def test_right_of_way_holds_for_effectively_uncapped_drive(full_acc, monkeypatch):
    """Right-of-way for an EFFECTIVELY-uncapped drive (codex finding 7): a drive whose declared
    setpoint fails the ``threshold < sp < max_pressure`` sanity gate is uncapped in practice (falls
    back to max_pressure) and can saturate — so it must be protected too. Set coherence's
    max_pressure to 1.5 (its setpoint 1.5 now fails the gate ⇒ effectively uncapped at 1.5); a
    saturated coherence must not be overtaken by an aged novelty, because the rank ceiling is
    computed from the EFFECTIVE cap (1.5), not from ``setpoint is None``."""
    acc = full_acc
    acc.drives["coherence"].params.max_pressure = 1.5  # setpoint 1.5 now fails the gate → uncapped
    # sanity: coherence is now effectively uncapped (cap == its max_pressure)
    assert acc._arbitration_cap("coherence", acc.drives["coherence"]) == 1.5
    wins = await _run_arbitration(
        acc, monkeypatch, {"coherence": 1.5, "novelty": 1.1}, aging=True, rounds=60)
    assert wins["coherence"] == 60, (
        f"saturated effectively-uncapped coherence must keep right-of-way: {dict(wins)}")
    assert "novelty" not in wins, f"aged novelty must not overtake saturated coherence: {dict(wins)}"


@pytest.mark.asyncio
async def test_starvation_credit_resets_when_drive_stops_competing(full_acc, monkeypatch):
    """Credit-leak fix (codex finding 2): starvation credit must NOT survive ticks where a drive
    isn't competing. A drive that loses a few rounds, then drops below threshold (need resolved or
    paused), then returns on fresh MODEST pressure must not carry its old boost and jump ahead of a
    genuine dominator — aging measures CONSECUTIVE competition, not lifetime credit."""
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "drives_aging_enabled", True)

    async def noop_handler(_intent):
        return 0.0

    acc = full_acc
    acc.on_intent(noop_handler)
    clock = [10_000.0]
    monkeypatch.setattr(drives_mod.time, "monotonic", lambda: clock[0])
    acc.drives["competence"].pressure = 3.0  # dominant (capped 2.0) throughout

    # Phase 1 — uncertainty competes and loses 5 rounds → accrues starvation credit.
    acc.drives["uncertainty"].pressure = 1.2
    for _ in range(5):
        await acc.tick(0.0)
        clock[0] += 100.0
    assert acc._starved_ticks["uncertainty"] == 5

    # Phase 2 — its need resolves: pressure falls below its 0.9 threshold for one tick.
    acc.drives["uncertainty"].pressure = 0.0
    await acc.tick(0.0)
    clock[0] += 100.0
    assert acc._starved_ticks["uncertainty"] == 0, "credit must reset the tick it stops competing"

    # Phase 3 — fresh MODEST pressure, genuinely below competence: it must NOT win on stale credit.
    acc.drives["uncertainty"].pressure = 1.3
    intents = await acc.tick(0.0)
    assert intents and intents[0].drive_name == "competence", (
        "with reset credit, fresh sub-dominant pressure must lose to the genuine dominator "
        "(a leaked 5-tick boost would have wrongly handed uncertainty the win)")


@pytest.mark.asyncio
async def test_obligation_preempted_ticks_do_not_accrue_aging(full_acc, monkeypatch):
    """Preempt-leak fix (codex finding 3): when the meta-arbiter preempts intrinsic firing for an
    obligation (`tick(allow_fire=False)`), NO intrinsic drive competed, so none may bank starvation
    credit. A drive that merely happened to be ready throughout the preemption must not accrue
    unearned priority and then beat a genuine dominator once firing resumes."""
    monkeypatch.setattr(sym_config.settings, "drives_honest_discharge", True)
    monkeypatch.setattr(sym_config.settings, "drives_aging_enabled", True)

    async def noop_handler(_intent):
        return 0.0

    acc = full_acc
    acc.on_intent(noop_handler)
    clock = [10_000.0]
    monkeypatch.setattr(drives_mod.time, "monotonic", lambda: clock[0])

    # uncertainty is ready (1.2) the whole time; competence is the eventual genuine dominant.
    acc.drives["uncertainty"].pressure = 1.2
    acc.drives["competence"].pressure = 3.0  # capped 2.0

    # 10 obligation-preempted ticks — the intrinsic arbiter never runs.
    for _ in range(10):
        intents = await acc.tick(0.0, allow_fire=False)
        assert intents == []  # nothing fires under preemption
        clock[0] += 100.0
    assert acc._starved_ticks["uncertainty"] == 0, "preempted ticks must not accrue aging credit"

    # Firing resumes: uncertainty (1.2) has NO unearned boost, so the dominant competence (2.0) wins.
    intents = await acc.tick(0.0)
    assert intents and intents[0].drive_name == "competence", (
        "a drive that was merely ready during preemption must not jump the genuine dominator")
