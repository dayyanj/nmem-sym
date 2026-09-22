"""
Emotional appraisal for nmem-sym.

Constructs emotional categories from the InteroceptiveState dimensions
using a constructionist model — the same arousal can become fear, excitement,
or anger depending on context and appraisal.

Three-layer appraisal:
1. Primary: Is this relevant? Positive/negative? Surprising?
2. Secondary: Can I cope? Do I have knowledge? Track record?
3. Tertiary: Getting better or worse? How important? Goal-relevant?

The emotion category emerges from dimensional region matching in PAD+energy+stability
space. Categories are NOT hardcoded emotions — they're labels for regions in
continuous dimensional space. New patterns can emerge.

Opt-in via NMEM_SYM_EMOTION_ENABLED=1.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from . import config
from .interoception import InteroceptiveState

if TYPE_CHECKING:
    from .drives import Intent

log = logging.getLogger(__name__)


# ── Data types ──────────────────────────────────────────────

@dataclass
class AppraisalResult:
    """Constructed emotional state from dimensional + contextual analysis."""
    # Dimensional (copied from InteroceptiveState)
    arousal: float = 0.3
    valence: float = 0.0
    dominance: float = 0.5
    energy: float = 0.5
    stability: float = 0.8

    # Constructed category (emergent from dimensions + context)
    category: str = "neutral"
    intensity: float = 0.0      # 0-1

    # Action tendency (from emotion → behavior mapping)
    action_tendency: str = "consolidate"

    # Appraisal layers
    primary: dict = field(default_factory=dict)
    secondary: dict = field(default_factory=dict)
    tertiary: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        """Serialize for storage/viz."""
        return {
            'arousal': round(self.arousal, 4),
            'valence': round(self.valence, 4),
            'dominance': round(self.dominance, 4),
            'energy': round(self.energy, 4),
            'stability': round(self.stability, 4),
            'category': self.category,
            'intensity': round(self.intensity, 4),
            'action_tendency': self.action_tendency,
            'primary': self.primary,
            'secondary': self.secondary,
            'tertiary': self.tertiary,
        }


# ── Emotion regions ────────────────────────────────────────
# Each region defines constraints on 2-3 dimensions. The category is
# selected by nearest-center scoring, not hard boundaries.
# New regions can be added without changing any code.

EMOTION_REGIONS: list[dict] = [
    {
        "name": "anxiety",
        "arousal": (0.6, 1.0),
        "valence": (-1.0, -0.2),
        "dominance": (0.0, 0.4),
        "action": "avoid",
    },
    {
        # Guilt (0.9.0): letting a requestor down — negative valence with only
        # moderate arousal and low dominance (a settled sense of having failed,
        # distinct from anxiety's high-arousal dread).
        "name": "guilt",
        "arousal": (0.35, 0.65),
        "valence": (-1.0, -0.3),
        "dominance": (0.0, 0.4),
        "action": "make_amends",
    },
    {
        # Shame (A7b): chronic self-deception — "I am the kind of thing that avoids hard truths".
        # Self-focused rather than act-focused: MORE negative valence and MUCH lower dominance than
        # guilt (a loss of agency), with a sunken, low-moderate arousal. Accumulated epistemic guilt
        # drags valence+dominance here; the affective fork reads this state to brake self-deception.
        # Shame's signature is the loss of AGENCY (very low dominance), so it's dominance-driven:
        # a settled, mildly-negative, VERY-low-dominance state (below guilt's dominance band). This
        # is reachable when carried guilt has crushed dominance AND the agent has disengaged (low
        # arousal), distinct from the agitated 'overwhelm/anxiety' of actively scrambling to fix it.
        "name": "shame",
        "arousal": (0.15, 0.6),
        "valence": (-1.0, -0.15),
        "dominance": (0.0, 0.2),
        "action": "withdraw",
    },
    {
        "name": "frustration",
        "arousal": (0.6, 1.0),
        "valence": (-1.0, -0.1),
        "dominance": (0.5, 1.0),
        "action": "persist",
    },
    {
        "name": "curiosity",
        "arousal": (0.4, 0.9),
        "valence": (0.0, 1.0),
        "dominance": (0.3, 1.0),
        "action": "approach",
    },
    {
        "name": "excitement",
        "arousal": (0.7, 1.0),
        "valence": (0.2, 1.0),
        "dominance": (0.3, 1.0),
        "action": "approach",
    },
    {
        "name": "satisfaction",
        "arousal": (0.0, 0.5),
        "valence": (0.1, 1.0),
        "dominance": (0.5, 1.0),
        "action": "consolidate",
    },
    {
        "name": "flow",
        "arousal": (0.5, 0.9),
        "valence": (0.2, 1.0),
        "energy": (0.5, 1.0),
        "action": "continue",
    },
    {
        "name": "resignation",
        "arousal": (0.0, 0.4),
        "valence": (-1.0, -0.1),
        "energy": (0.0, 0.4),
        "action": "seek",
    },
    {
        "name": "boredom",
        "arousal": (0.0, 0.3),
        "valence": (-0.3, 0.1),
        "energy": (0.3, 0.7),
        "action": "approach",
    },
    {
        "name": "calm",
        "arousal": (0.0, 0.35),
        "valence": (0.0, 0.5),
        "stability": (0.6, 1.0),
        "action": "consolidate",
    },
    {
        "name": "melancholy",
        "arousal": (0.1, 0.4),
        "valence": (-0.6, -0.1),
        "stability": (0.0, 0.4),
        "action": "seek",
    },
    {
        "name": "overwhelm",
        "arousal": (0.8, 1.0),
        "valence": (-0.5, 0.0),
        "energy": (0.0, 0.3),
        "action": "freeze",
    },
]

# Dimensions available for region matching
_DIMENSION_NAMES = ("arousal", "valence", "dominance", "energy", "stability")


# ── Appraiser ──────────────────────────────────────────────

class Appraiser:
    """Constructs emotional states from dimensional interoceptive data.

    Pure arithmetic — no LLM, no DB queries. Uses only the
    InteroceptiveState and drive intents as input.
    """

    def __init__(self):
        self._prev_result: AppraisalResult | None = None
        self._prev_category: str | None = None
        self._category_duration_ticks: int = 0

    def appraise(
        self,
        state: InteroceptiveState,
        intents: list["Intent"] | None = None,
    ) -> AppraisalResult:
        """Construct emotional state from dimensions + context.

        Three-layer appraisal:
        1. Primary: relevance, valence sign, surprise
        2. Secondary: coping potential, knowledge, track record
        3. Tertiary: trend, importance, goal relevance
        """
        # Primary appraisal
        primary = self._primary_appraisal(state, intents)

        # Secondary appraisal (from interoceptive source signals)
        secondary = self._secondary_appraisal(state)

        # Tertiary appraisal (trend + context)
        tertiary = self._tertiary_appraisal(state, intents)

        # Classify into emotional category — T076: the tertiary context now bends the category and
        # intensity, so the same raw dimensions no longer map to one fixed emotion regardless of it.
        category, intensity, action_tendency = _classify(state, tertiary)

        # Track category transitions
        if category != self._prev_category:
            self._category_duration_ticks = 0
        else:
            self._category_duration_ticks += 1
        self._prev_category = category

        result = AppraisalResult(
            arousal=state.arousal,
            valence=state.valence,
            dominance=state.dominance,
            energy=state.energy,
            stability=state.stability,
            category=category,
            intensity=intensity,
            action_tendency=action_tendency,
            primary=primary,
            secondary=secondary,
            tertiary=tertiary,
        )

        self._prev_result = result
        return result

    def _primary_appraisal(
        self, state: InteroceptiveState, intents: list | None,
    ) -> dict:
        """Is this relevant? Positive/negative? Surprising?"""
        signals = state.source_signals

        # Relevance: any drive pressure above 0.5
        max_pressure = max(
            signals.get('drive_pressures', {}).values(),
            default=0.0,
        )
        relevance = max_pressure > 0.5

        # Valence sign
        valence_sign = "positive" if state.valence > 0 else "negative" if state.valence < 0 else "neutral"

        # Surprise: arousal changed significantly from recent EWMA
        surprise = False
        if self._prev_result is not None:
            arousal_diff = abs(state.arousal - self._prev_result.arousal)
            surprise = arousal_diff > 0.15

        return {
            "relevance": relevance,
            "valence_sign": valence_sign,
            "surprise": surprise,
            "max_drive_pressure": round(max_pressure, 3),
        }

    def _secondary_appraisal(self, state: InteroceptiveState) -> dict:
        """Can I cope? Do I have knowledge? Track record?"""
        signals = state.source_signals
        return {
            "coping": round(signals.get('myelination_ratio', 0.0), 3),
            "knowledge": round(signals.get('prediction_accuracy', 0.5), 3),
            "track_record": round(signals.get('hypothesis_hit_rate', 0.2), 3),
        }

    def _tertiary_appraisal(
        self, state: InteroceptiveState, intents: list | None,
    ) -> dict:
        """Getting better or worse? How important? Goal-relevant?"""
        # Trend: compare current valence to previous
        trend = "stable"
        if self._prev_result is not None:
            diff = state.valence - self._prev_result.valence
            if diff > 0.05:
                trend = "improving"
            elif diff < -0.05:
                trend = "declining"

        # Importance: from drive pressure
        signals = state.source_signals
        importance = signals.get('drive_pressure_mean', 0.3)

        # Goal relevance: any intents present
        goal_relevant = bool(intents)

        return {
            "trend": trend,
            "importance": round(importance, 3),
            "goal_relevant": goal_relevant,
        }


# T076: how much the 3-layer appraisal CONTEXT bends the dimensional classification. Small, bounded
# nudges so context tips only borderline cases (the raw dimensions still dominate) — a declining
# trend favours a context-congruent negative emotion, importance/goal-relevance make the state felt
# more intensely. context=None (every unit-test call) → byte-identical to the pre-T076 behaviour.
_TREND_CATEGORY_BIAS = 0.1
_IMPORTANCE_INTENSITY = 0.3
_GOAL_INTENSITY = 0.15


def _classify(state: InteroceptiveState, context: dict | None = None) -> tuple[str, float, str]:
    """Find the best-matching emotion region for the current state.

    Uses nearest-center scoring in dimensional space. Regions define
    ranges on 2-3 dimensions. Score = how close to center of each range.
    Fallback to "neutral" if no region scores above 0.

    ``context`` is the tertiary appraisal (``trend`` / ``importance`` / ``goal_relevant``, T076):
    it nudges a plausible candidate toward a trend-congruent valence and scales intensity by how
    much the situation matters — so the same raw dimensions no longer map to one fixed emotion
    regardless of appraised context. ``None`` = dimensions only (byte-identical).

    Returns: (category, intensity, action_tendency)
    """
    trend = (context or {}).get("trend", "stable")
    trend_dir = {"declining": -1, "improving": 1}.get(trend, 0)

    best_name = "neutral"
    best_score = 0.0
    best_action = "consolidate"

    for region in EMOTION_REGIONS:
        # A7b: the shame region only participates when affective integrity is on — otherwise a
        # low-valence/low-dominance state keeps its prior classification (guilt), so enabling the
        # emotion system alone is behaviour-preserving.
        if region["name"] == "shame" and not config.settings.drives_affective_integrity:
            continue
        score = 0.0
        checks = 0

        for dim in _DIMENSION_NAMES:
            if dim not in region:
                continue

            lo, hi = region[dim]
            val = getattr(state, dim)

            if lo <= val <= hi:
                # Inside range — score by proximity to center
                center = (lo + hi) / 2
                width = (hi - lo) / 2
                if width > 0:
                    score += 1.0 - abs(val - center) / width
                else:
                    score += 1.0
            else:
                # Outside range — penalty proportional to distance
                dist = max(lo - val, val - hi, 0)
                score -= dist * 2

            checks += 1

        if checks > 0:
            normalized = score / checks
            # T076: only bias an already-plausible candidate (normalized > 0), so context tips
            # borderline classifications without resurrecting an implausible region. A declining
            # trend rewards negative-valence regions (and penalises positive), improving the reverse.
            if trend_dir and normalized > 0.0 and "valence" in region:
                lo, hi = region["valence"]
                polarity = 1 if (lo + hi) / 2 > 0 else -1 if (lo + hi) / 2 < 0 else 0
                normalized = max(0.0, normalized + _TREND_CATEGORY_BIAS * trend_dir * polarity)
            if normalized > best_score:
                best_name = region["name"]
                best_score = normalized
                best_action = region.get("action", "consolidate")

    intensity = min(1.0, max(0.0, best_score))
    # T076: an important, goal-relevant situation is FELT more intensely (bounded).
    if context:
        importance = float(context.get("importance", 0.0) or 0.0)
        goal_relevant = 1.0 if context.get("goal_relevant") else 0.0
        intensity = min(1.0, intensity * (1.0 + _IMPORTANCE_INTENSITY * importance
                                          + _GOAL_INTENSITY * goal_relevant))
    return best_name, intensity, best_action
