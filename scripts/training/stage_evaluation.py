"""Score the fixed validation starts for one reverse-curriculum round.

Adapted from A2R's contact RL paired evaluation and success-gated curriculum
on A800. The seed derivation is from A2R's OmniReset groups.py at 72bb2041.
"""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
import hashlib
from typing import Literal


Outcome = Literal["success", "failure", "timeout"]


@dataclass(frozen=True)
class EvaluationStart:
    """Identity of the snapshot and seed used for one evaluation episode."""

    scene_id: str
    sample_id: int
    reset_ref: str
    seed: int


@dataclass(frozen=True)
class StageEvaluation:
    successes: int
    failures: int
    timeouts: int

    @property
    def episodes(self) -> int:
        return self.successes + self.failures + self.timeouts

    @property
    def success_rate(self) -> float:
        return self.successes / self.episodes

    def meets_threshold(self, threshold: float = 0.95) -> bool:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("The success threshold must be between zero and one.")
        return self.success_rate >= threshold


def stream_seed(seed: int, stream: str) -> int:
    """Derive a reproducible 63-bit seed for a named train or evaluation stream."""
    return int.from_bytes(hashlib.sha256(f"{int(seed)}:{stream}".encode()).digest()[:8], "big") >> 1


def score_fixed_starts(
    expected_starts: Iterable[EvaluationStart],
    results: Iterable[tuple[EvaluationStart, Outcome]],
) -> StageEvaluation:
    """Require one terminal outcome per restored start in the validation bank.

    Pass the reset identities reported by the simulator with the outcomes.
    A rollout timeout counts toward the denominator. Missing, repeated, or
    mismatched reset identities invalidate the evaluation.
    """
    expected = tuple(expected_starts)
    pending = set(expected)
    if not pending or len(pending) != len(expected):
        raise ValueError("The validation bank must contain unique starts and cannot be empty.")

    counts: Counter[Outcome] = Counter()
    for start, outcome in results:
        if start not in pending:
            raise ValueError(f"Unexpected or repeated validation start {start!r}.")
        if outcome not in ("success", "failure", "timeout"):
            raise ValueError(f"Invalid episode outcome {outcome!r} for {start!r}.")
        pending.remove(start)
        counts[outcome] += 1

    if pending:
        raise ValueError(f"Missing outcomes for {len(pending)} validation starts.")
    return StageEvaluation(counts["success"], counts["failure"], counts["timeout"])
