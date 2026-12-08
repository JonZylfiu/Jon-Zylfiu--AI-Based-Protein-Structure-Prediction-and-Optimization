import random

from beam import beam_search
from sa import simulated_annealing
from shared import STANDARD_HP, is_valid_fold, track_performance


@track_performance
def hybrid_search(sequence, beam_width=50, num_starts=5, max_iterations=2_000,
                  initial_temp=2.0, final_temp=0.01, seed=None, params=STANDARD_HP,
                  *, counters):
    """Return the best fold and its energy for an HP-encoded sequence.

    Phase 1: Beam Search with width `beam_width` builds complete folds.
    Phase 2: SA runs `max_iterations` pivot moves from each of the best
    `num_starts` complete folds. The best fold of all runs is returned, so the
    result is never worse than Beam Search's own answer.

    Both phases share `counters`, so candidates and `history` (candidates
    explored, best energy so far) cover the whole run.

    Complexity: O(n^2 * B + K * I * n) time, O(n * B) memory for n residues,
    beam width B, K starts and I SA iterations per start.
    """
    if num_starts < 1:
        raise ValueError("num_starts must be at least 1")

    beam_search.__wrapped__(sequence, beam_width, params, counters=counters)
    starts = counters.pop("final_beam")[:num_starts]
    history = counters["history"]

    rng = random.Random(seed)
    best, best_energy = None, None
    for start in starts:
        fold, fold_energy = simulated_annealing.__wrapped__(
            sequence, max_iterations, initial_temp, final_temp,
            seed=rng.randrange(2**32), params=params, start=start, counters=counters)

        for explored, run_energy in counters["history"]:
            if run_energy < history[-1][1]:
                history.append((explored, run_energy))

        if best is None or fold_energy < best_energy:
            best, best_energy = fold, fold_energy

    history.append((counters["valid"] + counters["invalid"], best_energy))
    counters["history"] = history
    assert is_valid_fold(sequence, best)
    return best, best_energy
