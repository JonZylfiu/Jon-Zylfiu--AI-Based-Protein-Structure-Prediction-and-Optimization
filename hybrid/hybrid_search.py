import random

from beam import beam_search
from sa import simulated_annealing
from shared import STANDARD_HP, is_valid_fold, track_performance


@track_performance
def hybrid_search(sequence, beam_width=50, num_sa_starts=5, sa_iterations=2_000,
                  initial_temp=2.0, final_temp=0.01, seed=None, params=STANDARD_HP,
                  *, counters):
    """Return the best fold and its energy for an HP-encoded sequence.

    Phase 1: Beam Search with width `beam_width` builds complete folds.
    Phase 2: the best `num_sa_starts` complete folds of its last beam are
    selected (fewer if the beam holds fewer folds).
    Phase 3: SA runs `sa_iterations` pivot moves from each selected fold. The
    best fold of all runs is returned, so the result is never worse than Beam
    Search's own answer.

    Both phases share `counters`, so candidates and `history` (candidates
    explored, best energy so far) cover the whole run. `sa_runs` and
    `sa_iterations` record the SA budget actually used.

    Complexity: O(n^2 * B + K * I * n) time, O(n * B) memory for n residues,
    beam width B, K SA starts and I SA iterations per start.
    """
    if num_sa_starts < 1 or sa_iterations < 1:
        raise ValueError("num_sa_starts and sa_iterations must be at least 1")

    beam_search.__wrapped__(sequence, beam_width, params, counters=counters)
    starts = counters.pop("final_beam")[:num_sa_starts]
    history = counters["history"]
    beam_candidates = counters["valid"] + counters["invalid"]

    rng = random.Random(seed)
    best, best_energy = None, None
    for start in starts:
        fold, fold_energy = simulated_annealing.__wrapped__(
            sequence, sa_iterations, initial_temp, final_temp,
            seed=rng.randrange(2**32), params=params, start=start, counters=counters)

        for explored, run_energy in counters["history"]:
            if run_energy < history[-1][1]:
                history.append((explored, run_energy))

        if best is None or fold_energy < best_energy:
            best, best_energy = fold, fold_energy

    explored = counters["valid"] + counters["invalid"]
    history.append((explored, best_energy))
    counters["history"] = history
    counters["sa_runs"] = len(starts)
    counters["sa_iterations"] = explored - beam_candidates
    assert is_valid_fold(sequence, best)
    return best, best_energy
