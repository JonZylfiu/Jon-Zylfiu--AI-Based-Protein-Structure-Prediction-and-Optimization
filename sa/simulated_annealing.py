import math
import random
from shared import STANDARD_HP, energy, is_valid_fold, pivot_move, straight_fold
from shared import track_performance


@track_performance
def simulated_annealing(sequence, max_iterations=10_000, initial_temp=2.0,
                        final_temp=0.01, seed=None, params=STANDARD_HP, *, counters):
    """Return the best fold and its energy for an HP-encoded sequence.

    Start from a straight chain and try `max_iterations` random pivot moves.
    A better (or equal) fold is always accepted; a worse one is accepted with
    probability exp(-delta / T). T cools geometrically from `initial_temp` to
    `final_temp` over the run, so `max_iterations` is the computational budget.

    `history` lists (candidates explored, best energy so far) at each improvement.

    Complexity: O(max_iterations * n) time, O(n) memory for n residues.
    """
    if initial_temp <= final_temp or final_temp <= 0 or max_iterations < 1:
        raise ValueError("Use initial_temp > final_temp > 0 and max_iterations >= 1")

    rng = random.Random(seed)
    current = straight_fold(sequence)
    current_energy = energy(sequence, current, params)
    best, best_energy = current, current_energy
    # Convergence curve: (candidates explored, best energy so far) at each improvement.
    counters["history"] = [(0, best_energy)]

    if len(sequence) < 3:
        return best, best_energy

    cooling_rate = (final_temp / initial_temp) ** (1 / max_iterations)
    temperature = initial_temp

    for _ in range(max_iterations):
        pivot_index = rng.randrange(1, len(sequence) - 1)
        clockwise = rng.choice([True, False])
        candidate = pivot_move(current, pivot_index, clockwise=clockwise)

        valid = is_valid_fold(sequence, candidate)
        counters["valid" if valid else "invalid"] += 1

        if valid:
            candidate_energy = energy(sequence, candidate, params)
            delta = candidate_energy - current_energy

            if delta <= 0 or rng.random() < math.exp(-delta / temperature):
                current, current_energy = candidate, candidate_energy

                if current_energy < best_energy:
                    best, best_energy = current, current_energy
                    explored = counters["valid"] + counters["invalid"]
                    counters["history"].append((explored, best_energy))

        temperature *= cooling_rate

    counters["history"].append((max_iterations, best_energy))  # curve runs to the end
    return best, best_energy
