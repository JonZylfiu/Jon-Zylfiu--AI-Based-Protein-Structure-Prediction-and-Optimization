import math
import random
from shared import STANDARD_HP, energy, is_valid_fold, pivot_move, straight_fold
from shared import track_performance


@track_performance
def simulated_annealing(sequence, initial_temp=2.0, cooling_rate=0.995,
                        seed=None, params=STANDARD_HP, *, counters):
    """Return the best fold and its energy for an HP-encoded sequence."""
    if initial_temp <= 0 or not 0 < cooling_rate < 1:
        raise ValueError("Use a positive temperature and a cooling rate in (0, 1)")

    rng = random.Random(seed)
    current = straight_fold(sequence)
    current_energy = energy(sequence, current, params)
    best, best_energy = current, current_energy
    temperature = initial_temp

    if len(sequence) < 3:
        return best, best_energy

    while temperature > 0.01:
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

        temperature *= cooling_rate

    return best, best_energy
