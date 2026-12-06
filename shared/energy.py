"""Energy function for lattice protein folds.

E(S) = E_interaction + E_collision + E_structure

E_interaction
    Sum over every topological contact: a pair of residues i, j that are
    lattice neighbours (Manhattan distance 1) but not chain neighbours
    (|i - j| > 1). Each contact adds the weight for its residue types:
    `hh` for H-H, `hp` for H-P / P-H and `pp` for P-P. Negative weights
    attract, positive weights repel. The standard HP model is hh=-1, hp=pp=0:
    hydrophobic residues are rewarded for being buried next to each other.

E_collision
    `collision` times the number of residue pairs that share a lattice cell.
    Valid folds always have zero collisions. The term lets an algorithm score
    invalid intermediate structures instead of only rejecting them.

E_structure
    `compactness` times the radius of gyration, i.e. the RMS distance of the
    residues from their centre of mass. A positive weight favours compact,
    globular folds over stretched-out ones.

The objective is to minimise E(S).
"""
from collections import defaultdict
from dataclasses import dataclass
from math import sqrt

NEIGHBOUR_OFFSETS = ((1, 0), (0, 1))  # half of the 4 directions: count each contact once


@dataclass(frozen=True)
class EnergyParams:
    hh: float = -1.0
    hp: float = 0.0
    pp: float = 0.0
    collision: float = 10.0
    compactness: float = 0.0

    def contact_weight(self, a, b):
        if a == b:
            return self.hh if a == "H" else self.pp
        return self.hp


STANDARD_HP = EnergyParams()


def energy_terms(sequence, positions, params=STANDARD_HP):
    """Return the energy terms of a fold and their total as a dict."""
    if len(sequence) != len(positions):
        raise ValueError("Sequence and positions must have the same length")

    residues_at = defaultdict(list)
    for i, pos in enumerate(positions):
        residues_at[pos].append(i)

    interaction = 0.0
    for i, (x, y) in enumerate(positions):
        for dx, dy in NEIGHBOUR_OFFSETS:
            for j in residues_at.get((x + dx, y + dy), ()):
                if abs(i - j) > 1:
                    interaction += params.contact_weight(sequence[i], sequence[j])

    overlapping_pairs = sum(k * (k - 1) // 2 for k in map(len, residues_at.values()))
    collision = params.collision * overlapping_pairs

    structure = 0.0
    if params.compactness:
        structure = params.compactness * radius_of_gyration(positions)

    return {
        "interaction": interaction,
        "collision": collision,
        "structure": structure,
        "total": interaction + collision + structure,
    }


def energy(sequence, positions, params=STANDARD_HP):
    """Return E(S) for a fold under the given parameters."""
    return energy_terms(sequence, positions, params)["total"]


def hp_energy(sequence, positions):
    """Return the standard HP energy (-1 per H-H contact) as an int."""
    return int(energy(sequence, positions, STANDARD_HP))


def radius_of_gyration(positions):
    n = len(positions)
    cx = sum(x for x, _ in positions) / n
    cy = sum(y for _, y in positions) / n
    return sqrt(sum((x - cx) ** 2 + (y - cy) ** 2 for x, y in positions) / n)

