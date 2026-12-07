from collections import defaultdict
from dataclasses import dataclass
from math import sqrt

NEIGHBOUR_OFFSETS = ((1, 0), (0, 1))   # right, up: each pair is counted once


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


def energy(sequence, positions, params=STANDARD_HP, *, breakdown=False):
    """Return E(S) = E_interaction + E_collision + E_structure for a fold.

    With the default STANDARD_HP params, a valid fold scores -1 per H-H
    contact; each pair of residues sharing a cell adds `params.collision`.
    With breakdown=True, return a dict of the three terms and their total.
    """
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
    if params.compactness and positions:
        structure = params.compactness * radius_of_gyration(positions)

    total = interaction + collision + structure
    if breakdown:
        return {"interaction": interaction, "collision": collision,
                "structure": structure, "total": total}
    return total


def radius_of_gyration(positions):
    """RMS distance of the residues from their centre of mass."""
    n = len(positions)
    cx = sum(x for x, _ in positions) / n
    cy = sum(y for _, y in positions) / n
    return sqrt(sum((x - cx) ** 2 + (y - cy) ** 2 for x, y in positions) / n)
