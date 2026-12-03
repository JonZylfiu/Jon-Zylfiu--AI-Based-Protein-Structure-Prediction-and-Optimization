from .lattice import manhattan_distance

def hp_energy(sequence, positions):
    """Return the standard HP energy of a valid conformation."""
    energy = 0

    for i, residue in enumerate(sequence):
        if residue != "H":
            continue

        for j in range(i + 2, len(sequence)):
            if sequence[j] != "H":
                continue

            distance = manhattan_distance(positions[i], positions[j])
            if distance == 1:
                energy -= 1

    return energy
