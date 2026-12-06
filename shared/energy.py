

def hp_energy(sequence, positions):
    """Return the standard HP energy of a valid conformation."""
    index_of = {pos: i for i, pos in enumerate(positions)}
    energy = 0
    for i, (x, y) in enumerate(positions):
        if sequence[i] != "H":
            continue
        for dx, dy in ((1, 0), (0, 1)):
            j = index_of.get((x + dx, y + dy))
            if j is not None and abs(i - j) > 1 and sequence[j] == "H":
                energy -= 1
    return energy
