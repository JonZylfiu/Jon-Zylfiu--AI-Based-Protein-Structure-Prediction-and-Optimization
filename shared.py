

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


def is_valid_fold(sequence, positions):
    """Return True if the sequence is valid, False otherwise."""
    if not sequence or len(sequence) != len(positions):
        return False

    for position in positions:
        if len(position) != 2 or any(type(coord) is not int for coord in position):
            return False

    if len(set(positions)) != len(positions):
        return False

    n = len(positions)
    for i in range(1, n):
        if manhattan_distance(positions[i - 1], positions[i]) != 1:
            return False

    return True


def manhattan_distance(point_a, point_b):
    """Return the Manhattan distance between two points."""
    return sum(abs(a - b) for a, b in zip(point_a, point_b))


HYDROPHOBIC = frozenset("GAPVLIMFYW")
POLAR = frozenset("STCNQKHRDE")

def to_hp(sequence: str) -> str:
    """Convert the amino acid sequence to HP."""
    sequence = sequence.strip().upper()
    if not sequence:
        raise ValueError("Amino acid sequence is empty")

    hp_sequence = []
    for residue in sequence:
        if residue in HYDROPHOBIC:
            hp_sequence.append("H")
        elif residue in POLAR:
            hp_sequence.append("P")
        else:
            raise ValueError(f"Invalid amino acid code: {residue!r}")

    return "".join(hp_sequence)


def straight_fold(sequence: str) -> list[tuple[int, int]]:
    """Return the straight fold amino acid sequence."""
    if not sequence:
        raise ValueError("Sequence must contain at least one residue")

    return [(i, 0) for i in range(len(sequence))]


def pivot_move(positions, pivot_index, *, clockwise=False):
    pivot_x, pivot_y = positions[pivot_index]
    candidate = positions[:pivot_index + 1]

    for x, y in positions[pivot_index + 1:]:
        dx = x - pivot_x
        dy = y - pivot_y

        if clockwise:
            dx, dy = dy, -dx
        else:
            dx, dy = -dy, dx

        candidate.append((pivot_x + dx, pivot_y + dy))

    return candidate
