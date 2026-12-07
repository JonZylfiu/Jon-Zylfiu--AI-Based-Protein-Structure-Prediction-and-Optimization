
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


MOVE_LETTERS = {(1, 0): "R", (0, 1): "U", (-1, 0): "L", (0, -1): "D"}

def fold_to_moves(positions):
    """Return the fold as one letter per bond (R, U, L, D), e.g. 'RUL' for a square."""
    return "".join(MOVE_LETTERS[(x2 - x1, y2 - y1)]
                   for (x1, y1), (x2, y2) in zip(positions, positions[1:]))
