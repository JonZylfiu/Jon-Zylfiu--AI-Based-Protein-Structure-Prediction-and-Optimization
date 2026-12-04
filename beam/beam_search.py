import heapq

from shared import is_valid_fold, track_performance

DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))
UP, DOWN = (0, 1), (0, -1)

def _bounding_box_area(state):
    min_x, max_x, min_y, max_y = state["bbox"]
    return (max_x - min_x + 1) * (max_y - min_y + 1)


def _rank(state):
    """Lower is better: energy first, then compactness as a tie-breaker."""
    return state["energy"], _bounding_box_area(state)


def _expand(sequence, state, counters):
    """Yield every valid child of a partial fold, one residue longer."""
    positions = state["positions"]
    occupied = state["occupied"]
    index = len(positions)
    last_x, last_y = positions[-1]
    is_h = sequence[index] == "H"

    for dx, dy in DIRECTIONS:
        # Symmetry reduction: while the chain is still a straight line on the
        # x-axis, the first turn may only go up (down is its mirror image).
        if not state["turned"] and (dx, dy) == DOWN:
            continue

        new_pos = (last_x + dx, last_y + dy)
        if new_pos in occupied:
            counters["invalid"] += 1
            continue
        counters["valid"] += 1

        energy = state["energy"]
        if is_h:
            nx, ny = new_pos
            for ddx, ddy in DIRECTIONS:
                j = occupied.get((nx + ddx, ny + ddy))
                if j is not None and j != index - 1 and sequence[j] == "H":
                    energy -= 1

        min_x, max_x, min_y, max_y = state["bbox"]
        new_occupied = dict(occupied)
        new_occupied[new_pos] = index
        yield {
            "positions": positions + [new_pos],
            "occupied": new_occupied,
            "energy": energy,
            "turned": state["turned"] or (dx, dy) == UP,
            "bbox": (
                min(min_x, new_pos[0]), max(max_x, new_pos[0]),
                min(min_y, new_pos[1]), max(max_y, new_pos[1]),
            ),
        }


@track_performance
def beam_search(sequence, beam_width=100, *, counters):
    """Return the best fold and its energy for an HP-encoded sequence.

    The chain is grown one residue at a time on the 2D square lattice. At each
    step every partial fold in the beam is extended in all free directions and
    only the `beam_width` best children (lowest energy, then smallest bounding
    box) are kept.

    Search-space reduction:
      * beam width: at most k partial folds survive each level instead of ~3^n;
      * symmetry: residues 0 and 1 are fixed at (0,0) and (1,0), and the first
        turn is forced upwards, removing the 8 rotations/reflections;
      * self-avoidance: occupied cells are never expanded, so invalid folds
        are pruned the moment they would be created.

    Complexity (n residues, beam width k): each of the n levels generates at
    most 3k children, each copied in O(n) -> O(n^2 * k) time; the beam and its
    children hold O(n * k) memory.

    Besides the shared valid/invalid counts, `pruned` counts the valid partial
    folds discarded because they fell outside the beam.
    """
    if beam_width < 1:
        raise ValueError("Beam width must be at least 1")
    if not sequence:
        raise ValueError("Sequence must contain at least one residue")

    if len(sequence) == 1:
        return [(0, 0)], 0

    counters["pruned"] = 0
    beam = [{
        "positions": [(0, 0), (1, 0)],
        "occupied": {(0, 0): 0, (1, 0): 1},
        "energy": 0,
        "turned": False,
        "bbox": (0, 1, 0, 0),
    }]

    for _ in range(2, len(sequence)):
        valid_before = counters["valid"]
        children = (child for state in beam for child in _expand(sequence, state, counters))
        beam = heapq.nsmallest(beam_width, children, key=_rank)
        generated = counters["valid"] - valid_before
        if not beam:
            raise RuntimeError("Every partial fold in the beam was trapped; increase beam_width")
        counters["pruned"] += generated - len(beam)

    best = min(beam, key=_rank)
    assert is_valid_fold(sequence, best["positions"])
    return best["positions"], best["energy"]
