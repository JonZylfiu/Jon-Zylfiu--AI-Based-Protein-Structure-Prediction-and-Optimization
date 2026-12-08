from shared import STANDARD_HP, energy, is_valid_fold, track_performance

DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))
DOWN = (0, -1)


def _bounding_box_area(fold):
    xs, ys = zip(*fold)
    return (max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1)


@track_performance
def beam_search(sequence, beam_width=100, params=STANDARD_HP, *, counters):
    """Return the best fold and its energy for an HP-encoded sequence.

    Grow the chain one residue at a time; at each step extend every fold in
    the beam in all free directions and keep the `beam_width` best children
    (lowest energy under `params`, then smallest bounding box).

    Search-space reduction: residues 0 and 1 are fixed at (0,0) and (1,0) and
    the first turn must go up (removes rotations/reflections); occupied cells
    are never entered; at most `beam_width` folds survive each level.

    Complexity: O(n^2 * B) time, O(n * B) memory for n residues, beam width B.
    `pruned` counts valid partial folds dropped because they fell outside the beam.
    `history` lists (candidates explored, energy of the best partial fold) per level.
    `final_beam` holds the complete folds of the last level, best first (used by the hybrid).
    """
    if beam_width < 1:
        raise ValueError("Beam width must be at least 1")
    if not sequence:
        raise ValueError("Sequence must contain at least one residue")

    counters["pruned"] = 0
    counters["history"] = [(0, 0)]
    beam = [[(0, 0), (1, 0)][:len(sequence)]]

    for i in range(2, len(sequence)):
        children = []
        for fold in beam:
            x, y = fold[-1]
            occupied = set(fold)
            still_straight = fold[-1] == (i - 1, 0)
            for dx, dy in DIRECTIONS:
                if still_straight and (dx, dy) == DOWN:
                    continue
                new_pos = (x + dx, y + dy)
                if new_pos in occupied:
                    counters["invalid"] += 1
                    continue
                counters["valid"] += 1
                children.append(fold + [new_pos])

        if not children:
            raise RuntimeError("Every partial fold in the beam was trapped; increase beam_width")

        prefix = sequence[:i + 1]
        children.sort(key=lambda f: (energy(prefix, f, params), _bounding_box_area(f)))
        counters["pruned"] += max(0, len(children) - beam_width)
        beam = children[:beam_width]
        explored = counters["valid"] + counters["invalid"]
        counters["history"].append((explored, energy(prefix, beam[0], params)))

    counters["final_beam"] = beam
    best = beam[0]
    assert is_valid_fold(sequence, best)
    return best, energy(sequence, best, params)
