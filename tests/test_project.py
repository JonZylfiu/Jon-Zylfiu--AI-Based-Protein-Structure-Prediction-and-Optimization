"""Correctness tests. Run from the project root: pytest"""
import random
from itertools import product

import pytest

from beam import beam_search
from hybrid import hybrid_search
from sa import simulated_annealing
from shared import energy, fold_to_moves, is_valid_fold, pivot_move, straight_fold, to_hp

SQUARE = [(0, 0), (1, 0), (1, 1), (0, 1)]
STEPS = ((1, 0), (0, 1), (-1, 0), (0, -1))
SEQUENCES = ["H", "HP", "HPH", "HPPH", "HPHPPHHPHPPHPHHPPHPH", "PPPPPPPPPP"]


def brute_force_best_energy(sequence):
    """Try every walk of the chain on the grid and return the lowest energy."""
    best = 0
    for moves in product(STEPS, repeat=len(sequence) - 1):
        fold = [(0, 0)]
        for dx, dy in moves:
            x, y = fold[-1]
            fold.append((x + dx, y + dy))
        if is_valid_fold(sequence, fold):
            best = min(best, energy(sequence, fold))
    return best


def test_connected_fold_is_valid():
    """A connected chain with no overlaps is valid."""
    assert is_valid_fold("HPPH", SQUARE)


def test_overlap_is_invalid():
    """Two residues on the same cell make the fold invalid."""
    assert not is_valid_fold("HPP", [(0, 0), (1, 0), (0, 0)])


def test_gap_or_diagonal_is_invalid():
    """Consecutive residues must be exactly one grid step apart."""
    assert not is_valid_fold("HP", [(0, 0), (1, 1)])
    assert not is_valid_fold("HP", [(0, 0), (2, 0)])


def test_length_mismatch_and_empty_are_invalid():
    """Folds that do not match the sequence length are rejected."""
    assert not is_valid_fold("HPH", [(0, 0), (1, 0)])
    assert not is_valid_fold("", [])


def test_fold_to_moves():
    """A fold is written as one direction letter per bond."""
    assert fold_to_moves(SQUARE) == "RUL"
    assert fold_to_moves([(0, 0)]) == ""


def test_pivot_move_keeps_chain_connected():
    """A pivot move rotates the tail and leaves the head in place."""
    fold = pivot_move(straight_fold("HPHPH"), 2, clockwise=True)
    assert is_valid_fold("HPHPH", fold)
    assert fold[:3] == [(0, 0), (1, 0), (2, 0)]


def test_one_hh_contact():
    """A square HPPH fold has one H-H contact, so E = -1."""
    assert energy("HPPH", SQUARE) == -1


def test_consecutive_h_residues_are_not_contacts():
    """Chain neighbours never count; a square HHHH has only the 0-3 contact."""
    assert energy("HH", [(0, 0), (1, 0)]) == 0
    assert energy("HHHH", straight_fold("HHHH")) == 0
    assert energy("HHHH", SQUARE) == -1


def test_only_hh_contacts_count():
    """Contacts involving a P residue add no energy."""
    assert energy("PPPP", SQUARE) == 0
    assert energy("HPPP", SQUARE) == 0


def test_two_contacts():
    """A U-shaped HHPPHH fold has two H-H contacts, so E = -2."""
    fold = [(0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (0, 1)]
    assert energy("HHPPHH", fold) == -2


def test_overlap_is_penalised():
    """Overlapping residues add a positive collision penalty."""
    assert energy("HPH", [(0, 0), (1, 0), (0, 0)]) > 0


def test_mapping():
    """Amino acids map to H or P, ignoring case."""
    assert to_hp("avkd") == "HHPP"


@pytest.mark.parametrize("bad", ["", "AXB"])
def test_bad_input(bad):
    """Empty sequences and unknown letters are rejected."""
    with pytest.raises(ValueError):
        to_hp(bad)


@pytest.mark.parametrize("sequence", SEQUENCES)
def test_simulated_annealing_returns_valid_folds(sequence):
    """SA returns a valid fold whose reported energy is correct."""
    (fold, score), metrics = simulated_annealing(sequence, max_iterations=2_000, seed=0)
    assert is_valid_fold(sequence, fold)
    assert score == energy(sequence, fold)
    assert metrics["candidates"] == metrics["valid"] + metrics["invalid"]


def test_simulated_annealing_is_reproducible():
    """The same seed gives the same SA result."""
    sequence = "HPHPPHHPHPPHPHHPPHPH"
    first, _ = simulated_annealing(sequence, max_iterations=1_000, seed=7)
    second, _ = simulated_annealing(sequence, max_iterations=1_000, seed=7)
    assert first == second


@pytest.mark.parametrize("sequence", SEQUENCES)
def test_beam_search_returns_valid_folds(sequence):
    """Beam search returns a valid fold whose reported energy is correct."""
    (fold, score), _ = beam_search(sequence, beam_width=20)
    assert is_valid_fold(sequence, fold)
    assert score == energy(sequence, fold)


def test_wide_beam_matches_brute_force():
    """With no pruning, beam search finds the true optimum."""
    sequence = "HHPHPHPH"
    (_, score), metrics = beam_search(sequence, beam_width=10_000)
    assert metrics["pruned"] == 0
    assert score == brute_force_best_energy(sequence)


def test_trapped_beam_raises():
    """If every partial fold in a narrow beam is trapped, Beam Search fails clearly
    instead of returning an incomplete fold; a wider beam folds the same sequence."""
    sequence = "PPPPHPHHHPPHPHPHPPHHPHPPHPPPPPHPHHPH"
    with pytest.raises(RuntimeError):
        beam_search(sequence, beam_width=2)
    with pytest.raises(RuntimeError):
        hybrid_search(sequence, beam_width=2)
    (fold, _), _ = beam_search(sequence, beam_width=3)
    assert is_valid_fold(sequence, fold)


def test_bad_parameters_raise():
    """Invalid algorithm parameters raise ValueError."""
    with pytest.raises(ValueError):
        beam_search("HPH", beam_width=0)
    with pytest.raises(ValueError):
        simulated_annealing("HPH", max_iterations=0)
    with pytest.raises(ValueError):
        hybrid_search("HPH", num_sa_starts=0)
    with pytest.raises(ValueError):
        hybrid_search("HPH", sa_iterations=0)


def test_simulated_annealing_rejects_invalid_start():
    """SA only starts from a complete, valid fold."""
    with pytest.raises(ValueError):
        simulated_annealing("HPPH", start=SQUARE[:3])
    with pytest.raises(ValueError):
        simulated_annealing("HPPH", start=[(0, 0), (1, 0), (0, 0), (0, 1)])


def test_simulated_annealing_never_worse_than_start():
    """SA keeps the best fold seen, so it never returns worse than its start."""
    sequence = "HPHPPHHPHPPHPHHPPHPH"
    (start, start_energy), _ = beam_search(sequence, beam_width=20)
    (fold, score), _ = simulated_annealing(sequence, max_iterations=500, seed=0, start=start)
    assert is_valid_fold(sequence, fold)
    assert score <= start_energy


def test_beam_search_final_beam_is_complete_and_valid():
    """The folds handed to SA by the hybrid are complete, valid and best first."""
    sequence = "HPHPPHHPHPPHPHHPPHPH"
    (_, score), metrics = beam_search(sequence, beam_width=20)
    final_beam = metrics["final_beam"]
    assert all(is_valid_fold(sequence, fold) for fold in final_beam)
    assert energy(sequence, final_beam[0]) == score


@pytest.mark.parametrize("sequence", SEQUENCES)
def test_hybrid_returns_valid_folds(sequence):
    """The hybrid returns a valid fold whose reported energy is correct."""
    (fold, score), metrics = hybrid_search(sequence, beam_width=20, sa_iterations=500, seed=0)
    assert is_valid_fold(sequence, fold)
    assert score == energy(sequence, fold)
    assert metrics["candidates"] == metrics["valid"] + metrics["invalid"]


@pytest.mark.parametrize("beam_width, num_sa_starts, sa_iterations", [
    (2, 1, 100),
    (50, 1, 200),
    (10, 5, 300),
    (3, 10, 100),
])
def test_hybrid_budget(beam_width, num_sa_starts, sa_iterations):
    """The hybrid uses exactly the requested budget and is never worse than Beam Search."""
    sequence = "HPHPPHHPHPPHPHHPPHPH"
    (_, beam_score), beam_metrics = beam_search(sequence, beam_width=beam_width)
    (fold, score), metrics = hybrid_search(sequence, beam_width=beam_width,
                                           num_sa_starts=num_sa_starts,
                                           sa_iterations=sa_iterations, seed=0)
    sa_runs = min(num_sa_starts, len(beam_metrics["final_beam"]))
    assert is_valid_fold(sequence, fold)
    assert score == energy(sequence, fold) <= beam_score
    assert metrics["sa_runs"] == sa_runs
    assert metrics["sa_iterations"] == sa_runs * sa_iterations
    assert metrics["candidates"] == beam_metrics["candidates"] + sa_runs * sa_iterations


def test_hybrid_with_fewer_folds_than_starts():
    """With fewer complete folds than requested starts, SA runs once per fold."""
    (fold, score), metrics = hybrid_search("HPH", num_sa_starts=5, sa_iterations=50, seed=0)
    assert metrics["sa_runs"] == 2
    assert is_valid_fold("HPH", fold) and score == energy("HPH", fold)


def test_hybrid_returns_best_of_all_sa_runs():
    """The returned energy is the best over all SA runs, not the first or the last one."""
    sequence = "PPHPPPPPPHHPHHPHPHHPPHPP"
    (_, score), _ = hybrid_search(sequence, beam_width=4, num_sa_starts=4,
                                  sa_iterations=300, seed=3)
    _, beam_metrics = beam_search(sequence, beam_width=4)
    rng = random.Random(3)
    run_scores = [simulated_annealing(sequence, max_iterations=300, seed=rng.randrange(2**32),
                                      start=start)[0][1]
                  for start in beam_metrics["final_beam"]]
    assert run_scores == [-3, -3, -5, -3]
    assert score == min(run_scores)


def test_hybrid_is_reproducible():
    """The same seed gives the same hybrid result."""
    sequence = "HPHPPHHPHPPHPHHPPHPH"
    first, _ = hybrid_search(sequence, beam_width=5, sa_iterations=500, seed=7)
    second, _ = hybrid_search(sequence, beam_width=5, sa_iterations=500, seed=7)
    assert first == second


@pytest.mark.parametrize("algorithm", [
    lambda s: beam_search(s, beam_width=20),
    lambda s: simulated_annealing(s, max_iterations=2_000, seed=0),
    lambda s: hybrid_search(s, beam_width=20, sa_iterations=500, seed=0),
])
@pytest.mark.parametrize("sequence", SEQUENCES)
def test_convergence_history(algorithm, sequence):
    """The convergence curve never gets worse and ends at the returned energy."""
    (_, score), metrics = algorithm(sequence)
    energies = [e for _, e in metrics["history"]]
    candidates = [c for c, _ in metrics["history"]]
    assert energies[-1] == score
    assert energies == sorted(energies, reverse=True)
    assert candidates == sorted(candidates)
    assert candidates[-1] <= metrics["candidates"]
