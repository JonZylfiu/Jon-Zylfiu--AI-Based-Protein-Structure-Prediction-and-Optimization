"""Run SA, Beam Search and the hybrid on dataset proteins of several lengths and save the results.

Usage (from the project root): python main.py
Writes results/results.csv, results/summary.md and the plots in results/.
"""
import csv
import math
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")

from beam import beam_search
from hybrid import hybrid_search
from sa import simulated_annealing
from shared import fold_to_moves, is_valid_fold, to_hp
from shared.visualization import save_plots

DATA_FILE = Path(__file__).parent / "data" / "proteinas_test.csv"
RESULTS_DIR = Path(__file__).parent / "results"

LENGTHS = (50, 100, 150, 200, 250, 300)
PROTEINS_PER_LENGTH = 3
SA_SEEDS = range(5)
SA_ITERATIONS = 10_000
BEAM_WIDTH = 50
HYBRID_SA_STARTS = 5
HYBRID_SA_ITERATIONS = 2_000


def pick_proteins():
    """Return the first PROTEINS_PER_LENGTH dataset proteins of each length."""
    with DATA_FILE.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    picked = []
    for length in LENGTHS:
        matches = [row for row in rows if len(row["sequence"]) == length]
        picked.extend(matches[:PROTEINS_PER_LENGTH])
    return picked


def log10_search_space(n):
    """log10 of 3^(n-2): folds once the first bond is fixed and no step goes back."""
    return (n - 2) * math.log10(3)


def run_all(proteins):
    """Run every algorithm on every protein; return one result dict per run and the folds."""
    runs, folds = [], {}
    for protein in proteins:
        sequence = to_hp(protein["sequence"])
        n = len(sequence)
        print(f"{protein['protein_id']} (n={n})", flush=True)

        jobs = [("Beam Search", None, lambda: beam_search(sequence, beam_width=BEAM_WIDTH))]
        jobs += [("SA", seed, lambda seed=seed: simulated_annealing(
                     sequence, max_iterations=SA_ITERATIONS, seed=seed)) for seed in SA_SEEDS]
        jobs += [("Hybrid", seed, lambda seed=seed: hybrid_search(
                     sequence, beam_width=BEAM_WIDTH, num_sa_starts=HYBRID_SA_STARTS,
                     sa_iterations=HYBRID_SA_ITERATIONS, seed=seed)) for seed in SA_SEEDS]

        for algorithm, seed, job in jobs:
            (fold, energy), metrics = job()
            folds[protein["protein_id"], algorithm, seed] = (sequence, fold, energy,
                                                            metrics["history"])
            runs.append({
                "protein_id": protein["protein_id"],
                "length": n,
                "h_fraction": round(sequence.count("H") / n, 3),
                "algorithm": algorithm,
                "seed": "" if seed is None else seed,
                "energy": int(energy),
                "valid": is_valid_fold(sequence, fold),
                "candidates": metrics["candidates"],
                "valid_candidates": metrics["valid"],
                "invalid_candidates": metrics["invalid"],
                "pruned": metrics.get("pruned", ""),
                "sa_runs": 1 if algorithm == "SA" else metrics.get("sa_runs", 0),
                "sa_iterations": (metrics["candidates"] if algorithm == "SA"
                                  else metrics.get("sa_iterations", 0)),
                "log10_search_space": round(log10_search_space(n), 1),
                "time_s": round(metrics["elapsed_seconds"], 3),
                "peak_memory_kib": round(metrics["peak_memory_kib"], 1),
                "fold": fold_to_moves(fold),
            })
    return runs, folds


def summarise(runs):
    """Average the runs per length; 'best' is the best seed per protein, averaged over proteins."""
    rows = []
    for n in LENGTHS:
        beam = [r for r in runs if r["length"] == n and r["algorithm"] == "Beam Search"]
        sa = [r for r in runs if r["length"] == n and r["algorithm"] == "SA"]
        hybrid = [r for r in runs if r["length"] == n and r["algorithm"] == "Hybrid"]
        sa_best = [min(r["energy"] for r in sa if r["protein_id"] == b["protein_id"]) for b in beam]
        hybrid_best = [min(r["energy"] for r in hybrid if r["protein_id"] == b["protein_id"])
                       for b in beam]
        rows.append({
            "length": n,
            "beam_energy": mean(r["energy"] for r in beam),
            "sa_mean_energy": mean(r["energy"] for r in sa),
            "sa_best_energy": mean(sa_best),
            "hybrid_mean_energy": mean(r["energy"] for r in hybrid),
            "hybrid_best_energy": mean(hybrid_best),
            "beam_time_s": mean(r["time_s"] for r in beam),
            "sa_time_s": mean(r["time_s"] for r in sa),
            "hybrid_time_s": mean(r["time_s"] for r in hybrid),
            "beam_candidates": mean(r["candidates"] for r in beam),
            "sa_candidates": mean(r["candidates"] for r in sa),
            "hybrid_candidates": mean(r["candidates"] for r in hybrid),
            "beam_memory_kib": mean(r["peak_memory_kib"] for r in beam),
            "sa_memory_kib": mean(r["peak_memory_kib"] for r in sa),
            "hybrid_memory_kib": mean(r["peak_memory_kib"] for r in hybrid),
            "sa_valid_moves": mean(r["valid_candidates"] / r["candidates"] for r in sa),
            "log10_search_space": log10_search_space(n),
            "all_valid": all(r["valid"] for r in beam + sa + hybrid),
        })
    return rows


def write_csv(runs):
    with (RESULTS_DIR / "results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=runs[0].keys())
        writer.writeheader()
        writer.writerows(runs)


def write_summary(summary):
    lines = [
        f"Settings: {PROTEINS_PER_LENGTH} proteins per length, beam width {BEAM_WIDTH}, "
        f"SA {SA_ITERATIONS} iterations x {len(SA_SEEDS)} seeds, hybrid {HYBRID_SA_STARTS} SA starts "
        f"x {HYBRID_SA_ITERATIONS} SA iterations x {len(SA_SEEDS)} seeds. Values are means over proteins.",
        "",
        "| Length | Beam E | SA mean E | SA best E | Hybrid mean E | Hybrid best E "
        "| Beam time (s) | SA time (s) | Hybrid time (s) "
        "| Beam candidates | SA candidates | Hybrid candidates | SA valid moves "
        "| Beam memory (KiB) | SA memory (KiB) | Hybrid memory (KiB) | Search space | All valid |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summary:
        lines.append(
            f"| {s['length']} | {s['beam_energy']:.1f} | {s['sa_mean_energy']:.1f} "
            f"| {s['sa_best_energy']:.1f} | {s['hybrid_mean_energy']:.1f} "
            f"| {s['hybrid_best_energy']:.1f} | {s['beam_time_s']:.2f} | {s['sa_time_s']:.2f} "
            f"| {s['hybrid_time_s']:.2f} | {s['beam_candidates']:.0f} | {s['sa_candidates']:.0f} "
            f"| {s['hybrid_candidates']:.0f} | {s['sa_valid_moves']:.0%} "
            f"| {s['beam_memory_kib']:.0f} | {s['sa_memory_kib']:.0f} | {s['hybrid_memory_kib']:.0f} "
            f"| 10^{s['log10_search_space']:.0f} | {'yes' if s['all_valid'] else 'NO'} |"
        )
    (RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def run_experiments():
    """Run both algorithms on the dataset and save the CSV, summary table and plots."""
    RESULTS_DIR.mkdir(exist_ok=True)
    runs, folds = run_all(pick_proteins())
    write_csv(runs)
    summary = summarise(runs)
    write_summary(summary)
    save_plots(summary, folds, RESULTS_DIR)
