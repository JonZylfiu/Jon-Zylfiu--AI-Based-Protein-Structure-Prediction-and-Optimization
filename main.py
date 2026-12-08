"""Entry point.

python main.py                          run the dataset experiments (writes results/)
python main.py --sequence ACDEFGHIKLM   fold one amino acid sequence with both algorithms
"""
import argparse

from beam import beam_search
from experiments import RESULTS_DIR, run_experiments
from sa import simulated_annealing
from shared import EnergyParams, fold_to_moves, is_valid_fold, to_hp
from shared.visualization import plot_convergence, plot_fold


def fold_sequence(args):
    """Fold one sequence with both algorithms, print the results and save the plots."""
    sequence = to_hp(args.sequence)
    params = EnergyParams(hh=args.hh, hp=args.hp, pp=args.pp)
    print(f"HP sequence: {sequence} (length {len(sequence)})\n")

    runs = {
        "Beam Search": beam_search(sequence, beam_width=args.beam_width, params=params),
        "SA": simulated_annealing(sequence, max_iterations=args.sa_iterations,
                                  seed=args.seed, params=params),
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    for algorithm, ((fold, energy), metrics) in runs.items():
        print(f"{algorithm}")
        print(f"  energy:      {energy:g}")
        print(f"  valid fold:  {is_valid_fold(sequence, fold)}")
        print(f"  candidates:  {metrics['candidates']} "
              f"({metrics['valid']} valid, {metrics['invalid']} invalid)")
        if "pruned" in metrics:
            print(f"  pruned:      {metrics['pruned']}")
        print(f"  time:        {metrics['elapsed_seconds']:.3f} s")
        print(f"  peak memory: {metrics['peak_memory_kib']:.1f} KiB")
        print(f"  moves:       {fold_to_moves(fold)}")
        print(f"  coordinates: {fold}")

        name = "beam" if algorithm == "Beam Search" else "sa"
        path = RESULTS_DIR / f"custom_fold_{name}.png"
        fig, _ = plot_fold(sequence, fold, title=f"{algorithm}: E = {energy:g}")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  plot:        {path}\n")

    path = RESULTS_DIR / "custom_convergence.png"
    fig, _ = plot_convergence({
        "Beam Search (best partial fold)": runs["Beam Search"][1]["history"],
        "SA": runs["SA"][1]["history"],
    }, title=f"Convergence (n = {len(sequence)})")
    fig.savefig(path, dpi=150)
    print(f"Convergence plot: {path}")


def main():
    parser = argparse.ArgumentParser(description="2D HP protein folding with SA and Beam Search.")
    parser.add_argument("--sequence", help="amino acid sequence to fold; omit to run the experiments")
    parser.add_argument("--beam-width", type=int, default=50, help="Beam Search width B (default 50)")
    parser.add_argument("--sa-iterations", type=int, default=10_000,
                        help="SA iteration budget (default 10000)")
    parser.add_argument("--seed", type=int, default=0, help="SA random seed (default 0)")
    parser.add_argument("--hh", type=float, default=-1.0, help="H-H contact energy (default -1)")
    parser.add_argument("--hp", type=float, default=0.0, help="H-P contact energy (default 0)")
    parser.add_argument("--pp", type=float, default=0.0, help="P-P contact energy (default 0)")
    args = parser.parse_args()

    if args.sequence:
        try:
            fold_sequence(args)
        except (ValueError, RuntimeError) as error:
            parser.error(str(error))
    else:
        run_experiments()


if __name__ == "__main__":
    main()
