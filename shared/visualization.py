import matplotlib.pyplot as plt


def plot_fold(sequence, positions, *, title="HP lattice fold"):
    fig, ax = plt.subplots()
    x, y = zip(*positions)

    ax.plot(x, y, color="gray", linewidth=1, zorder=1)

    for residue, color in [("H", "black"), ("P", "white")]:
        points = [point for label, point in zip(sequence, positions)
                  if label == residue]
        if points:
            xs, ys = zip(*points)
            ax.scatter(xs, ys, color=color, edgecolors="black",
                       label=residue, zorder=2)

    ax.set_aspect("equal")
    ax.set(xlabel="x", ylabel="y", title=title)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    return fig, ax


def plot_by_length(lengths, series, *, ylabel, title):
    """Line chart with one line per algorithm; `series` maps label -> y values."""
    fig, ax = plt.subplots()
    for label, values in series.items():
        ax.plot(lengths, values, marker="o", label=label)

    ax.set(xlabel="Sequence length (residues)", ylabel=ylabel, title=title)
    ax.grid(alpha=0.3)
    ax.legend()
    return fig, ax


def plot_convergence(histories, *, title="Convergence"):
    """Best energy vs candidates explored; `histories` maps label -> [(candidates, energy), ...]."""
    fig, ax = plt.subplots()
    for label, history in histories.items():
        xs, ys = zip(*history)
        ax.step(xs, ys, where="post", label=label)

    ax.set(xlabel="Candidates explored", ylabel="Best energy so far", title=title)
    ax.grid(alpha=0.3)
    ax.legend()
    return fig, ax


def save_plots(summary, folds, results_dir):
    """Save the energy, time and convergence charts and the best fold of each algorithm."""
    lengths = [s["length"] for s in summary]

    fig, _ = plot_by_length(lengths, {
        "Beam Search": [s["beam_energy"] for s in summary],
        "SA (mean of seeds)": [s["sa_mean_energy"] for s in summary],
        "SA (best seed)": [s["sa_best_energy"] for s in summary],
        "Hybrid (mean of seeds)": [s["hybrid_mean_energy"] for s in summary],
    }, ylabel="Energy (lower is better)", title="Final energy vs sequence length")
    fig.savefig(results_dir / "energy_vs_length.png", dpi=150)

    fig, _ = plot_by_length(lengths, {
        "Beam Search": [s["beam_time_s"] for s in summary],
        "SA (one run)": [s["sa_time_s"] for s in summary],
        "Hybrid (one run)": [s["hybrid_time_s"] for s in summary],
    }, ylabel="Execution time (s)", title="Execution time vs sequence length")
    fig.savefig(results_dir / "time_vs_length.png", dpi=150)

    protein_id = next(key[0] for key in folds)
    for algorithm, name in (("Beam Search", "beam"), ("SA", "sa"), ("Hybrid", "hybrid")):
        options = [value for key, value in folds.items() if key[:2] == (protein_id, algorithm)]
        sequence, fold, energy, _ = min(options, key=lambda value: value[2])
        fig, _ = plot_fold(sequence, fold, title=f"{algorithm}: {protein_id}, E = {energy:.0f}")
        fig.savefig(results_dir / f"fold_{name}.png", dpi=150, bbox_inches="tight")

    protein_id = list(folds)[-1][0]
    n = len(folds[protein_id, "Beam Search", None][0])
    fig, _ = plot_convergence({
        "Beam Search (best partial fold)": folds[protein_id, "Beam Search", None][3],
        "SA (seed 0)": folds[protein_id, "SA", 0][3],
        "Hybrid (seed 0)": folds[protein_id, "Hybrid", 0][3],
    }, title=f"Convergence: {protein_id} (n = {n})")
    fig.savefig(results_dir / "convergence.png", dpi=150)

    plt.close("all")
