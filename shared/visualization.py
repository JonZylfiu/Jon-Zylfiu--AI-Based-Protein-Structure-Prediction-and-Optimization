import matplotlib.pyplot as plt


def plot_fold(sequence, positions, *, title="HP lattice fold"):
    fig, ax = plt.subplots()
    x, y = zip(*positions)

    # Draw the chain in sequence order, then place the residues on top.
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
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))  # outside, so no residue is hidden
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


def save_plots(summary, folds, results_dir):
    """Save the energy and time comparison charts and the best fold of each algorithm."""
    lengths = [s["length"] for s in summary]

    fig, _ = plot_by_length(lengths, {
        "Beam Search": [s["beam_energy"] for s in summary],
        "SA (mean of seeds)": [s["sa_mean_energy"] for s in summary],
        "SA (best seed)": [s["sa_best_energy"] for s in summary],
    }, ylabel="Energy (lower is better)", title="Final energy vs sequence length")
    fig.savefig(results_dir / "energy_vs_length.png", dpi=150)

    fig, _ = plot_by_length(lengths, {
        "Beam Search": [s["beam_time_s"] for s in summary],
        "SA (one run)": [s["sa_time_s"] for s in summary],
    }, ylabel="Execution time (s)", title="Execution time vs sequence length")
    fig.savefig(results_dir / "time_vs_length.png", dpi=150)


    protein_id = next(key[0] for key in folds)
    for algorithm, name in (("Beam Search", "beam"), ("SA", "sa")):
        options = [value for key, value in folds.items() if key[:2] == (protein_id, algorithm)]
        sequence, fold, energy = min(options, key=lambda value: value[2])
        fig, _ = plot_fold(sequence, fold, title=f"{algorithm}: {protein_id}, E = {energy:.0f}")
        fig.savefig(results_dir / f"fold_{name}.png", dpi=150, bbox_inches="tight")

    plt.close("all")
