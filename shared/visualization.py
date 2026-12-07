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
