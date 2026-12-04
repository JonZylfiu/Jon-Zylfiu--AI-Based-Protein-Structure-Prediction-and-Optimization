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
    ax.legend()
    return fig, ax
