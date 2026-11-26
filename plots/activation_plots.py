import matplotlib.pyplot as plt
import numpy as np

from algorithms.activations import make_activation


def plot_activations():
    z = np.linspace(-5, 5, 400)
    activations = [
        ("elu", "ELU"),
        ("softplus", "Softplus"),
        ("swish", "Swish"),
        ("identity", "Identity (выходной слой)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True, layout="constrained")
    for ax, (name, title) in zip(axes.flat, activations):
        ax.plot(z, make_activation(name).forward(z))
        ax.axhline(0, color="0.6", linewidth=0.8)
        ax.axvline(0, color="0.6", linewidth=0.8)
        ax.set_title(title)
        ax.grid(alpha=0.2)

    fig.supxlabel("$z$")
    fig.supylabel(r"$\varphi(z)$")
    plt.show()
