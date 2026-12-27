"""Learning-curve plot."""
from pathlib import Path

import numpy as np


def plot_returns(returns, path, title, window=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    window = window or max(len(returns) // 100, 1)
    smoothed = np.convolve(returns, np.ones(window) / window, mode="valid")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(window, len(returns) + 1), smoothed)
    ax.set(title=title, xlabel="Episode", ylabel=f"Return (mean of last {window})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
