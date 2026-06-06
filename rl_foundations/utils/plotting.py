from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless backend for scripts/CI
import matplotlib.pyplot as plt

from rl_foundations.core.types import History


def _moving_average(values: list[float], window: int):
    """Apply moving average smoothing to a list of values."""
    if window <= 1 or len(values) < window:
        return np.asarray(values, dtype=float)
    return np.convolve(values, np.ones(window) / window, mode="valid")


def plot_learning_curves(
    histories: dict[str, History],
    out_path: str,
    window: int = 50,
    title: str = "Learning curves",
) -> None:
    """Plot smoothed episode-return curves for several agents and save to PNG."""
    plt.figure(figsize=(8, 5))
    for label, hist in histories.items():
        smoothed = _moving_average(hist.returns, window)
        plt.plot(smoothed, label=label)
    plt.xlabel("Episode")
    plt.ylabel(f"Return (moving avg, window={window})")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
