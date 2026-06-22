"""Matplotlib helpers. Uses the Agg backend so plots render headless."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _xy(history, key="success_rate"):
    xs = [x for x, _ in history]
    ys = [m[key] for _, m in history]
    return xs, ys


def plot_comparison(real_history, syn_history, target, offline_size, outpath,
                    title="Sample efficiency: synthetic warm-start vs real-only",
                    real_to_target=None, syn_to_target=None):
    """The headline M4 plot: success rate vs real-environment interactions."""
    os.makedirs(os.path.dirname(os.path.abspath(outpath)), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5.5))

    rx, ry = _xy(real_history)
    sx, sy = _xy(syn_history)

    ax.plot(rx, ry, "-o", color="#c0392b", label="real-only baseline", markersize=4)
    ax.plot(sx, sy, "-o", color="#2471a3", label="synthetic warm-start", markersize=4)

    # mark where the offline data is "spent" — the synthetic curve's true origin
    ax.axvline(offline_size, color="#2471a3", ls=":", alpha=0.5)
    ax.annotate("offline data\ncollected", (offline_size, 0.02),
                color="#2471a3", fontsize=8, ha="center", va="bottom")

    ax.axhline(target, color="gray", ls="--", alpha=0.7, label=f"target = {target:g}")

    for x_to, color, name in [
        (real_to_target, "#c0392b", "real-only"),
        (syn_to_target, "#2471a3", "synthetic"),
    ]:
        if x_to is not None:
            ax.axvline(x_to, color=color, ls="--", alpha=0.4)
            ax.annotate(f"{name}\n{x_to:,.0f}", (x_to, target),
                        color=color, fontsize=8, ha="left", va="top",
                        xytext=(4, -4), textcoords="offset points")

    if real_to_target and syn_to_target and syn_to_target > 0:
        speedup = real_to_target / syn_to_target
        ax.set_title(f"{title}\nspeedup to target ≈ {speedup:.1f}x", fontsize=11)
    else:
        ax.set_title(title, fontsize=11)

    ax.set_xlabel("real-environment interactions (offline data + on-policy)")
    ax.set_ylabel("task success rate")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(outpath, dpi=130)
    plt.close(fig)
    return outpath


def plot_comparison_bands(series, target, offline_size, outpath,
                          title="Sample efficiency (mean ± std over seeds)"):
    """Headline M4 plot with variance bands.

    ``series`` is a list of dicts, each:
        {label, color, x (1d grid), mean (1d), std (1d), to_target (scalar or None)}
    """
    os.makedirs(os.path.dirname(os.path.abspath(outpath)), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    for s in series:
        x, mean, std = s["x"], s["mean"], s["std"]
        ax.plot(x, mean, "-", color=s["color"], label=s["label"], linewidth=2)
        ax.fill_between(x, mean - std, mean + std, color=s["color"], alpha=0.18)
        if s.get("to_target") is not None:
            ax.axvline(s["to_target"], color=s["color"], ls="--", alpha=0.35)

    ax.axvline(offline_size, color="gray", ls=":", alpha=0.5)
    ax.annotate("offline data\ncollected", (offline_size, 0.02),
                color="gray", fontsize=8, ha="center", va="bottom")
    ax.axhline(target, color="black", ls="--", alpha=0.6, label=f"target = {target:g}")

    ax.set_title(title, fontsize=11)
    ax.set_xlabel("real-environment interactions (offline data + on-policy)")
    ax.set_ylabel("task success rate")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(outpath, dpi=130)
    plt.close(fig)
    return outpath

def plot_bars(labels, groups, ylabel, outpath, title=""):
    """Grouped bar chart. ``groups`` is a list of (series_label, values)."""
    os.makedirs(os.path.dirname(os.path.abspath(outpath)), exist_ok=True)
    n = len(labels)
    k = len(groups)
    width = 0.8 / max(k, 1)
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, (label, vals) in enumerate(groups):
        xs = [j + (i - (k - 1) / 2) * width for j in range(n)]
        bars = ax.bar(xs, vals, width=width, label=label)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.25, axis="y")
    if k > 1:
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(outpath, dpi=130)
    plt.close(fig)
    return outpath


def plot_curve(series, xlabel, ylabel, outpath, title="", target=None):
    """Generic multi-series line plot for ablations.

    ``series`` is a list of (label, xs, ys).
    """
    os.makedirs(os.path.dirname(os.path.abspath(outpath)), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for label, xs, ys in series:
        ax.plot(xs, ys, "-o", label=label, markersize=4)
    if target is not None:
        ax.axhline(target, color="gray", ls="--", alpha=0.7, label=f"target = {target:g}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(outpath, dpi=130)
    plt.close(fig)
    return outpath
