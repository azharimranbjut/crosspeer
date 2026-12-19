"""Draw Figure 1 (CrossPeer framework). Run: python -m crosspeer.framework_figure OUT_DIR"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, INK2 = "#191919", "#555555"
BASE, BASE_EDGE = "#f4f4f4", "#9a9a9a"
NEW, NEW_EDGE = "#e3effc", "#257de0"
GATE, GATE_EDGE = "#fdeee5", "#f47230"


def box(ax, x, y, w, h, title, body, kind="base"):
    fill, edge = {"base": (BASE, BASE_EDGE), "new": (NEW, NEW_EDGE), "gate": (GATE, GATE_EDGE)}[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc=fill, ec=edge, lw=1.0))
    ax.text(x + w / 2, y + h - 0.016, title, ha="center", va="top", fontsize=7.2, weight="bold", color=INK)
    ax.text(x + w / 2, y + h - 0.046, body, ha="center", va="top", fontsize=6.2, color=INK2, linespacing=1.3)
    return (x, y, w, h)


def arrow(ax, p, q, color=INK2, style="-|>", ls="-", rad=0.0, lw=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=8, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def _r(b):
    return (b[0] + b[2], b[1] + b[3] / 2)


def _l(b):
    return (b[0], b[1] + b[3] / 2)


def _t(b, f=0.5):
    return (b[0] + b[2] * f, b[1] + b[3])


def _b(b, f=0.5):
    return (b[0] + b[2] * f, b[1])


def draw(out: Path):
    fig = plt.figure(figsize=(7.2, 3.55))
    ax = fig.add_axes([0.005, 0.005, 0.99, 0.99])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 0.50)
    ax.axis("off")
    W, H = 0.178, 0.108
    X = [0.008, 0.208, 0.408, 0.608, 0.808]
    Y = [0.355, 0.195, 0.025]
    b1 = box(ax, X[0], Y[0], W, H, "Flow records", "CICFlowMeter features with\nsource, service and time")
    b2 = box(ax, X[1], Y[0], W, H, "Flow encoder", "signed log, robust scaling,\nPCA fitted on benign flows")
    b3 = box(ax, X[2], Y[0], W, H, "Source-slot pooling", "mean embedding and log\nflow count give x(i, t)")
    b4 = box(ax, X[3], Y[0], W, H, "Service-slot group", "the n sources that reach\none service in slot t")
    b5 = box(ax, X[0], Y[1], W, H, "Service history", "bias-corrected EW means,\nspans of 2, 8, 32 slots")
    b6 = box(ax, X[1], Y[1], W, H, "Prototype context", "soft assignment to K-means\ncentroids of benign queries")
    b7 = box(ax, X[2], Y[1], W, H, "Ridge forecast", "service mean b(t) predicted\nfrom completed slots only")
    b8 = box(ax, X[3], Y[1], W, H, "Whitened residuals", "r(i) = x(i, t) - b(t); Ledoit-Wolf\nand flow-count scaling", "new")
    b9 = box(ax, X[4], Y[1], W, H, "Leave-one-out peers", "first and centered second\nmoments, sqrt(n - 1) scaling", "new")
    b10 = box(ax, X[4], Y[2], W, H, "Calibrated fusion", "GPD tails of peer score and\nenergy, Fisher combination", "new")
    b11 = box(ax, X[3], Y[2], W, H, "Ranked sources", "triage order in the slot;\nalert above the 99% cut", )
    b12 = box(ax, X[1], Y[2], X[2] + W - X[1], H, "Alert-gated history update",
              "only non-alerted sources update the service history;\n"
              "a network-wide shift admits all; a lockout bounds sticky alerts", "gate")
    for a, b in ((b1, b2), (b2, b3), (b3, b4), (b5, b6), (b6, b7), (b7, b8), (b8, b9)):
        arrow(ax, _r(a), _l(b))
    arrow(ax, _b(b4), _t(b8))
    arrow(ax, _b(b9), _t(b10))
    arrow(ax, (b8[0] + b8[2] * 0.85, b8[1]), (b10[0], b10[1] + b10[3] * 0.72), rad=0.18)
    ax.text(0.742, 0.158, "energy", fontsize=6, color=INK2, ha="right", va="center")
    arrow(ax, _l(b10), _r(b11))
    arrow(ax, _l(b11), _r(b12), color=GATE_EDGE)
    arrow(ax, _l(b12), _b(b5), color=GATE_EDGE, rad=-0.35)
    ax.text(X[0], 0.478, "Current slot", ha="left", va="center", fontsize=6.8, color=INK2, style="italic")
    ax.text(X[0], 0.318, "Temporal reference (ready before slot t closes)", ha="left", va="center",
            fontsize=6.8, color=INK2, style="italic")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_framework.png", dpi=300, facecolor="white")
    fig.savefig(out / "fig_framework.pdf", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(sys.argv[1] if len(sys.argv) > 1 else "results/figures"))
