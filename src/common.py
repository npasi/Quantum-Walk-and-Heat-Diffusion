"""Shared helpers for the final-paper figures (welded-tree line model, plot style).

Used by fig_scaling.py, fig_weld.py and fig_disorder.py. Needs numpy and
matplotlib; fig_disorder.py also needs scipy.
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIGDIR = os.path.join(ROOT, "figures")

# colours, sizes and line widths match fig_spectral.pdf, fig_grover.pdf, fig_welded.pdf
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 9, "mathtext.fontset": "cm",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK2, "axes.linewidth": 0.8,
        "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
        "grid.color": GRID, "grid.linewidth": 0.6,
    })


def save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"), dpi=300)
    print(f"wrote figures/{name}.pdf and figures/{name}.png")


# ---------------------------------------------------------------- line model
def level_sizes(n):
    """Number of vertices on each level 0..2n+1 of the welded tree."""
    return np.array([2.0 ** min(j, 2 * n + 1 - j) for j in range(2 * n + 2)])


def reduced_A(n):
    """Adjacency matrix restricted to the column states: a line of 2n+2 sites
    with hopping sqrt(2), and hopping 2 across the weld (between n and n+1)."""
    d = 2 * n + 2
    A = np.zeros((d, d))
    for j in range(d - 1):
        A[j, j + 1] = A[j + 1, j] = 2.0 if j == n else np.sqrt(2.0)
    return A


def reduced_L(n):
    deg = 3.0 * np.ones(2 * n + 2)
    deg[0] = deg[-1] = 2.0
    return np.diag(deg) - reduced_A(n)


def exit_probability(H, ts, chunk=4000):
    """|<exit| exp(-i t H) |entrance>|^2 on the line, for an array of times."""
    w, V = np.linalg.eigh(H)
    c = V[0] * V[-1]
    out = np.empty(len(ts))
    for a in range(0, len(ts), chunk):
        t = ts[a:a + chunk]
        out[a:a + chunk] = np.abs(np.exp(-1j * np.outer(t, w)) @ c) ** 2
    return out


def first_peak(ts, p, rel_floor=0.2):
    """First local maximum of p(t) above rel_floor * max(p), refined with a
    parabola through the three grid points around it. Returns (t, p)."""
    floor = rel_floor * p.max()
    for k in range(1, len(p) - 1):
        if p[k] > floor and p[k] > p[k - 1] and p[k] >= p[k + 1]:
            y0, y1, y2 = p[k - 1], p[k], p[k + 1]
            den = y0 - 2 * y1 + y2
            dx = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            return ts[k] + dx * (ts[1] - ts[0]), y1 - 0.25 * (y0 - y2) * dx
    raise RuntimeError("no peak found")
