"""Figure 3 of the paper: classical vs quantum walk on the welded tree.

Run:  python3 fig_welded.py
Needs numpy and matplotlib. Writes figures/fig_welded.pdf and
figures/fig_welded.png and prints the numbers quoted in the text.

Method. Started from the entrance, both walks stay uniform inside each level
of the welded tree, so they can be followed exactly in the (2n+2)-dimensional
"column" basis instead of on all 2^(n+2)-2 vertices:

    A_red[j, j+1] = sqrt(2)   (tree edges),   A_red[n, n+1] = 2   (the weld)
    L_red         = diag(deg) - A_red,  deg = 3 except 2 at the two roots

    quantum:    amplitude on column j   c(t) = exp(-i t H_red) e_0,  P_j = |c_j|^2
    classical:  column coefficients     c(t) = exp(-t L_red) e_0,    P_j = sqrt(N_j) c_j

The script first checks this reduction against the full graph (with a random
weld) for a small depth, then uses the reduced model for larger depths.
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
# colours, sizes and line widths match fig_spectral.pdf and fig_grover.pdf
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


# ---------------------------------------------------------------- reduced model
def level_sizes(n):
    """Number of vertices on each level 0..2n+1."""
    return np.array([2.0 ** min(j, 2 * n + 1 - j) for j in range(2 * n + 2)])


def reduced_A(n):
    d = 2 * n + 2
    A = np.zeros((d, d))
    for j in range(d - 1):
        A[j, j + 1] = A[j + 1, j] = 2.0 if j == n else np.sqrt(2.0)
    return A


def reduced_L(n):
    deg = 3.0 * np.ones(2 * n + 2)
    deg[0] = deg[-1] = 2.0
    return np.diag(deg) - reduced_A(n)


def quantum_levels(H, ts):
    """|c_j(t)|^2 for c(t) = exp(-i t H) e_0. Shape (len(ts), dim)."""
    w, V = np.linalg.eigh(H)
    amp = (V * V[0]) @ np.exp(-1j * np.outer(w, ts))  # (dim, T)
    return np.abs(amp.T) ** 2


def classical_levels(n, ts):
    """Probability on each level under exp(-t L). Shape (len(ts), dim)."""
    w, V = np.linalg.eigh(reduced_L(n))
    c = (V * V[0]) @ np.exp(-np.outer(w, ts))  # (dim, T)
    return c.T * np.sqrt(level_sizes(n))


def first_peak(ts, p, floor=0.01):
    """First local maximum of p(t) above `floor`."""
    for k in range(1, len(p) - 1):
        if p[k] > floor and p[k] > p[k - 1] and p[k] >= p[k + 1]:
            return ts[k], p[k]
    raise RuntimeError("no peak found")


# ------------------------------------------------------- full graph (for checks)
def full_welded_tree(n, rng):
    """Adjacency matrix of two depth-n binary trees welded by a random cycle.

    Returns (A, level) where level[v] is the level 0..2n+1 of vertex v.
    """
    per_tree = 2 ** (n + 1) - 1
    N = 2 * per_tree
    A = np.zeros((N, N))
    level = np.zeros(N, dtype=int)
    for tree in (0, 1):
        off = tree * per_tree
        for v in range(per_tree):  # heap numbering: children of v are 2v+1, 2v+2
            depth = int(np.floor(np.log2(v + 1)))
            level[off + v] = depth if tree == 0 else 2 * n + 1 - depth
            for c in (2 * v + 1, 2 * v + 2):
                if c < per_tree:
                    A[off + v, off + c] = A[off + c, off + v] = 1
    m = 2 ** n
    left = rng.permutation(np.arange(m) + (m - 1))
    right = rng.permutation(np.arange(m) + (m - 1)) + per_tree
    cycle = np.empty(2 * m, dtype=int)
    cycle[0::2], cycle[1::2] = left, right  # alternate left leaf, right leaf
    for a, b in zip(cycle, np.roll(cycle, -1)):
        A[a, b] = A[b, a] = 1
    return A, level


def check_reduction(n=6, seed=0):
    """Largest difference between full-graph and reduced level probabilities."""
    rng = np.random.default_rng(seed)
    A, level = full_welded_tree(n, rng)
    L = np.diag(A.sum(1)) - A
    ts = np.linspace(0, 12, 61)
    lump = np.zeros((2 * n + 2, A.shape[0]))
    lump[level, np.arange(A.shape[0])] = 1.0
    start = np.zeros(A.shape[0])
    start[0] = 1.0  # entrance = root of the left tree

    def full(H, quantum):
        w, V = np.linalg.eigh(H)
        phase = np.exp((-1j if quantum else -1.0) * np.outer(w, ts))
        x = V @ (phase * (V.T @ start)[:, None])  # (N, T)
        return (lump @ (np.abs(x) ** 2 if quantum else x.real)).T

    return {
        "quantum, H=A": np.abs(full(A, True) - quantum_levels(reduced_A(n), ts)).max(),
        "quantum, H=L": np.abs(full(L, True) - quantum_levels(reduced_L(n), ts)).max(),
        "classical": np.abs(full(L, False) - classical_levels(n, ts)).max(),
    }


# ------------------------------------------------------------------------- main
def main():
    print("Reduction check against the full graph, n = 6 (254 vertices):")
    for name, err in check_reduction().items():
        print(f"  {name:13s} max |full - reduced| = {err:.1e}")

    # scaling with depth
    ns = np.arange(2, 41)
    peak = {"A": [], "L": []}
    when = {"A": [], "L": []}
    for n in ns:
        ts = np.arange(0, 0.5 * (2 * n + 1) + 8, 0.005)
        for key, H in (("A", reduced_A(n)), ("L", reduced_L(n))):
            t, p = first_peak(ts, quantum_levels(H, ts)[:, -1])
            when[key].append(t)
            peak[key].append(p)
    peak = {k: np.array(v) for k, v in peak.items()}
    when = {k: np.array(v) for k, v in when.items()}
    classical_limit = 1.0 / (2.0 ** (ns + 2) - 2)  # uniform over all vertices

    # the classical exit probability never exceeds its long-time limit
    ns_cl = np.arange(2, 21)
    cl_max = []
    for n in ns_cl:
        ts = np.linspace(0, 40 * n, 4001)
        cl_max.append(classical_levels(n, ts)[:, -1].max())
    cl_max = np.array(cl_max)
    ratio = cl_max / (1.0 / (2.0 ** (ns_cl + 2) - 2))
    print(f"Classical max_t P_exit / uniform limit, n=2..20: "
          f"min {ratio.min():.6f}, max {ratio.max():.6f}")

    print("Quantum first peak of the exit probability:")
    for n in (5, 10, 20, 40):
        i = n - 2
        print(f"  n={n:2d}  H=A: P={peak['A'][i]:.3f} at t={when['A'][i]:.2f}   "
              f"H=L: P={peak['L'][i]:.3f} at t={when['L'][i]:.2f}   "
              f"classical limit {classical_limit[i]:.1e}")
    big = ns >= 10
    slope, icpt = np.polyfit(ns[big], when["A"][big], 1)
    expo, _ = np.polyfit(np.log(ns[big]), np.log(peak["A"][big]), 1)
    print(f"Arrival time (H=A, n>=10): t_peak ~ {slope:.3f} n + {icpt:.2f}  "
          f"(wavefront speed 2*sqrt(2) would give slope {1 / np.sqrt(2):.3f})")
    print(f"Peak height (H=A, n>=10): roughly n^{expo:.2f}")

    # ---------------------------------------------------------------- figure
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
    n = 10
    ts = np.linspace(0, 16, 481)
    Pc = classical_levels(n, ts)
    Pq = quantum_levels(reduced_A(n), ts)
    levels = np.arange(2 * n + 2)

    # same size as Figure 1 of the report: 6.5 in x 2.0 in, included at full width
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.0), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, 1.05]})
    for ax, P, title in (
        (axes[0], Pc, r"(a) Diffusion  $e^{-tL}$"),
        (axes[1], Pq, r"(b) Quantum walk  $e^{-itA}$"),
    ):
        im = ax.pcolormesh(levels, ts, P, cmap="Blues", vmin=0, vmax=0.4,
                           shading="nearest", rasterized=True)
        ax.axvline(n + 0.5, color=ORANGE, lw=0.8, ls=":")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("level $j$")
        ax.set_xticks([0, n, 2 * n + 1])
        ax.set_yticks([0, 5, 10, 15])
        cb = fig.colorbar(im, ax=ax, fraction=0.08, pad=0.03, extend="max",
                          ticks=[0, 0.1, 0.2, 0.3, 0.4])
        cb.ax.tick_params(labelsize=7, width=0.8, length=3.5)
        cb.outline.set_visible(False)
    axes[0].set_ylabel("time $t$")
    axes[1].set_yticklabels([])

    ax = axes[2]
    ax.semilogy(ns, peak["A"], color=ORANGE, lw=2, label=r"quantum, $H=A$")
    ax.semilogy(ns, peak["L"], color=ORANGE, lw=1.2, ls="--", label=r"quantum, $H=L$")
    ax.semilogy(ns, classical_limit, color=BLUE, lw=2)
    ax.text(4, 1e-10, "diffusion", color=INK2, fontsize=7)
    ax.semilogy(ns_cl, cl_max, "o", color=BLUE, ms=2.5)
    ax.set_title("(c) Probability at the exit", fontsize=9)
    ax.set_xlabel("tree depth $n$")
    ax.set_ylabel("exit probability")
    ax.set_ylim(1e-13, 5)
    ax.set_yticks([1e-12, 1e-8, 1e-4, 1])
    ax.minorticks_off()
    ax.grid(True, which="major")
    ax.set_axisbelow(True)
    ax.set_xticks([10, 20, 30, 40])
    ax.legend(frameon=False, fontsize=7, loc="upper right",
              bbox_to_anchor=(1.02, 0.9), handlelength=1.6, borderaxespad=0)

    root = os.path.dirname(HERE)
    os.makedirs(os.path.join(root, "figures"), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(root, "figures", f"fig_welded.{ext}"), dpi=300)
    print("wrote figures/fig_welded.pdf and figures/fig_welded.png")


if __name__ == "__main__":
    main()
