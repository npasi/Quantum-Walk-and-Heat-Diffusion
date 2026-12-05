"""What happens to the welded-tree quantum walk when the level symmetry is broken.

Run:  python3 fig_disorder.py          (about a minute)
Writes figures/fig_disorder.pdf and prints the numbers quoted in the paper.
Needs numpy, scipy and matplotlib.

The walk is simulated on the full graph (random weld) with Hamiltonian

    H = A + W * diag(xi),     xi_v uniform in [-1, 1], independent per vertex.

For W = 0 the walk stays in the span of the column states. For W > 0 vertices
on the same level are no longer equivalent, so amplitude leaks out of that
span. We record
  - the largest exit probability up to 1.5 times the clean arrival time,
  - the weight left in the column subspace at the clean arrival time,
averaged over disorder samples. As a control we also use disorder that is the
same for all vertices of a level, which keeps the walk on the line.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
import matplotlib.pyplot as plt

from common import (BLUE, ORANGE, INK2, style, save, reduced_A,
                    exit_probability, first_peak)

SHADES = {6: "#f4b393", 8: "#ef8f61", 10: ORANGE, 12: "#a8401a"}


def welded_tree(n, rng):
    """Sparse adjacency matrix of the welded tree and the level of each vertex.
    Vertex 0 is the entrance; the exit is the root of the second tree."""
    per_tree = 2 ** (n + 1) - 1
    N = 2 * per_tree
    v = np.arange(per_tree)
    depth = np.floor(np.log2(v + 1)).astype(int)
    level = np.concatenate([depth, 2 * n + 1 - depth])
    rows, cols = [], []
    parents = v[: per_tree // 2]  # heap numbering: children of v are 2v+1, 2v+2
    for off in (0, per_tree):
        for child in (2 * parents + 1, 2 * parents + 2):
            rows.append(off + parents)
            cols.append(off + child)
    m = 2 ** n
    left = rng.permutation(np.arange(m) + (m - 1))
    right = rng.permutation(np.arange(m) + (m - 1)) + per_tree
    cycle = np.empty(2 * m, dtype=int)
    cycle[0::2], cycle[1::2] = left, right
    rows.append(cycle)
    cols.append(np.roll(cycle, -1))
    r, c = np.concatenate(rows), np.concatenate(cols)
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(N, N))
    A = (A + A.T).tocsr()
    assert A.max() == 1 and (A.sum(1).A1[1:per_tree] == 3).all()
    return A, level, per_tree  # per_tree is the index of the exit


def run(n, W, rng, ts, per_level=False):
    """Returns (P_exit(t), weight in the column subspace(t)) for one sample."""
    A, level, exit_v = welded_tree(n, rng)
    N = A.shape[0]
    if per_level:
        xi = rng.uniform(-1, 1, 2 * n + 2)[level]
    else:
        xi = rng.uniform(-1, 1, N)
    H = (A + sp.diags(W * xi)).tocsc()
    psi0 = np.zeros(N, dtype=complex)
    psi0[0] = 1.0
    psi = expm_multiply(-1j * H, psi0, start=ts[0], stop=ts[-1], num=len(ts))
    # column states: uniform superposition over each level
    size = np.bincount(level).astype(float)
    cols = sp.csr_matrix((1 / np.sqrt(size[level]), (level, np.arange(N))),
                         shape=(2 * n + 2, N))
    in_sub = np.sum(np.abs(cols @ psi.T) ** 2, axis=0)
    return np.abs(psi[:, exit_v]) ** 2, in_sub


def main():
    rng = np.random.default_rng(0)
    depths = (6, 8, 10, 12)
    Ws = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5])
    samples = 20

    peak = {n: np.zeros((len(Ws), samples)) for n in depths}
    kept = {n: np.zeros((len(Ws), samples)) for n in depths}
    t_clean, p_clean = {}, {}
    for n in depths:
        tt = np.arange(0, n + 12, 0.005)
        t_clean[n], p_clean[n] = first_peak(tt, exit_probability(reduced_A(n), tt))
        ts = np.linspace(0, 1.5 * t_clean[n], 301)  # ts[200] is the clean arrival time
        for a, W in enumerate(Ws):
            for s in range(samples if W > 0 else 2):
                p_exit, in_sub = run(n, W, rng, ts)
                peak[n][a, s] = p_exit.max()
                kept[n][a, s] = in_sub[200]
        peak[n][0, 2:] = peak[n][0, :2].mean()
        kept[n][0, 2:] = kept[n][0, :2].mean()
        print(f"n={n:2d} ({2 ** (n + 2) - 2} vertices): clean first peak {p_clean[n]:.4f} at "
              f"t={t_clean[n]:.2f}; full graph, W=0: {peak[n][0, 0]:.4f}, "
              f"weight in column subspace {kept[n][0, 0]:.6f}")

    print("Mean of the largest exit probability, relative to W = 0:")
    print("   W   " + "".join(f"   n={n:<4d}" for n in depths))
    rel = {n: peak[n].mean(1) / peak[n][0].mean() for n in depths}
    err = {n: peak[n].std(1) / np.sqrt(samples) / peak[n][0].mean() for n in depths}
    for a, W in enumerate(Ws):
        print(f"  {W:4.2f} " + "".join(f"  {rel[n][a]:7.4f}" for n in depths))
    print("Mean weight left in the column subspace at the clean arrival time:")
    for a, W in enumerate(Ws):
        print(f"  {W:4.2f} " + "".join(f"  {kept[n][a].mean():7.4f}" for n in depths))

    # decay rate: ln(rel) = -c W^2 t_clean, fitted for small disorder
    xs, ys = [], []
    for n in depths:
        m = (Ws > 0) & (Ws <= 0.6)
        xs.append(Ws[m] ** 2 * t_clean[n])
        ys.append(np.log(rel[n][m]))
    xs, ys = np.concatenate(xs), np.concatenate(ys)
    c = -float(xs @ ys / (xs @ xs))
    print(f"Fit for W <= 0.6: P_exit(W) / P_exit(0) = exp(-{c:.3f} W^2 t_peak)")
    for n in depths:
        m = (Ws > 0) & (Ws <= 0.6)
        x, y = Ws[m] ** 2 * t_clean[n], np.log(rel[n][m])
        print(f"  n={n}: rate constant {-float(x @ y / (x @ x)):.3f}")
    print(f"  W at which the exit probability halves: "
          + ", ".join(f"n={n}: {np.sqrt(np.log(2) / (c * t_clean[n])):.2f}" for n in depths))

    # control: the same disorder on all vertices of a level keeps the walk on the line
    n, W = 10, 0.6
    ts = np.linspace(0, 1.5 * t_clean[n], 301)
    ctrl = [run(n, W, rng, ts, per_level=True) for _ in range(samples)]
    print(f"Control, n={n}, W={W}, same disorder within each level: weight in column "
          f"subspace {np.mean([k[200] for _, k in ctrl]):.6f}, largest exit probability "
          f"relative to W=0: {np.mean([p.max() for p, _ in ctrl]) / peak[n][0].mean():.3f} "
          f"(vertex disorder: {rel[n][list(Ws).index(W)]:.3f})")

    # weight in the column subspace over time, n = 10
    traces = {}
    for W in (0.2, 0.4, 0.8):
        traces[W] = np.mean([run(10, W, rng, ts)[1] for _ in range(samples)], axis=0)

    # ---------------------------------------------------------------- figure
    style()
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.0), layout="constrained")

    ax = axes[0]
    for n in depths:
        ax.errorbar(Ws, rel[n], yerr=err[n], color=SHADES[n], lw=1.5, marker="o", ms=2.5,
                    elinewidth=0.8, label=f"$n={n}$")
    ax.set_title("(a) Exit probability", fontsize=9)
    ax.set_xlabel("disorder strength $W$")
    ax.set_ylabel(r"$P_{\rm exit}(W)\,/\,P_{\rm exit}(0)$")
    ax.set_ylim(0, 1.05)
    ax.grid(True, which="major")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="upper right", handlelength=1.4)

    ax = axes[1]
    for n in depths:
        ax.semilogy(Ws ** 2 * t_clean[n], rel[n], "o", color=SHADES[n], ms=3)
    x = np.linspace(0, 24, 50)
    ax.semilogy(x, np.exp(-c * x), color=INK2, lw=1, ls="--")
    ax.text(11, 0.2, rf"$e^{{-{c:.2f}\,W^2 t_{{\rm peak}}}}$", color=INK2, fontsize=8)
    ax.set_title("(b) Same data, rescaled", fontsize=9)
    ax.set_xlabel(r"$W^2\,t_{\rm peak}$")
    ax.set_xlim(0, 24)
    ax.set_ylim(1e-3, 1.5)
    ax.grid(True, which="major")
    ax.set_axisbelow(True)

    ax = axes[2]
    for W, ls in ((0.2, "-"), (0.4, "--"), (0.8, ":")):
        ax.plot(ts, traces[W], color=BLUE, lw=1.5, ls=ls, label=f"$W={W}$")
    ax.axvline(t_clean[10], color=ORANGE, lw=0.8, ls=":")
    ax.set_title("(c) Weight on the line", fontsize=9)
    ax.set_xlabel("time $t$")
    ax.set_ylabel("weight in column states")
    ax.set_ylim(0, 1.05)
    ax.grid(True, which="major")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="lower left", handlelength=1.6, title="$n=10$",
              title_fontsize=7)

    save(fig, "fig_disorder")


if __name__ == "__main__":
    main()
