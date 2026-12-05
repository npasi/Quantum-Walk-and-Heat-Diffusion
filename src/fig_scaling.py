"""Scaling of the welded-tree quantum walk with the depth n (line model, H = A).

Run:  python3 fig_scaling.py
Writes figures/fig_scaling.pdf and prints the numbers quoted in the paper.

(a) Time of the first peak of the exit probability, against the prediction
    from the fastest wave on the line, (2n+1) / (2 sqrt 2).
(b) Success probability of two measurement strategies: stop at the first peak,
    or stop at a uniformly random time (long-time average, as in Childs et al.).
(c) Cost of finding the exit: mean number of steps of the classical random
    walk against the expected total evolution time of the quantum walk.
"""
import numpy as np
import matplotlib.pyplot as plt

from common import (BLUE, ORANGE, INK2, style, save, reduced_A,
                    exit_probability, first_peak)

V_MAX = 2 * np.sqrt(2)  # fastest group velocity on a line with hopping sqrt(2)


def quantum_scaling(ns, dt=0.01):
    t_peak, p_peak = [], []
    for n in ns:
        t_end = (2 * n + 1) / V_MAX + 3 * (2 * n + 2) ** (1 / 3) + 6
        ts = np.arange(0, t_end, dt)
        t, p = first_peak(ts, exit_probability(reduced_A(n), ts))
        t_peak.append(t)
        p_peak.append(p)
    return np.array(t_peak), np.array(p_peak)


def long_time_average(n):
    """lim_{T->inf} (1/T) int_0^T P_exit(t) dt = sum_E |<in|E>|^2 |<out|E>|^2.
    Also returns the largest difference between |<in|E>| and |<out|E>|."""
    w, V = np.linalg.eigh(reduced_A(n))
    p_in, p_out = V[0] ** 2, V[-1] ** 2
    return float(p_in @ p_out), float(np.abs(p_in - p_out).max()), float(np.diff(w).min())


def finite_time_average(n, T, dt=0.02):
    ts = np.arange(0, T, dt)
    return exit_probability(reduced_A(n), ts).mean()


def classical_hitting_time(n):
    """Mean number of steps for the classical random walk (move to a uniformly
    random neighbour) to go from the entrance to the exit. On the levels this
    is a birth-death chain: forward with probability 1 at the entrance, 2/3 on
    levels 1..n, and 1/3 on levels n+1..2n."""
    total, h = 0.0, 0.0
    for j in range(2 * n + 1):
        p = 1.0 if j == 0 else (2 / 3 if j <= n else 1 / 3)
        h = 1 / p + (1 - p) / p * h  # mean time to go from level j to j+1
        total += h
    return total


def classical_hitting_time_mc(n, walks, rng):
    """Monte Carlo check of classical_hitting_time on the full graph."""
    from fig_welded import full_welded_tree
    A, level = full_welded_tree(n, rng)
    nbrs = [np.flatnonzero(row) for row in A]
    exit_v = int(np.flatnonzero(level == 2 * n + 1)[0])
    steps = []
    for _ in range(walks):
        v, s = 0, 0
        while v != exit_v:
            v = rng.choice(nbrs[v])
            s += 1
        steps.append(s)
    return np.mean(steps), np.std(steps) / np.sqrt(walks)


def main():
    ns = np.array(list(range(2, 41)) + [50, 60, 80, 100, 150, 200, 300, 400])
    t_peak, p_peak = quantum_scaling(ns)
    dist = 2 * ns + 1
    delay = t_peak - dist / V_MAX

    print("First peak of the exit probability (H = A, line model):")
    for n in (5, 10, 20, 40, 100, 200, 400):
        i = int(np.flatnonzero(ns == n)[0])
        print(f"  n={n:3d}  t_peak={t_peak[i]:8.3f}  (2n+1)/(2 sqrt2)={dist[i] / V_MAX:8.3f}  "
              f"delay={delay[i]:.3f}  P_peak={p_peak[i]:.4f}")

    # delay behind the fastest wave: c * (2n+2)^(1/3) + d
    big = ns >= 10
    X = np.c_[(2 * ns[big] + 2) ** (1 / 3), np.ones(big.sum())]
    (c13, d13), *_ = np.linalg.lstsq(X, delay[big], rcond=None)
    print(f"Delay fit (n>=10): delay = {c13:.3f} (2n+2)^(1/3) + {d13:.3f}")
    print(f"  Bessel-front prediction for the coefficient: 0.8086 / (2 sqrt 2) = {0.8086 / V_MAX:.3f}")
    slope, icpt = np.polyfit(ns[(ns >= 10) & (ns <= 40)], t_peak[(ns >= 10) & (ns <= 40)], 1)
    print(f"Straight-line fit, 10<=n<=40: t_peak = {slope:.3f} n + {icpt:.2f}")

    for lo, hi in ((10, 40), (50, 400), (150, 400)):
        m = (ns >= lo) & (ns <= hi)
        expo, pref = np.polyfit(np.log(ns[m]), np.log(p_peak[m]), 1)
        print(f"Peak height, {lo}<=n<={hi}: P_peak ~ {np.exp(pref):.2f} n^{expo:.3f}")
    print("  P_peak * n^(2/3):", ", ".join(
        f"n={n}: {p_peak[int(np.flatnonzero(ns == n)[0])] * n ** (2 / 3):.3f}"
        for n in (10, 40, 100, 400)))

    avg, sym, gap = zip(*(long_time_average(n) for n in ns))
    avg = np.array(avg)
    bound = 1 / (2 * ns + 2)
    print(f"Reflection symmetry: max over n of max_E | |<in|E>|^2 - |<out|E>|^2 | = {max(sym):.1e}")
    print(f"Long-time average / bound 1/(2n+2): min {np.min(avg / bound):.3f}, "
          f"max {np.max(avg / bound):.3f}, at n=400: {avg[-1] / bound[-1]:.3f}")
    for n in (10, 40):
        i = int(np.flatnonzero(ns == n)[0])
        print(f"  n={n}: long-time average {avg[i]:.4f}, bound {bound[i]:.4f}, "
              f"average over [0, 20 t_peak] {finite_time_average(n, 20 * t_peak[i]):.4f}, "
              f"first peak {p_peak[i]:.4f}, smallest gap {gap[i]:.2e}")

    ns_c = np.arange(2, 41)
    hit = np.array([classical_hitting_time(n) for n in ns_c])
    q_cost = (t_peak / p_peak)[:len(ns_c)]
    print("Classical random walk, mean number of steps to reach the exit:")
    for n in (5, 10, 20, 40):
        print(f"  n={n:2d}: {hit[n - 2]:.3e}   (ratio to 2^n: {hit[n - 2] / 2 ** n:.2f})   "
              f"quantum t_peak / P_peak = {q_cost[n - 2]:.1f}")
    rng = np.random.default_rng(1)
    for n in (4, 6):
        mc, err = classical_hitting_time_mc(n, 4000, rng)
        print(f"  Monte Carlo on the full graph, n={n}: {mc:.1f} +- {err:.1f} "
              f"(formula {classical_hitting_time(n):.1f})")
    expo, pref = np.polyfit(np.log(ns_c[8:]), np.log(q_cost[8:]), 1)
    print(f"Quantum cost t_peak / P_peak, 10<=n<=40: ~ {np.exp(pref):.2f} n^{expo:.2f}")

    # ---------------------------------------------------------------- figure
    style()
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.0), layout="constrained")

    ax = axes[0]
    ax.plot(ns, dist / V_MAX, color=INK2, lw=1, ls="--", label=r"$(2n{+}1)/2\sqrt{2}$")
    ax.plot(ns, dist / V_MAX + c13 * (2 * ns + 2) ** (1 / 3) + d13, color=ORANGE, lw=1.2,
            label=r"$+\,$delay $\propto n^{1/3}$")
    sel = np.isin(ns, [2, 5, 10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300, 400])
    ax.plot(ns[sel], t_peak[sel], "o", color=ORANGE, ms=3, label="simulation")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("(a) Arrival time", fontsize=9)
    ax.set_xlabel("tree depth $n$")
    ax.set_ylabel(r"time of first peak")
    ax.grid(True, which="major")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="upper left", handlelength=1.6, borderaxespad=0.2)

    ax = axes[1]
    ax.loglog(ns, p_peak, color=ORANGE, lw=2, label="first peak")
    ax.loglog(ns, avg, color=ORANGE, lw=1.2, ls="--", label="random time")
    ax.loglog(ns, bound, color=INK2, lw=1, ls=":", label=r"bound $1/(2n{+}2)$")
    guide = ns[ns >= 30]
    ax.loglog(guide, 2.6 * p_peak[-1] * (guide / ns[-1]) ** (-2 / 3), color=INK2, lw=0.8)
    ax.text(140, 0.62, r"$\propto n^{-2/3}$", color=INK2, fontsize=7)
    ax.set_title("(b) Success probability", fontsize=9)
    ax.set_xlabel("tree depth $n$")
    ax.set_ylabel("probability at exit")
    ax.set_ylim(8e-4, 2)
    ax.grid(True, which="major")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="lower left", handlelength=1.6, borderaxespad=0.2)

    ax = axes[2]
    ax.semilogy(ns_c, hit, color=BLUE, lw=2)
    ax.semilogy(ns_c, q_cost, color=ORANGE, lw=2)
    ax.text(3, 1e11, "classical,\nsteps", color=INK2, fontsize=7, ha="left", va="center")
    ax.text(40, 1.5e3, r"quantum, $t_{\rm peak}/P_{\rm peak}$", color=INK2, fontsize=7, ha="right", va="bottom")
    ax.set_title("(c) Cost to reach the exit", fontsize=9)
    ax.set_xlabel("tree depth $n$")
    ax.set_ylabel("steps / total time")
    ax.set_xticks([10, 20, 30, 40])
    ax.set_ylim(0.5, 1e14)
    ax.set_yticks([1, 1e4, 1e8, 1e12])
    ax.minorticks_off()
    ax.grid(True, which="major")
    ax.set_axisbelow(True)

    save(fig, "fig_scaling")


if __name__ == "__main__":
    main()
