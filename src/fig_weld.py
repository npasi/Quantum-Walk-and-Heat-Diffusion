"""Reflection of the quantum walk at the weld.

Run:  python3 fig_weld.py
Writes figures/fig_weld.pdf and prints the numbers quoted in the paper.

On the line, the weld is a single bond with hopping 2 between two chains with
hopping sqrt(2). A plane wave with wavenumber k is transmitted with probability

    T(k) = 8 sin^2 k / (1 + 8 sin^2 k).

(a) checks this formula with Gaussian wave packets sent through the weld.
(b) starts the walk at the entrance of a left tree of depth n and follows the
    probability that has crossed the weld, with a right chain long enough that
    nothing comes back. Averaging T(k) over the entrance state gives 5/6: the
    part that crosses at the first attempt. The rest is reflected, bounces off
    the entrance and tries again.
"""
import numpy as np
import matplotlib.pyplot as plt

from common import BLUE, ORANGE, INK2, style, save

J, G = np.sqrt(2.0), 2.0


def transmission(k):
    s = 8 * np.sin(k) ** 2
    return s / (1 + s)


def chain(sites, weld_after):
    """Line with hopping sqrt(2) and one bond of hopping 2 between sites
    weld_after and weld_after + 1."""
    H = np.zeros((sites, sites))
    idx = np.arange(sites - 1)
    H[idx, idx + 1] = H[idx + 1, idx] = J
    H[weld_after, weld_after + 1] = H[weld_after + 1, weld_after] = G
    return H


def packet_transmission(ks, sites=2000, start=300, sigma=40.0):
    """Send a Gaussian packet with mean wavenumber k through the weld and
    return the probability found to the right of it afterwards."""
    mid = sites // 2 - 1
    w, V = np.linalg.eigh(chain(sites, mid))
    j = np.arange(sites)
    x0 = mid - start
    out = []
    for k in ks:
        # E = 2J cos k, so exp(-ikj) moves to the right with speed 2J sin k
        psi = np.exp(-((j - x0) ** 2) / (4 * sigma ** 2) - 1j * k * j)
        psi /= np.linalg.norm(psi)
        t = 2 * start / (2 * J * np.sin(k))
        psi_t = V @ (np.exp(-1j * w * t) * (V.T @ psi))
        out.append(np.sum(np.abs(psi_t[mid + 1:]) ** 2))
    return np.array(out)


def crossed_probability(n, ts, right=3000):
    """Start at the entrance (site 0), weld between sites n and n+1, right
    chain of `right` sites. Returns the probability to the right of the weld."""
    w, V = np.linalg.eigh(chain(n + 1 + right, n))
    amp = V @ (np.exp(-1j * np.outer(w, ts)) * V[0][:, None])  # (sites, T)
    p = np.abs(amp) ** 2
    assert p[-50:].sum(axis=0).max() < 1e-6, "wave reached the far end"
    return p[n + 1:].sum(axis=0)


def main():
    ks = np.linspace(0.25, np.pi - 0.25, 15)
    T_num = packet_transmission(ks)
    print("Wave-packet transmission through the weld:")
    for k, T in zip(ks, T_num):
        print(f"  k={k:.3f}  simulated {T:.4f}  formula {transmission(k):.4f}")
    print(f"  largest difference: {np.abs(T_num - transmission(ks)).max():.1e}")
    print(f"T(pi/2) = {transmission(np.pi / 2):.4f} (= 8/9)")

    kk = np.linspace(0, np.pi, 20001)
    weight = 2 / np.pi * np.sin(kk) ** 2  # |<entrance|k>|^2 on a half-infinite line
    avg = float(np.sum(weight * transmission(kk)) * (kk[1] - kk[0]))
    print(f"Average of T(k) over the entrance state: {avg:.5f} (5/6 = {5 / 6:.5f})")

    # time in units of n, so that different depths can be compared
    xs = np.linspace(0, 2.5, 501)
    crossed = {n: crossed_probability(n, xs * n) for n in (40, 200)}
    for n, p in crossed.items():
        print(f"  n={n}: probability past the weld at t=0.8n: {p[160]:.4f}, "
              f"t=n: {p[200]:.4f}, t=2.5n: {p[-1]:.4f}")

    style()
    fig, ax = plt.subplots(figsize=(1.8, 1.6), layout="constrained")
    ax.fill_between(kk, weight / weight.max(), color=BLUE, alpha=0.15, lw=0)
    ax.plot(kk, transmission(kk), color=ORANGE, lw=2)
    ax.plot(ks, T_num, "o", color=ORANGE, ms=3.5, mfc="white", mew=1)
    ax.text(np.pi / 2, 0.42, "weight of the\nentrance state", color=INK2, fontsize=7,
            ha="center", va="center")
    ax.set_title("(c) Passing the weld", fontsize=9)
    ax.set_xlabel("wavenumber $k$")
    ax.set_ylabel("transmission $T(k)$")
    ax.set_xticks([0, np.pi / 2, np.pi])
    ax.set_xticklabels(["0", r"$\pi/2$", r"$\pi$"])
    ax.set_ylim(0, 1.05)
    ax.grid(True, which="major")
    ax.set_axisbelow(True)

    save(fig, "fig_weld")


if __name__ == "__main__":
    main()
