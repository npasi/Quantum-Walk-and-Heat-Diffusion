"""Generate an animated GIF comparing classical heat diffusion and the
continuous-time quantum walk on a 101-vertex cycle (for README.md).

Writes figures/fig_spectral.gif using the same colour palette and typography
as the paper figures (src/common.py).
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from common import INK, INK2, GRID, FIGDIR, style

# Diffusion = light blue, Quantum walk = dark blue (Berkeley navy)
LIGHT_BLUE = "#5aa9e6"
DARK_BLUE = "#003262"


def main():
    style()
    plt.rcParams.update({"font.size": 9.5})

    N = 101
    center = N // 2
    v = np.arange(N) - center

    # Cycle Laplacian L = 2I - A
    I = np.eye(N)
    L = 2.0 * I - np.roll(I, 1, axis=1) - np.roll(I, -1, axis=1)
    w, V = np.linalg.eigh(L)
    c = V[center, :]

    # Time grid: smooth run from t=0.8 to t=20, followed by a brief hold
    ts_run = np.linspace(0.8, 20.0, 97)
    hold_frames = 24
    ts = np.concatenate([ts_run, np.full(hold_frames, ts_run[-1])])

    # Precompute all frames
    n_run = len(ts_run)
    p_cl_all = np.empty((n_run, N))
    p_q_all = np.empty((n_run, N))
    sig_cl_all = np.empty(n_run)
    sig_q_all = np.empty(n_run)

    for k, t in enumerate(ts_run):
        p_cl = V @ (np.exp(-w * t) * c)
        psi = V @ (np.exp(-1j * w * t) * c)
        p_q = np.abs(psi) ** 2
        p_cl_all[k] = p_cl
        p_q_all[k] = p_q
        sig_cl_all[k] = np.sqrt(np.sum((v ** 2) * p_cl))
        sig_q_all[k] = np.sqrt(np.sum((v ** 2) * p_q))

    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(8.4, 3.0), dpi=140,
        gridspec_kw={"width_ratios": [1.55, 1.0]},
    )
    fig.patch.set_facecolor("white")
    fig.suptitle("Classical vs Quantum Diffusion", fontsize=11.0, y=0.97, color=INK)

    # Left panel: probability distributions
    ax0.set_xlim(-50, 50)
    ax0.set_ylim(0.0, 0.34)
    ax0.set_xlabel(r"vertex $v$")
    ax0.set_ylabel("probability")
    ax0.grid(True, axis="y")

    line_cl, = ax0.plot([], [], color=LIGHT_BLUE, lw=2.1, zorder=3,
                        label=r"Diffusion $e^{-tL}$")
    line_q, = ax0.plot([], [], color=DARK_BLUE, lw=1.8, zorder=4,
                       label=r"Quantum walk $e^{-itL}$")
    ax0.legend(loc="upper left", frameon=False, fontsize=8.5, handlelength=1.8)
    time_txt = ax0.text(
        0.97, 0.92, "", transform=ax0.transAxes,
        ha="right", va="top", fontsize=9.0, color=INK2,
    )
    fills = []

    # Right panel: spread sigma(t)
    t_ref = np.linspace(0.0, 20.0, 200)
    ax1.plot(t_ref, np.sqrt(2.0 * t_ref), color="#b5b3ad", lw=1.0, ls=":",
             label=r"$\sqrt{2t}$")
    ax1.plot(t_ref, np.sqrt(2.0) * t_ref, color="#b5b3ad", lw=1.0, ls="--",
             label=r"$\sqrt{2}\,t$")

    sig_line_cl, = ax1.plot([], [], color=LIGHT_BLUE, lw=2.3, zorder=3)
    sig_line_q, = ax1.plot([], [], color=DARK_BLUE, lw=2.2, zorder=4)
    dot_cl, = ax1.plot([], [], "o", color=LIGHT_BLUE, ms=5.0, zorder=5)
    dot_q, = ax1.plot([], [], "o", color=DARK_BLUE, ms=5.0, zorder=6)

    ax1.set_xlim(0.0, 20.6)
    ax1.set_ylim(0.0, 30.0)
    ax1.set_xlabel(r"time $t$")
    ax1.set_ylabel(r"spread $\sigma(t)$")
    ax1.grid(True)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.5, handlelength=1.8)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92], w_pad=1.8)

    def update(frame):
        idx = min(frame, n_run - 1)
        t = ts_run[idx]
        p_cl = p_cl_all[idx]
        p_q = p_q_all[idx]

        for poly in fills:
            poly.remove()
        fills.clear()

        line_cl.set_data(v, p_cl)
        line_q.set_data(v, p_q)
        fills.append(ax0.fill_between(v, 0.0, p_cl, color=LIGHT_BLUE, alpha=0.22, lw=0, zorder=1))
        fills.append(ax0.fill_between(v, 0.0, p_q, color=DARK_BLUE, alpha=0.14, lw=0, zorder=2))
        time_txt.set_text(rf"$t = {t:4.1f}$")

        t_slice = ts_run[:idx + 1]
        sig_line_cl.set_data(t_slice, sig_cl_all[:idx + 1])
        sig_line_q.set_data(t_slice, sig_q_all[:idx + 1])
        dot_cl.set_data([t], [sig_cl_all[idx]])
        dot_q.set_data([t], [sig_q_all[idx]])
        return line_cl, line_q, time_txt, sig_line_cl, sig_line_q, dot_cl, dot_q

    os.makedirs(FIGDIR, exist_ok=True)
    out_path = os.path.join(FIGDIR, "fig_spectral.gif")
    anim = FuncAnimation(fig, update, frames=len(ts), interval=50, blit=False)
    anim.save(out_path, writer=PillowWriter(fps=20))
    plt.close(fig)
    print(f"wrote figures/fig_spectral.gif ({os.path.getsize(out_path) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
