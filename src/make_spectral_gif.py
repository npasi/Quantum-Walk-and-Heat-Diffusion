"""Generate animated GIFs comparing classical heat diffusion and the
continuous-time quantum walk on a 101-vertex cycle (for README.md).

Writes:
  - figures/fig_spectral.gif   (live probability profiles + spread sigma(t))
  - figures/fig_spacetime.gif  (animated space-time panels of Figure 1a, 1b)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap

from common import INK, INK2, GRID, FIGDIR, style

# Diffusion = light blue, Quantum walk = dark blue (Berkeley navy)
LIGHT_BLUE = "#5aa9e6"
DARK_BLUE = "#003262"


def build_cycle_eigensystem(N=101):
    center = N // 2
    v = np.arange(N) - center
    I = np.eye(N)
    L = 2.0 * I - np.roll(I, 1, axis=1) - np.roll(I, -1, axis=1)
    w, V = np.linalg.eigh(L)
    c = V[center, :]
    return v, w, V, c


def make_profile_gif(v, w, V, c):
    ts_run = np.linspace(0.8, 20.0, 97)
    hold_frames = 24
    ts = np.concatenate([ts_run, np.full(hold_frames, ts_run[-1])])

    n_run = len(ts_run)
    N = len(v)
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


def make_spacetime_gif(v, w, V, c):
    """Animate the first two panels of Figure 1 (diffusion and quantum walk
    space-time maps) using the matching light-blue and dark-blue colormaps."""
    n_t = 161
    ts = np.linspace(0.0, 20.0, n_t)
    N = len(v)

    P_cl = np.empty((n_t, N))
    P_q = np.empty((n_t, N))
    for k, t in enumerate(ts):
        P_cl[k] = V @ (np.exp(-w * t) * c)
        P_q[k] = np.abs(V @ (np.exp(-1j * w * t) * c)) ** 2

    cmap_cl = LinearSegmentedColormap.from_list(
        "diff_lightblue", ["#ffffff", "#cbe6fa", LIGHT_BLUE, "#2478c2"]
    )
    cmap_q = LinearSegmentedColormap.from_list(
        "qw_darkblue", ["#ffffff", "#9bb5cf", "#2e5c8a", DARK_BLUE]
    )

    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(8.0, 3.15), dpi=140, sharey=True,
    )
    fig.patch.set_facecolor("white")

    # Match Figure 1 box spines
    for ax in (ax0, ax1):
        for spine in ("top", "right", "bottom", "left"):
            ax.spines[spine].set_visible(True)
            ax.spines[spine].set_color(INK2)
            ax.spines[spine].set_linewidth(0.8)

    extent = [v[0] - 0.5, v[-1] + 0.5, ts[0], ts[-1]]
    blank = np.zeros_like(P_cl)

    im0 = ax0.imshow(
        blank, origin="lower", aspect="auto", extent=extent,
        cmap=cmap_cl, vmin=0.0, vmax=0.12, interpolation="nearest",
    )
    im1 = ax1.imshow(
        blank, origin="lower", aspect="auto", extent=extent,
        cmap=cmap_q, vmin=0.0, vmax=0.105, interpolation="nearest",
    )

    cbar0 = fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03)
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)
    for cb in (cbar0, cbar1):
        cb.outline.set_edgecolor(INK2)
        cb.outline.set_linewidth(0.6)
        cb.ax.tick_params(labelsize=8.0, colors=INK2)

    ax0.set_title(r"(a) Diffusion  $e^{-tL}$", pad=7, color=INK)
    ax1.set_title(r"(b) Quantum walk  $e^{-itL}$", pad=7, color=INK)
    ax0.set_xlabel(r"vertex $v$")
    ax1.set_xlabel(r"vertex $v$")
    ax0.set_ylabel(r"time $t$")
    ax0.set_xlim(-46, 46)
    ax1.set_xlim(-46, 46)
    ax0.set_ylim(0.0, 20.0)

    # Subtle advancing time cursor
    cur0 = ax0.axhline(0.0, color=LIGHT_BLUE, lw=0.9, alpha=0.75)
    cur1 = ax1.axhline(0.0, color=DARK_BLUE, lw=0.9, alpha=0.65)

    fig.tight_layout(w_pad=1.6)

    # 80 advancing frames (stride 2 over 161 time rows) + 26 hold frames
    step_indices = list(range(2, n_t, 2)) + [n_t - 1]
    frames = step_indices + [n_t - 1] * 26

    buf_cl = np.zeros_like(P_cl)
    buf_q = np.zeros_like(P_q)

    def update(row_end):
        buf_cl[:] = 0.0
        buf_q[:] = 0.0
        buf_cl[:row_end + 1] = P_cl[:row_end + 1]
        buf_q[:row_end + 1] = P_q[:row_end + 1]
        im0.set_data(buf_cl)
        im1.set_data(buf_q)
        t_now = ts[row_end]
        vis = row_end < n_t - 1
        cur0.set_ydata([t_now, t_now])
        cur1.set_ydata([t_now, t_now])
        cur0.set_visible(vis)
        cur1.set_visible(vis)
        return im0, im1, cur0, cur1

    os.makedirs(FIGDIR, exist_ok=True)
    out_path = os.path.join(FIGDIR, "fig_spacetime.gif")
    anim = FuncAnimation(fig, update, frames=frames, interval=50, blit=False)
    anim.save(out_path, writer=PillowWriter(fps=20))
    plt.close(fig)
    print(f"wrote figures/fig_spacetime.gif ({os.path.getsize(out_path) / 1024:.0f} KB)")


def main():
    style()
    plt.rcParams.update({"font.size": 9.5})
    v, w, V, c = build_cycle_eigensystem(N=101)
    make_profile_gif(v, w, V, c)
    make_spacetime_gif(v, w, V, c)


if __name__ == "__main__":
    main()
