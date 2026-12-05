"""Numerical checks for the search section (complete graph K_N).

Run:  python3 check_search.py
Prints the numbers quoted in the paper; makes no figure.

1. exp(-i L pi / N) equals Grover's diffusion operator 2|s><s| - I.
2. Continuous-time search (Farhi-Gutmann, Childs-Goldstone): the walk with the
   marked vertex added to the Hamiltonian, H = L / N - |w><w|, started in the
   uniform state |s>, is at the marked vertex with probability sin^2(t / sqrt N).
"""
import numpy as np


def laplacian_complete(N):
    return N * np.eye(N) - np.ones((N, N))


def main():
    for N in (16, 256, 1024):
        L = laplacian_complete(N)
        s = np.ones(N) / np.sqrt(N)
        w, V = np.linalg.eigh(L)
        U = (V * np.exp(-1j * w * np.pi / N)) @ V.T
        err = np.abs(U - (2 * np.outer(s, s) - np.eye(N))).max()

        H = L / N
        H[0, 0] -= 1.0  # marked vertex w = 0
        e, V = np.linalg.eigh(H)
        ts = np.linspace(0, np.pi * np.sqrt(N), 2001)
        amp = (V[0] * (V.T @ s)) @ np.exp(-1j * np.outer(e, ts))
        p = np.abs(amp) ** 2
        k = p.argmax()
        dev = np.abs(p - np.sin(ts / np.sqrt(N)) ** 2).max()
        print(f"N={N:5d}: |exp(-i L pi/N) - (2|s><s| - I)| = {err:.1e};  continuous-time search: "
              f"max success {p[k]:.6f} at t={ts[k]:.3f} (pi sqrt(N)/2 = {np.pi * np.sqrt(N) / 2:.3f}), "
              f"gap {e[1] - e[0]:.5f} (2/sqrt(N) = {2 / np.sqrt(N):.5f}), "
              f"max |P - sin^2(t/sqrt N)| = {dev:.1e}")


if __name__ == "__main__":
    main()
