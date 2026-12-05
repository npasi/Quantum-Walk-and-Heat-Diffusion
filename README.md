# From Heat Diffusion to Quantum Walks: A Spectral Perspective

**Applications to Grover Search and Welded Tree Traversal**  
Mads Moegelvang, Niccolò Pasi, Justin Stoica — *University of California, Berkeley*

<p align="center">
  <img src="figures/berkeley_seal.png" width="105" alt="University of California, Berkeley" />
</p>

> **Paper:** [**`paper.pdf`**](https://npasi.github.io/Quantum-Walk-and-Heat-Diffusion/paper.pdf) (12 pages, main text in 10 pages) · **LaTeX source:** [`paper.tex`](paper.tex)

<p align="center">
  <img src="figures/fig_spectral.gif" width="92%" alt="Animated comparison of classical diffusion and quantum walk on a 101-vertex cycle" />
  <br />
  <em>Classical heat diffusion (e<sup>&minus;tL</sup>) vs. continuous-time quantum walk (e<sup>&minus;itL</sup>) on a 101-vertex cycle.</em>
</p>

---

## Overview

Heat diffusion on a graph ($\dot p = -Lp$, solution $e^{-tL}$) and a continuous-time quantum walk ($|\psi(t)\rangle = e^{-itH}|\psi(0)\rangle$) share the same spectral structure, yet behave differently: diffusion damps every non-uniform eigenmode until only the uniform distribution remains, whereas unitary evolution preserves amplitudes and accumulates relative phases.

This repository accompanies our report [`paper.pdf`](https://npasi.github.io/Quantum-Walk-and-Heat-Diffusion/paper.pdf), which examines when graph symmetry turns this difference into a computational advantage—first on the complete graph $K_N$ (Grover search), and then on the welded-tree graph of Childs *et al.* (exponential oracle separation), together with a small-scale Qiskit circuit implementation and a full-graph disorder study.

---

## Repository Structure

```text
Quantum-Walk-and-Heat-Diffusion/
├── paper.pdf              # Final report (12 pages)
├── paper.tex              # LaTeX source of the report
├── requirements.txt       # Python dependencies
├── figures/               # Vector PDFs (for LaTeX) and PNGs (for README)
└── src/
    ├── common.py          # Reduced line model and shared plotting style
    ├── check_search.py    # Complete-graph diffusion operator & continuous search checks
    ├── fig_welded.py      # Full-graph vs. reduced check (n = 6) and Figure 4
    ├── fig_weld.py        # Weld scattering and Figure 3c
    ├── fig_scaling.py     # Scaling up to n = 400 and Figure 5
    ├── fig_circuit.py     # Qiskit n = 2 circuit simulation and Figure 6
    ├── fig_disorder.py    # Sparse full-graph disorder runs up to n = 12 and Figure 7
    └── make_spectral_gif.py  # Animated Figure 1 GIFs for the README
```

---

## Reproducing the Results

Install dependencies in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run any verification or figure script from the repository root (outputs are written to `figures/`):

```bash
python3 src/check_search.py
python3 src/fig_welded.py
python3 src/fig_weld.py
python3 src/fig_scaling.py
python3 src/fig_circuit.py
python3 src/fig_disorder.py
```

Rebuild the report PDF (requires `pdflatex` with `lmodern`, `amsmath`, `tikz`, `booktabs`, `tabularx`):

```bash
pdflatex paper.tex && pdflatex paper.tex
```

---

## Space-Time Evolution (Figure 1)

On a 101-vertex cycle ($L = 2I - A$), classical diffusion stays localised around the starting vertex, whereas the quantum walk fans out linearly with crisp interference fringes.

<p align="center">
  <img src="figures/fig_spacetime.gif" width="88%" alt="Animated space-time maps of diffusion and quantum walk on a 101-vertex cycle" />
</p>

---

## Key References

- E. Farhi and S. Gutmann, *Quantum computation and decision trees*, Phys. Rev. A **58**, 915 (1998).
- L. K. Grover, *A fast quantum mechanical algorithm for database search*, Proc. 28th STOC, pp. 212–219 (1996).
- A. M. Childs, R. Cleve, E. Deotto, E. Farhi, S. Gutmann, and D. A. Spielman, *Exponential algorithmic speedup by a quantum walk*, Proc. 35th STOC, pp. 59–68 (2003).
- R. Babbush, D. W. Berry, R. Kothari, R. D. Somma, and N. Wiebe, *Exponential quantum speedup in simulating coupled classical oscillators*, Phys. Rev. X **13**, 041041 (2023).
