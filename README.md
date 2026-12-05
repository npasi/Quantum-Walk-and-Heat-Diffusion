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

## Visual Walkthrough

### 1. Diffusion vs. quantum walk on a cycle
On a 101-vertex cycle ($L = 2I - A$), heat diffusion spreads diffusively ($\sigma \sim \sqrt{2t}$), whereas the quantum walk moves as two interfering ballistic fronts ($\sigma \sim \sqrt{2}\,t$). Faster spreading alone does not give an algorithmic speedup—the rest of the paper asks which graph symmetries do.

<p align="center">
  <img src="figures/fig_spectral.png" width="90%" alt="Diffusion and quantum walk on a 101-vertex cycle" />
</p>

### 2. Grover search on the complete graph
On $K_N$, evolving under $H = L$ for $t = \pi/N$ reproduces Grover's diffusion operator $2|s\rangle\langle s| - I$. Vertex symmetry confines the walk to a two-dimensional plane, giving the $O(\sqrt{N})$ quadratic speedup.

<p align="center">
  <img src="figures/fig_grover.png" width="88%" alt="Grover search as a quantum walk on K_N" />
</p>

### 3. Welded trees: valley vs. flat line
Joining two depth-$n$ binary trees with a random cycle preserves the $(2n+2)$-dimensional subspace of uniform level states. Classically, branching creates a valley that traps the walker in the middle; quantumly, the line is flat and a coherent pulse crosses straight to the exit.

<p align="center">
  <img src="figures/fig_welded.png" width="90%" alt="Classical diffusion vs. quantum walk on the welded tree" />
</p>

### 4. Scaling and separation
Up to $n = 400$, the quantum front reaches the exit in linear time $t_0 \approx 0.71\,n$ (with $5/6$ average transmission across the weld) and polynomially decaying peak probability, while the classical random walk takes $\Theta(2^n)$ steps.

<p align="center">
  <img src="figures/fig_scaling.png" width="90%" alt="Arrival time, success probability, and classical vs. quantum scaling" />
</p>

| Quantity | Classical | Quantum |
| :--- | :--- | :--- |
| **Transport time** | Mean random-walk hitting time: $\Theta(2^n)$ discrete steps | First exit peak: $O(n)$ continuous evolution time |
| **Exit probability** | Stationary occupation under diffusion: $1/N$ | First-peak probability: approximately power-law decay in simulations |
| **Query complexity** | Exponential lower bound: $2^{\Omega(n)}$ | Polynomial upper bound: $\operatorname{poly}(n)$ |

*The first two rows summarise simulated walk dynamics; the third states the black-box oracle separation proved by Childs et al. (2003).*

### 5. Circuit synthesis in Qiskit ($n = 2$)
Using a precomputed three-edge colouring $A = A_1 + A_2 + A_3$, each pairing step compiles into reversible oracle calls and controlled swap phases combined via a first-order product formula. On the 14-vertex, 10-qubit instance, $s = 8$ steps give exit probability $0.834$ against $0.825$ exact.

<p align="center">
  <img src="figures/circuit_qiskit.png" width="58%" alt="Qiskit circuit for one colour step" />
  <img src="figures/fig_circuit.png" width="34%" alt="Exact walk vs. Qiskit circuit exit probability" />
</p>

### 6. Breaking the symmetry
Adding static random on-site energies $H = A + W\sum_v \xi_v |v\rangle\langle v|$ keeps the walk unitary while breaking level symmetry. Full-graph simulations up to $n = 12$ ($16{,}382$ vertices) show amplitude leaking off the column subspace, with an empirical weak-disorder collapse against $W^2 t_{\mathrm{peak}}$.

<p align="center">
  <img src="figures/fig_disorder.png" width="88%" alt="Full-graph welded-tree simulations with static on-site disorder" />
</p>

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
    └── make_spectral_gif.py  # Animated Figure 1 GIF for the README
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

## Key References

- E. Farhi and S. Gutmann, *Quantum computation and decision trees*, Phys. Rev. A **58**, 915 (1998).
- L. K. Grover, *A fast quantum mechanical algorithm for database search*, Proc. 28th STOC, pp. 212–219 (1996).
- A. M. Childs, R. Cleve, E. Deotto, E. Farhi, S. Gutmann, and D. A. Spielman, *Exponential algorithmic speedup by a quantum walk*, Proc. 35th STOC, pp. 59–68 (2003).
- R. Babbush, D. W. Berry, R. Kothari, R. D. Somma, and N. Wiebe, *Exponential quantum speedup in simulating coupled classical oscillators*, Phys. Rev. X **13**, 041041 (2023).
