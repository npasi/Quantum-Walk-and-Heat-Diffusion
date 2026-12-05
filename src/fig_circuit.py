"""The welded-tree quantum walk as a circuit with oracle calls (Qiskit).

Run:  tools/venv/bin/python fig_circuit.py      (needs qiskit, numpy, matplotlib)
Writes figures/fig_circuit.pdf and prints the numbers quoted in the paper.

Construction (Childs et al. 2003, Section III B), for the welded tree of depth n:
  - every vertex gets a random name of m bits (m = 2n for n = 2);
  - the edges are coloured with 3 colours so that no vertex has two edges of
    the same colour; then A = A_1 + A_2 + A_3, one matching per colour;
  - the oracle for colour c is  V_c |a, b, r> = |a, b xor v_c(a), r xor f_c(a)>,
    where v_c(a) is the neighbour of a along colour c, and f_c(a) = 1 if there
    is none (then v_c(a) = 0);
  - one colour step  exp(-i A_c tau)  is  V_c  exp(-i T tau)  V_c  with
    T = (swap of registers a and b) on r = 0. exp(-i T tau) is built from
    CNOT, H, Toffoli and one controlled rotation on an ancilla;
  - exp(-i A t) is approximated by a product formula over the colours.

Registers: a (m qubits), b (m qubits), r (1 qubit), ancilla (1 qubit).
Each colour step uses two oracle calls.
"""
import warnings

import numpy as np
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=DeprecationWarning)
from qiskit import QuantumCircuit, QuantumRegister, transpile  # noqa: E402
from qiskit.circuit.library import UnitaryGate  # noqa: E402
from qiskit.quantum_info import Statevector  # noqa: E402

from common import ORANGE, INK2, style, save  # noqa: E402
from fig_welded import full_welded_tree  # noqa: E402


# ------------------------------------------------------------------ the graph
def edge_colouring(A, colours=3):
    """Proper edge colouring by backtracking. Returns {(u, v): colour}."""
    edges = [(u, v) for u in range(len(A)) for v in range(u + 1, len(A)) if A[u, v]]
    used = [set() for _ in range(len(A))]
    out = {}

    def place(i):
        if i == len(edges):
            return True
        u, v = edges[i]
        for c in range(colours):
            if c not in used[u] and c not in used[v]:
                used[u].add(c), used[v].add(c)
                out[(u, v)] = c
                if place(i + 1):
                    return True
                used[u].discard(c), used[v].discard(c)
        return False

    assert place(0), "no colouring found"
    return out


class WeldedTreeOracle:
    def __init__(self, n, m, seed=0):
        rng = np.random.default_rng(seed)
        self.n, self.m = n, m
        self.A, level = full_welded_tree(n, rng)
        self.N = len(self.A)
        self.entrance = 0
        self.exit = int(np.flatnonzero(level == 2 * n + 1)[0])
        self.name = rng.permutation(2 ** m)[: self.N]  # vertex -> m-bit name
        colour = edge_colouring(self.A)
        # neighbour[c][name] = name of the neighbour along colour c, or None
        self.neighbour = [dict() for _ in range(3)]
        for (u, v), c in colour.items():
            self.neighbour[c][int(self.name[u])] = int(self.name[v])
            self.neighbour[c][int(self.name[v])] = int(self.name[u])

    def gate(self, c):
        """V_c as a permutation of the basis states of (a, b, r)."""
        m = self.m
        dim = 2 ** (2 * m + 1)
        P = np.zeros((dim, dim))
        for a in range(2 ** m):
            v = self.neighbour[c].get(a)
            for b in range(2 ** m):
                for r in (0, 1):
                    src = a + (b << m) + (r << (2 * m))
                    if v is None:
                        dst = a + (b << m) + ((r ^ 1) << (2 * m))
                    else:
                        dst = a + ((b ^ v) << m) + (r << (2 * m))
                    P[dst, src] = 1.0
        # the spaces keep the label clear of the wire numbers in Qiskit's drawing
        return UnitaryGate(P, label=f"       V{c + 1}    ")

    def adjacency_in_names(self):
        """A and its colour parts as matrices on the 2^m names."""
        parts = []
        for c in range(3):
            M = np.zeros((2 ** self.m, 2 ** self.m))
            for a, v in self.neighbour[c].items():
                M[v, a] = 1.0
            parts.append(M)
        return sum(parts), parts


# ---------------------------------------------------------------- the circuit
def registers(m):
    return (QuantumRegister(m, "a"), QuantumRegister(m, "b"),
            QuantumRegister(1, "r"), QuantumRegister(1, "anc"))


def swap_rotation(m, tau):
    """exp(-i T tau), T = swap(a, b) on r = 0, without any oracle call."""
    a, b, r, anc = registers(m)
    qc = QuantumCircuit(a, b, r, anc)
    for k in range(m):          # rotate each pair (a_k, b_k) so that the
        qc.cx(a[k], b[k])       # antisymmetric state becomes |11>
        qc.h(a[k])
    for k in range(m):          # parity of the number of antisymmetric pairs
        qc.ccx(a[k], b[k], anc[0])
    qc.x(r[0])                  # swap has eigenvalue +1 / -1 for even / odd parity
    qc.crz(2 * tau, r[0], anc[0])
    qc.x(r[0])
    for k in reversed(range(m)):
        qc.ccx(a[k], b[k], anc[0])
    for k in reversed(range(m)):
        qc.h(a[k])
        qc.cx(a[k], b[k])
    return qc


def colour_step(oracle, V, c, tau):
    m = oracle.m
    a, b, r, anc = registers(m)
    qc = QuantumCircuit(a, b, r, anc)
    qc.append(V[c], [*a, *b, *r])
    qc.compose(swap_rotation(m, tau), inplace=True)
    qc.append(V[c], [*a, *b, *r])
    return qc


def trotter_step(oracle, V, tau, order):
    """One step of the product formula. Returns (circuit, oracle calls)."""
    m = oracle.m
    qc = QuantumCircuit(*registers(m))
    if order == 1:
        seq = [(0, tau), (1, tau), (2, tau)]
    else:  # symmetric (second order)
        seq = [(0, tau / 2), (1, tau / 2), (2, tau), (1, tau / 2), (0, tau / 2)]
    for c, x in seq:
        qc.compose(colour_step(oracle, V, c, x), inplace=True)
    return qc, 2 * len(seq)


def prepare_entrance(oracle):
    m = oracle.m
    qc = QuantumCircuit(*registers(m))
    name = int(oracle.name[oracle.entrance])
    for k in range(m):
        if (name >> k) & 1:
            qc.x(k)
    return Statevector.from_instruction(qc)


def run(oracle, V, t, steps, order):
    """Exit probability after `steps` product-formula steps for total time t.
    Returns (P_exit, probability outside b = r = anc = 0, oracle calls, state)."""
    m = oracle.m
    step, calls = trotter_step(oracle, V, t / steps, order)
    sv = prepare_entrance(oracle)
    for _ in range(steps):
        sv = sv.evolve(step)
    p_a = sv.probabilities(qargs=list(range(m)))
    clean = np.abs(np.asarray(sv)[: 2 ** m]) ** 2  # b = 0, r = 0, anc = 0
    return p_a[int(oracle.name[oracle.exit])], 1 - clean.sum(), calls * steps, sv


def exact_exit_probability(oracle, ts):
    A, _ = oracle.adjacency_in_names()
    w, U = np.linalg.eigh(A)
    i, o = int(oracle.name[oracle.entrance]), int(oracle.name[oracle.exit])
    with np.errstate(all="ignore"):  # numpy 2.0 / Accelerate: spurious matmul warnings
        p = np.abs((U[o] * U[i]) @ np.exp(-1j * np.outer(w, ts))) ** 2
    assert np.isfinite(p).all()
    return p


def check_colour_step(oracle, V, tau=0.37):
    """Largest difference between the circuit for one colour step and
    exp(-i A_c tau), on all states |a, 0, 0, 0>."""
    m = oracle.m
    _, parts = oracle.adjacency_in_names()
    worst = 0.0
    for c in range(3):
        w, U = np.linalg.eigh(parts[c])
        with np.errstate(all="ignore"):  # see exact_exit_probability
            target = (U * np.exp(-1j * w * tau)) @ U.T
        assert np.isfinite(target).all()
        qc = colour_step(oracle, V, c, tau)
        for a in range(2 ** m):
            init = np.zeros(2 ** (2 * m + 2), dtype=complex)
            init[a] = 1.0
            out = np.asarray(Statevector(init).evolve(qc))
            worst = max(worst, np.abs(out[: 2 ** m] - target[:, a]).max(),
                        np.abs(out[2 ** m:]).max())
    return worst


def main():
    n, m = 2, 4
    oracle = WeldedTreeOracle(n, m)
    V = [oracle.gate(c) for c in range(3)]
    print(f"Welded tree n={n}: {oracle.N} vertices, names of {m} bits, "
          f"{2 * m + 2} qubits (a: {m}, b: {m}, r: 1, ancilla: 1)")
    print(f"  entrance name {int(oracle.name[oracle.entrance]):0{m}b}, "
          f"exit name {int(oracle.name[oracle.exit]):0{m}b}")
    print(f"One colour step vs exp(-i A_c tau): largest difference {check_colour_step(oracle, V):.1e}")

    ops = transpile(swap_rotation(m, 0.3), basis_gates=["cx", "h", "ccx", "crz", "x"],
                    optimization_level=0).count_ops()
    print(f"Gates in one colour step besides the 2 oracle calls: {dict(ops)}")
    print(swap_rotation(2, 0.3).draw(output="text", fold=120))

    ts = np.linspace(0, 8, 1601)
    p_exact = exact_exit_probability(oracle, ts)
    k = int(np.argmax(p_exact[: 801]))
    t_star, p_star = ts[k], p_exact[k]
    print(f"Exact walk: first peak of the exit probability {p_star:.4f} at t = {t_star:.3f}")

    results = {}
    for order in (1, 2):
        rows = []
        for steps in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64):
            p, leak, calls, _ = run(oracle, V, t_star, steps, order)
            rows.append((steps, calls, p, leak))
        results[order] = np.array(rows)
        print(f"Product formula of order {order}, total time t = {t_star:.3f}:")
        for steps, calls, p, leak in rows:
            print(f"  steps={int(steps):3d}  oracle calls={int(calls):4d}  P_exit={p:.4f}  "
                  f"error={abs(p - p_star):.1e}  outside b=r=anc=0: {leak:.1e}")

    # the exit probability over time with a fixed step, first order
    tau = 0.25
    step, calls = trotter_step(oracle, V, tau, 1)
    sv = prepare_entrance(oracle)
    t_pts, p_pts = [0.0], [0.0]
    for j in range(1, 33):
        sv = sv.evolve(step)
        t_pts.append(j * tau)
        p_pts.append(sv.probabilities(qargs=list(range(m)))[int(oracle.name[oracle.exit])])
    dev = np.abs(np.array(p_pts) - exact_exit_probability(oracle, np.array(t_pts))).max()
    print(f"First order with fixed step {tau}: largest deviation from the exact curve "
          f"up to t = 8: {dev:.1e} ({calls} oracle calls per step)")

    # measurement: sample the name register
    steps = 8
    p8, _, calls, sv = run(oracle, V, t_star, steps, 1)
    sv.seed(1)
    shots = 10000
    counts = sv.sample_counts(shots, qargs=list(range(m)))
    exit_bits = f"{int(oracle.name[oracle.exit]):0{m}b}"
    print(f"First order, {steps} steps ({calls} oracle calls), P_exit = {p8:.4f}; {shots} shots: "
          f"exit name measured {counts.get(exit_bits, 0)} times")

    # extra check with a deeper tree (names of ceil(log2 N) bits to keep it small)
    big = WeldedTreeOracle(3, 5)
    Vb = [big.gate(c) for c in range(3)]
    tb = np.linspace(0, 6, 1201)
    pb = exact_exit_probability(big, tb)
    kb = int(np.argmax(pb))
    p, leak, calls, _ = run(big, Vb, tb[kb], 16, 1)
    print(f"n=3 ({big.N} vertices, 12 qubits): exact first peak {pb[kb]:.4f} at t={tb[kb]:.3f}; "
          f"circuit, first order, 16 steps ({calls} oracle calls): {p:.4f}")

    # ---------------------------------------------------------------- figure
    style()
    fig, ax = plt.subplots(figsize=(2.75, 1.65), layout="constrained")
    ax.plot(ts, p_exact, color=INK2, lw=1, label="exact walk")
    ax.plot(t_pts, p_pts, "o", color=ORANGE, ms=3, label=r"circuit, $\tau=0.25$")
    ax.set_title("Exit probability, $n=2$", fontsize=9)
    ax.set_xlabel("time $t$")
    ax.set_ylabel("probability at exit")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, 8)
    ax.grid(True, which="major")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="upper right", handlelength=1.6)
    save(fig, "fig_circuit")

    # Qiskit's own drawing of one colour step (Figure 6 of the paper)
    import os
    from common import FIGDIR
    one = colour_step(oracle, V, 0, tau)
    with open(os.path.join(FIGDIR, "circuit_qiskit.txt"), "w") as f:
        f.write(str(one.draw(output="text", fold=200)) + "\n")
    # wires drawn in the order a0, b0, a1, b1, ... so that each pair is adjacent
    order = [q for k in range(m) for q in (k, m + k)] + [2 * m, 2 * m + 1]
    drawing = one.draw(output="mpl", fold=-1, scale=0.7, wire_order=order,
                       style={"fontsize": 20, "subfontsize": 14})  # needs pylatexenc
    for ext in ("pdf", "png"):
        drawing.savefig(os.path.join(FIGDIR, f"circuit_qiskit.{ext}"), dpi=200,
                        bbox_inches="tight", pad_inches=0.02)
    print("wrote figures/circuit_qiskit.pdf, .png and .txt")


if __name__ == "__main__":
    main()
