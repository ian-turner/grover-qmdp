import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import ZGate
from qiskit.visualization import plot_histogram
from qiskit_aer import AerSimulator


def cn_z(n: int) -> QuantumCircuit:
    qs = QuantumRegister(n)
    circ = QuantumCircuit(qs, name='C^%d-Z' % n)
    circ.append(ZGate().control(n-1), qs)
    return circ


def hadamards(n: int) -> QuantumCircuit:
    qs = QuantumRegister(n)
    circ = QuantumCircuit(qs, name='H(%d)' % n)
    for q in qs:
        circ.h(q)
    return circ


def grover_iterate(U: QuantumCircuit,
                   If: QuantumCircuit,
                   I0: QuantumCircuit) -> QuantumCircuit:
    n = U.num_qubits
    qs = QuantumRegister(n)
    circ = QuantumCircuit(qs, name='G')
    circ.append(If, qs)
    circ.append(U.inverse(), qs)
    circ.append(I0, qs)
    circ.append(U, qs)
    return circ


def grovers(G: QuantumCircuit):
    n = G.num_qubits
    r = int(np.floor(np.pi / (4 * np.arcsin(1/np.sqrt(2**n)))))
    qs = QuantumRegister(n)
    circ = QuantumCircuit(qs, name='Grover\'s')
    for _ in range(r):
        circ.append(G, qs)
    return circ


def main():
    # constructing test circuit
    n = 4
    U = hadamards(n)
    If = cn_z(n)
    I0 = cn_z(n)
    G = grover_iterate(U, If, I0)
    qc = grovers(G)

    # running simulation
    sim = AerSimulator()
    qc = transpile(qc, basis_gates=['u', 'cx'])
    qc.measure_all()
    result = sim.run(qc, shots=1000).result()
    plot_histogram(result.get_counts())
    plt.show()


if __name__ == '__main__':
    main()
