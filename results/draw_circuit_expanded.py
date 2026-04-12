import os
import pennylane as qml
import matplotlib.pyplot as plt
import numpy as np

n_qubits = 4
n_layers = 1
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev)
def expanded_vqc_circuit(inputs, weights):
    # --------------------------------------------------
    # 1. Expanded AngleEmbedding
    # --------------------------------------------------
    # Maps classical inputs to quantum rotations around the X-axis
    for i in range(n_qubits):
        qml.RX(inputs[i], wires=i)
        
    # --------------------------------------------------
    # 2. Expanded StronglyEntanglingLayers (for 1 Layer)
    # --------------------------------------------------
    # A general parametrized U3 rotation per qubit:
    for i in range(n_qubits):
        qml.Rot(weights[0, i, 0], weights[0, i, 1], weights[0, i, 2], wires=i)
        
    # CNOT Entanglement sequence: i entangled with (i + r) mod n
    # For layer 1, r = 1
    qml.CNOT(wires=[0, 1])
    qml.CNOT(wires=[1, 2])
    qml.CNOT(wires=[2, 3])
    qml.CNOT(wires=[3, 0])

    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

inputs = np.random.random(n_qubits) * np.pi
weights = np.random.random((n_layers, n_qubits, 3)) * np.pi

qml.drawer.use_style("black_white")
fig, ax = qml.draw_mpl(expanded_vqc_circuit)(inputs, weights)
fig.suptitle("Fully Expanded VQC (Gate-Level Equivalent)", fontsize="x-large")
plt.tight_layout()

output_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "vqc_circuit_expanded.png"))
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Diagram successfully saved to {output_path}")
