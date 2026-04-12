import os
import pennylane as qml
import matplotlib.pyplot as plt
import numpy as np

n_qubits = 4
n_layers = 1
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev)
def vqc_circuit(inputs, weights):
    qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))
    qml.templates.StronglyEntanglingLayers(weights, wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

# Dummy inputs to allow PennyLane to trace the circuit operations
inputs = np.random.random(n_qubits) * np.pi
weights = np.random.random((n_layers, n_qubits, 3)) * np.pi

# Draw using PennyLane's matplotlib drawer
qml.drawer.use_style("black_white")
fig, ax = qml.draw_mpl(vqc_circuit)(inputs, weights)
fig.suptitle("Variational Quantum Circuit (VQC) - Weather Predictor", fontsize="x-large")
plt.tight_layout()

# Save the plot
output_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "vqc_circuit.png"))
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"Diagram successfully saved to {output_path}")
