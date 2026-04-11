import torch
import pennylane as qml
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

n_qubits = 4
dev = qml.device("lightning.qubit", wires=n_qubits)

@qml.qnode(dev)
def circuit(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(n_qubits))
    qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

# Mock inputs
v = torch.randn(4)
weights = torch.randn(1, 4, 3)

print("Drawing in-depth circuit to PNG...")

# Use expansion_strategy to unroll High-Level templates into basic CNOT and Rotation gates
fig, ax = qml.draw_mpl(circuit, expansion_strategy="device", style="pennylane")(v, weights)

fig.suptitle("QLSTM Variational Quantum Circuit (In-Depth Base Gates)", fontsize=16, fontweight='bold', y=1.05)
plt.tight_layout()

image_path = os.path.join(os.path.dirname(__file__), "qlstm_circuit_deep.png")
fig.savefig(image_path, dpi=250, bbox_inches='tight')
print(f"✅ In-depth circuit diagram saved to: {image_path}")
