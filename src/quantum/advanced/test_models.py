"""
Quick test script to verify quantum models work correctly.
"""
import torch
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from quantum.quantum_model import PureQuantumModel, HybridQNN
from quantum.advanced.advanced_models import (
    VariationalQuantumRegressor, QuantumKernelModel,
    QAOAInspiredModel, DataReuploadingModel
)

print("="*60)
print("TESTING QUANTUM MODELS")
print("="*60)

n_qubits = 4
n_layers = 2
batch_size = 4

# Test data
x = torch.randn(batch_size, n_qubits)

models = {
    'PureQuantumModel': PureQuantumModel(n_qubits, n_layers),
    'HybridQNN': HybridQNN(n_qubits, n_layers),
    'VariationalQuantumRegressor (HW)': VariationalQuantumRegressor(n_qubits, n_layers, 'hardware_efficient'),
    'QuantumKernelModel': QuantumKernelModel(n_qubits, n_layers),
    'QAOAInspiredModel': QAOAInspiredModel(n_qubits, n_layers),
    'DataReuploadingModel': DataReuploadingModel(n_qubits, n_layers),
}

print(f"\nTesting with batch_size={batch_size}, n_qubits={n_qubits}\n")

for name, model in models.items():
    try:
        model.eval()
        with torch.no_grad():
            output = model(x)
        print(f"OK {name:40s} Output shape: {output.shape}")
        assert output.shape == (batch_size, 1), f"Expected shape ({batch_size}, 1), got {output.shape}"
    except Exception as e:
        print(f"FAIL {name:40s} ERROR: {str(e)[:50]}")

print("="*60)
print("TEST COMPLETE")
print("="*60)
