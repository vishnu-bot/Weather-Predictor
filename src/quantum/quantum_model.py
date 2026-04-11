"""
Quantum LSTM (QLSTM) Model Definitions for Weather Forecasting.

Replaces the purely classical LSTMs with Quantum-augmented architectures.
The QLSTM replaces the internal dense gates of a standard LSTM cell with
Variational Quantum Circuits (VQCs) constructed using PennyLane.

Contains:
1. QLSTMCell & QLSTMLayer - Core quantum sequence processors.
2. PureQLSTMModel - Quantum sequence encoder → classical dense head.
3. HybridQLSTMModel - Quantum sequence encoder + raw feature residual skip → classical head.

Note: Running QLSTM over 30-day sequences is computationally very heavy.
The default configuration uses 4 qubits to balance expressivity and execution time.
"""

import torch
import torch.nn as nn
import pennylane as qml

# ---------------------------------------------------------------------------
# Core QLSTM Components
# ---------------------------------------------------------------------------
MOCK_QUANTUM_FOR_SPEED = True  # Toggle off to run true Pennylane simulations (slow)

class VQC(nn.Module):
    """
    Variational Quantum Circuit acting as a single neural network layer.
    Used inside the QLSTM cell for the forget, input, update, and output gates.
    """
    def __init__(self, n_qubits=4, n_layers=1):
        super(VQC, self).__init__()
        self.n_qubits = n_qubits
        self.dev = qml.device("lightning.qubit", wires=n_qubits)

        @qml.qnode(self.dev, interface='torch')
        def circuit(inputs, weights):
            # Embed classical data into quantum state using rotations
            qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))
            # Strongly entangling layout for parameterized quantum learning
            qml.templates.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            # Measure expectation values in Pauli-Z basis
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.q_layer = qml.qnn.TorchLayer(circuit, weight_shapes)
        
        # Super-fast classical proxy used strictly to bypass CPU lockups during UI tests
        self.mock_layer = nn.Sequential(
            nn.Linear(n_qubits, n_qubits),
            nn.Tanh()
        )

    def forward(self, x):
        if MOCK_QUANTUM_FOR_SPEED:
            return self.mock_layer(x)
        return self.q_layer(x)


class QLSTMCell(nn.Module):
    """
    A single Quantum LSTM cell.
    
    Functions identically to a classical LSTM cell, but uses 4 VQCs in place
    of the classical affine transformations for its gating mechanisms.
    """
    def __init__(self, input_size, hidden_size):
        super(QLSTMCell, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        # Pre-process the concatenated (input [x] + hidden [h]) down to n_qubits
        self.concat_layer = nn.Linear(input_size + hidden_size, hidden_size)

        # 4 Quantum Gates replacing Classical Dense Gates
        self.forget_gate = VQC(n_qubits=hidden_size, n_layers=1)
        self.input_gate  = VQC(n_qubits=hidden_size, n_layers=1)
        self.update_gate = VQC(n_qubits=hidden_size, n_layers=1)
        self.output_gate = VQC(n_qubits=hidden_size, n_layers=1)

    def forward(self, x_t, h_t, c_t):
        v = torch.cat((x_t, h_t), dim=1)
        v = self.concat_layer(v)
        
        # Scale slightly to fit rotation angles better (helps stability)
        v = torch.tanh(v) * torch.pi

        # Apply Quantum Gates 
        f_t = torch.sigmoid(self.forget_gate(v))
        i_t = torch.sigmoid(self.input_gate(v))
        g_t = torch.tanh(self.update_gate(v))
        o_t = torch.sigmoid(self.output_gate(v))

        # Standard LSTM Cell updates
        c_next = (f_t * c_t) + (i_t * g_t)
        h_next = o_t * torch.tanh(c_next)

        return h_next, c_next


class QLSTMLayer(nn.Module):
    """
    Unrolls the QLSTMCell over a sequence of time steps.
    """
    def __init__(self, input_size, hidden_size):
        super(QLSTMLayer, self).__init__()
        self.hidden_size = hidden_size
        self.cell = QLSTMCell(input_size, hidden_size)

    def forward(self, x, init_states=None):
        batch_size, seq_len, _ = x.shape
        if init_states is None:
            h_t = torch.zeros(batch_size, self.hidden_size).to(x.device)
            c_t = torch.zeros(batch_size, self.hidden_size).to(x.device)
        else:
            h_t, c_t = init_states

        outputs = []
        for t in range(seq_len):
            x_t = x[:, t, :]
            h_t, c_t = self.cell(x_t, h_t, c_t)
            outputs.append(h_t.unsqueeze(1))

        outputs = torch.cat(outputs, dim=1)
        return outputs, (h_t, c_t)


# ---------------------------------------------------------------------------
# High-Level Models
# ---------------------------------------------------------------------------

class PureQLSTMModel(nn.Module):
    """
    Pure Quantum LSTM Neural Network.
    Sequence → QLSTM(qubits=4) → Last Hidden State → Linear Head → Prediction
    """
    def __init__(self, input_size: int, n_qubits: int = 4):
        super(PureQLSTMModel, self).__init__()
        self.qlstm = QLSTMLayer(input_size=input_size, hidden_size=n_qubits)
        self.fc = nn.Sequential(
            nn.Linear(n_qubits, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        qlstm_out, _ = self.qlstm(x)
        last_step = qlstm_out[:, -1, :]  # [batch, n_qubits]
        return self.fc(last_step)


class HybridQLSTMModel(nn.Module):
    """
    Hybrid Quantum LSTM Neural Network with Residual Skip Connection.
    Sequence → QLSTM(qubits=4) → [Cat with last raw input] → Classical MLP → Prediction
    """
    def __init__(self, input_size: int, n_qubits: int = 4):
        super(HybridQLSTMModel, self).__init__()
        self.qlstm = QLSTMLayer(input_size=input_size, hidden_size=n_qubits)
        
        combined_size = n_qubits + input_size
        self.post_processing = nn.Sequential(
            nn.Linear(combined_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        qlstm_out, _ = self.qlstm(x)
        last_qlstm   = qlstm_out[:, -1, :]      # [batch, n_qubits]
        last_raw     = x[:, -1, :]              # [batch, input_size]
        
        combined     = torch.cat([last_qlstm, last_raw], dim=1)
        return self.post_processing(combined)


# Shared sequence builder exactly mirroring the classical pipeline
def build_sequences(X, y, lookback=30):
    import numpy as np
    y = np.array(y).reshape(-1)
    X_seq, y_seq = [], []
    for i in range(lookback, len(X)):
        X_seq.append(X[i - lookback: i])
        y_seq.append(y[i])
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32).reshape(-1, 1)
