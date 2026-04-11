import torch
import torch.nn as nn

class ClassicalLSTM(nn.Module):
    """
    Classical LSTM Model for Time-Series Weather Forecasting.
    
    Structure:
      - LSTM Encoder (processes sequential input)
      - Fully Connected Head (processes final hidden state for real-value prediction)
    """
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2):
        super(ClassicalLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size, 
            hidden_size=hidden_size, 
            num_layers=num_layers, 
            batch_first=True
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_size)
        lstm_out, _ = self.lstm(x)
        # Take the output from the final time step
        last_step_out = lstm_out[:, -1, :]
        predictions = self.fc(last_step_out)
        return predictions

def build_sequences(X, y, lookback=30):
    """
    Convert 2D classical matrices into 3D LSTM sequence tensors.
    """
    import numpy as np
    y = np.array(y).reshape(-1)
    
    X_seq, y_seq = [], []
    for i in range(lookback, len(X)):
        X_seq.append(X[i - lookback: i])
        y_seq.append(y[i])
        
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32).reshape(-1, 1)
