"""
Hybrid Quantum LSTM (QLSTM) Training Script.
Combines Quantum VQCs with classical skip connections on the final sequence variables.
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from data_loader import load_data, clean_data, TARGET_COLUMN
from preprocessing import get_preprocessor
from quantum.quantum_model import HybridQLSTMModel, build_sequences

LOOKBACK = 12   # months of history per sequence

def train_hybrid_qlstm():
    print("=" * 60)
    print("  MODEL 3: Hybrid QLSTM-Classical (Top Features + Residual)")
    print("=" * 60)

    # 1. Load Data
    df = load_data()
    df = clean_data(df)
    df = df.sort_index()

    # 2. Extract targets
    X = df.drop(TARGET_COLUMN, axis=1)
    y = df[TARGET_COLUMN].values

    # 3. Quick Feature Importance pass to find Top-8 features
    print("Preprocessing data and isolating top features...")
    preprocessor = get_preprocessor()
    X_processed = preprocessor.fit_transform(X)

    from sklearn.ensemble import GradientBoostingRegressor
    gbr = GradientBoostingRegressor(n_estimators=50, random_state=42)
    gbr.fit(X_processed, y)
    
    importances = gbr.feature_importances_
    top_indices = np.argsort(importances)[::-1][:8]
    print(f"Kept 8 most important features.")
    
    X_selected = X_processed[:, top_indices]

    # 4. Standard Scaling (0-1)
    from sklearn.preprocessing import MinMaxScaler
    feat_scaler = MinMaxScaler()
    X_scaled = feat_scaler.fit_transform(X_selected)

    y_scaler = MinMaxScaler()
    y_scaled = y_scaler.fit_transform(y.reshape(-1, 1))

    # 5. Build Sequences
    X_seq, y_seq = build_sequences(X_scaled, y_scaled, LOOKBACK)
    print(f"Sequence shape: X={X_seq.shape}, y={y_seq.shape}")

    # =========================================================================
    # QUANTUM BOTTLENECK: 
    MAX_SAMPLES = 5000
    if len(X_seq) > MAX_SAMPLES:
        print(f"Subsampling to {MAX_SAMPLES} sequences to manage quantum simulation times...")
        X_seq = X_seq[-MAX_SAMPLES:]
        y_seq = y_seq[-MAX_SAMPLES:]

    # 6. Chronological 80/20 split
    split = int(len(X_seq) * 0.8)
    X_train, X_test = X_seq[:split], X_seq[split:]
    y_train, y_test = y_seq[:split], y_seq[split:]

    # 7. Convert to Tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_test_t  = torch.tensor(X_test, dtype=torch.float32)
    y_test_t  = torch.tensor(y_test, dtype=torch.float32)

    # 8. Save artifacts
    os.makedirs('models', exist_ok=True)
    joblib.dump(top_indices, 'models/feature_indices.pkl')
    joblib.dump(feat_scaler, 'models/scaler_quantum.pkl') 
    joblib.dump(y_scaler, 'models/scaler_y.pkl')

    # 9. Model
    input_size = X_train.shape[2]
    model = HybridQLSTMModel(input_size=input_size, n_qubits=4)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"HybridQLSTMModel (4 Qubits) — input_size={input_size}, params={total_params:,}")

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # 10. Training Loop
    epochs     = 50
    batch_size = 64
    n_samples  = X_train_t.shape[0]

    print(f"Training for {epochs} epochs | batch={batch_size} | n_train={n_samples}...")
    model.train()
    import time
    start_time = time.time()

    for epoch in range(epochs):
        perm = torch.randperm(n_samples)
        epoch_loss = 0.0
        
        for i in range(0, n_samples, batch_size):
            idx = perm[i:i+batch_size]
            bx, by = X_train_t[idx], y_train_t[idx]

            optimizer.zero_grad()
            out  = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * bx.size(0)
            
        epoch_loss /= n_samples
        print(f"  Epoch {(epoch+1):3d}/{epochs} | Loss: {epoch_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.5f}")

    print(f"Training Time: {time.time() - start_time:.2f}s")

    # 11. Evaluate
    model.eval()
    with torch.no_grad():
        test_preds = model(X_test_t).numpy()

    y_pred = y_scaler.inverse_transform(test_preds)
    y_test_original = y_scaler.inverse_transform(y_test)

    r2   = r2_score(y_test_original, y_pred)
    mae  = mean_absolute_error(y_test_original, y_pred)
    mse  = mean_squared_error(y_test_original, y_pred)
    rmse = np.sqrt(mse)

    print(f"\nHybrid QLSTM Model Performance:")
    print(f"  R2 Score: {r2:.4f}")
    print(f"  MAE:      {mae:.4f}")
    print(f"  MSE:      {mse:.4f}")
    print(f"  RMSE:     {rmse:.4f}")

    # 12. Save
    torch.save(model.state_dict(), 'models/quantum_model_improved.pth')
    print("Model saved to models/quantum_model_improved.pth")

    return r2, mae, mse

if __name__ == "__main__":
    train_hybrid_qlstm()
