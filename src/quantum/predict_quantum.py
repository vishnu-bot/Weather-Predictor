"""
Quantum Model Prediction Script.

Loads the trained Hybrid Quantum model and makes a temperature prediction
for a given set of weather parameters from other cities.
"""
import torch
import joblib
import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from data_loader import load_data, clean_data, TARGET_COLUMN
from quantum_model import HybridQNN


def predict_quantum_temperature(input_dict):
    """
    Predicts Basel mean temperature using the trained Hybrid Quantum model.
    
    Args:
        input_dict: dict with feature names as keys and values.
    """
    # 1. Check required files
    required_files = [
        'models/quantum_model_improved.pth',
        'models/feature_indices.pkl',
        'models/scaler_quantum.pkl',
        'models/scaler_y.pkl',
        'models/preprocessor.pkl'
    ]
    for f in required_files:
        if not os.path.exists(f):
            print(f"Error: {f} not found. Train all models first.")
            return None
    
    # 2. Load artifacts
    indices = joblib.load('models/feature_indices.pkl')
    feature_scaler = joblib.load('models/scaler_quantum.pkl')
    y_scaler = joblib.load('models/scaler_y.pkl')
    preprocessor = joblib.load('models/preprocessor.pkl')
    
    # 3. Create DataFrame
    input_data = pd.DataFrame([input_dict])
    
    # 4. Preprocess → Select → Scale
    try:
        X_processed = preprocessor.transform(input_data)
        X_selected = X_processed[:, indices]
        X_scaled = feature_scaler.transform(X_selected)
        
        # 5. Load Model
        n_qubits = len(indices)
        n_layers = 3
        model = HybridQNN(n_qubits=n_qubits, n_layers=n_layers)
        model.load_state_dict(torch.load('models/quantum_model_improved.pth', weights_only=True))
        model.eval()
        
        # 6. Predict
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        with torch.no_grad():
            pred_scaled = model(X_tensor).numpy()
        
        prediction = y_scaler.inverse_transform(pred_scaled)[0][0]
        return prediction
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        return None


if __name__ == "__main__":
    # Use a sample row from the dataset as example input
    df = load_data()
    df = clean_data(df)
    
    X = df.drop(TARGET_COLUMN, axis=1)
    actual = df[TARGET_COLUMN].iloc[0]
    
    sample = X.iloc[0].to_dict()
    
    print("--- QUANTUM MODEL PREDICTION ---")
    predicted_temp = predict_quantum_temperature(sample)
    
    if predicted_temp is not None:
        print(f"\n{'='*40}")
        print(f"  Actual Temperature:    {actual:.2f} °C")
        print(f"  Predicted Temperature: {predicted_temp:.2f} °C")
        print(f"{'='*40}")
