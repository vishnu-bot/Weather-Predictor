"""
Classical Model Prediction Script.

Loads the trained Classical model and predicts temperature
for given weather parameters from other cities.
"""
import joblib
import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from data_loader import load_data, clean_data, TARGET_COLUMN

def predict_temperature(input_dict):
    """
    Loads the trained model and predicts Basel mean temperature
    for the given weather input from other cities.
    
    Args:
        input_dict: dict with feature names as keys and values.
    """
    model_path = 'models/classical_model.pkl'
    if not os.path.exists(model_path):
        print("Error: Model file not found. Please train the model first.")
        return None

    print(f"Loading model from {model_path}...")
    model = joblib.load(model_path)
    
    input_data = pd.DataFrame([input_dict])
    
    prediction = model.predict(input_data)[0]
    return prediction

if __name__ == "__main__":
    # Sample: use a row from the dataset as example input
    df = load_data()
    df = clean_data(df)
    
    X = df.drop(TARGET_COLUMN, axis=1)
    actual = df[TARGET_COLUMN].iloc[0]
    
    # Use the first row as example
    sample = X.iloc[0].to_dict()
    
    predicted_temp = predict_temperature(sample)
    
    if predicted_temp is not None:
        print(f"\n{'='*40}")
        print(f"  Actual Temperature:    {actual:.2f} °C")
        print(f"  Predicted Temperature: {predicted_temp:.2f} °C")
        print(f"{'='*40}")
