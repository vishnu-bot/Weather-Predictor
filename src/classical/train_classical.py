"""
Model 1: Classical ML on All Features.

Trains a Gradient Boosting Regressor on all weather features
from 17 European cities to predict Basel's mean temperature.
Uses 500-row subsample for training consistency with quantum models.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
import sys

# Add parent directory (src) to system path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_loader import load_data, clean_data, TARGET_COLUMN
from preprocessing import get_preprocessor
from classical_model import build_model

def main():
    print("=" * 60)
    print("  MODEL 1: Classical ML (Full Features)")
    print("=" * 60)
    
    print("Loading data...")
    try:
        df = load_data()
        df = clean_data(df)
    except FileNotFoundError as e:
        print(e)
        return

    # Subsample to 500 rows
    if len(df) > 500:
        print(f"Subsampling from {len(df)} to 500 rows...")
        df = df.sample(n=500, random_state=42)

    # Separate Target and Features
    X = df.drop(TARGET_COLUMN, axis=1)
    y = df[TARGET_COLUMN]

    print(f"Data shape: {df.shape}")
    print(f"Features: {X.shape[1]}")
    print(f"Target: {TARGET_COLUMN}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Build model
    preprocessor = get_preprocessor()
    model = build_model(preprocessor)

    # Train
    print("Training Gradient Boosting Model...")
    model.fit(X_train, y_train)

    # Predict
    print("Evaluating...")
    y_pred = model.predict(X_test)

    # Metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print(f"\nClassical (Full) Performance:")
    print(f"  R2 Score: {r2:.4f}")
    print(f"  MAE:      {mae:.4f}")
    print(f"  MSE:      {mse:.4f}")
    print(f"  RMSE:     {rmse:.4f}")

    # Save model
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/classical_model.pkl')
    print("\nModel saved to models/classical_model.pkl")

if __name__ == "__main__":
    main()
