"""
Feature Importance Analysis for Weather Prediction.

Analyzes which features (from other European cities) most strongly
predict Basel's mean temperature using the trained Classical model.
"""
import joblib
import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

def analyze_feature_importance():
    model_path = 'models/classical_model.pkl'
    if not os.path.exists(model_path):
        print("Model not found. Train the classical model first.")
        return None

    print("Loading Classical Model...")
    model = joblib.load(model_path)
    
    # Extract the Regressor and Preprocessor
    regressor = model.named_steps['regressor']
    preprocessor = model.named_steps['preprocessor']
    
    # Get feature names from the preprocessor
    # Since we use a simple Pipeline (Imputer + Scaler), feature names pass through
    if hasattr(preprocessor, 'get_feature_names_out'):
        all_features = preprocessor.get_feature_names_out()
    else:
        # Fallback: load data to get column names
        from data_loader import load_data, clean_data, TARGET_COLUMN
        df = load_data()
        df = clean_data(df)
        all_features = [c for c in df.columns if c != TARGET_COLUMN]
    
    # Get Importances
    importances = regressor.feature_importances_
    
    # Create DataFrame
    feature_imp = pd.DataFrame({'Feature': all_features, 'Importance': importances})
    feature_imp = feature_imp.sort_values(by='Importance', ascending=False)
    
    print("\n--- Top 10 Features Driving Temperature Prediction ---")
    print(feature_imp.head(10).to_string(index=False))
    
    print("\n--- Top 8 Features (for Quantum Model) ---")
    top_8 = feature_imp.head(8)['Feature'].tolist()
    for i, f in enumerate(top_8, 1):
        print(f"  {i}. {f}")
    
    return top_8

if __name__ == "__main__":
    analyze_feature_importance()
