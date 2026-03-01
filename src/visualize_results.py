"""
Research-Quality Visualizations for Weather Prediction.

Generates the following plots in results/:
1. R2 Score Comparison (Bar Chart)
2. Full Metrics Comparison (Grouped Bar Chart)
3. Actual vs Predicted Scatter (1x3 Grid)
4. Temperature Distribution (Histogram + Time Series)
5. Feature Importance (Top 10 Bar Chart)
"""
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import joblib
import torch
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__))))
from data_loader import load_data, clean_data, TARGET_COLUMN
from preprocessing import get_preprocessor
from quantum.quantum_model import PureQuantumModel, HybridQNN

# ── Style Setup ──────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.2)
COLORS = {
    'Classical (Full)': '#2196F3',
    'Pure Quantum (PCA)': '#FF9800',
    'Hybrid Quantum (Residual)': '#4CAF50',
}
MODEL_ORDER = list(COLORS.keys())


def _get_predictions(sample_size=200):
    """Get predictions from all 3 models on a common sample."""
    df = load_data()
    df = clean_data(df)
    
    sample_df = df.sample(n=min(sample_size, len(df)), random_state=42)
    X = sample_df.drop(TARGET_COLUMN, axis=1)
    y_actual = sample_df[TARGET_COLUMN].values
    
    predictions = {'Actual': y_actual}
    
    # --- Model 1: Classical Full ---
    if os.path.exists('models/classical_model.pkl'):
        model = joblib.load('models/classical_model.pkl')
        predictions['Classical (Full)'] = model.predict(X)
    
    # --- Model 2: Pure Quantum ---
    if os.path.exists('models/quantum_pure_model.pth') and os.path.exists('models/pca.pkl'):
        preprocessor_q = joblib.load('models/preprocessor.pkl')
        pca = joblib.load('models/pca.pkl')
        feature_scaler = joblib.load('models/scaler_pca.pkl')
        y_scaler = joblib.load('models/scaler_y_pure.pkl')
        
        X_proc = preprocessor_q.transform(X)
        X_red = pca.transform(X_proc)
        X_sc = feature_scaler.transform(X_red)
        X_t = torch.tensor(X_sc, dtype=torch.float32)
        
        model = PureQuantumModel(n_qubits=8, n_layers=3)
        model.load_state_dict(torch.load('models/quantum_pure_model.pth', weights_only=True))
        model.eval()
        with torch.no_grad():
            pred = model(X_t).numpy()
        predictions['Pure Quantum (PCA)'] = y_scaler.inverse_transform(pred).flatten()
    
    # --- Model 3: Hybrid Quantum ---
    if os.path.exists('models/quantum_model_improved.pth') and os.path.exists('models/scaler_quantum.pkl'):
        preprocessor_full = get_preprocessor()
        preprocessor_full.fit(X)
        
        indices = joblib.load('models/feature_indices.pkl')
        feature_scaler = joblib.load('models/scaler_quantum.pkl')
        y_scaler = joblib.load('models/scaler_y.pkl')
        
        X_proc = preprocessor_full.transform(X)
        X_sel = X_proc[:, indices]
        X_sc = feature_scaler.transform(X_sel)
        X_t = torch.tensor(X_sc, dtype=torch.float32)
        
        model = HybridQNN(n_qubits=len(indices), n_layers=3)
        model.load_state_dict(torch.load('models/quantum_model_improved.pth', weights_only=True))
        model.eval()
        with torch.no_grad():
            pred = model(X_t).numpy()
        predictions['Hybrid Quantum (Residual)'] = y_scaler.inverse_transform(pred).flatten()
    
    return predictions


def plot_r2_comparison():
    """Plot 1: R2 Score Bar Chart."""
    if not os.path.exists('results/metrics.csv'):
        print("  Skipping R2 chart (run evaluate_all.py first)")
        return
    
    df = pd.read_csv('results/metrics.csv')
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(df['Model'], df['R2'], 
                  color=[COLORS.get(m, '#999') for m in df['Model']],
                  edgecolor='white', linewidth=1.5)
    
    for bar, val in zip(bars, df['R2']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    ax.set_ylabel('R² Score')
    ax.set_title('Model Accuracy Comparison (R² Score)\nWeather Temperature Prediction', fontsize=14, fontweight='bold')
    ax.set_ylim(min(0, df['R2'].min() - 0.1), 1.1)
    ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Target (0.5)')
    ax.legend()
    
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig('results/r2_comparison.png', dpi=150)
    print("  Saved results/r2_comparison.png")
    plt.close()


def plot_full_metrics():
    """Plot 2: Grouped Bar Chart of all metrics."""
    if not os.path.exists('results/metrics.csv'):
        print("  Skipping metrics chart (run evaluate_all.py first)")
        return
    
    df = pd.read_csv('results/metrics.csv')
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    metrics = ['R2', 'MAE', 'RMSE']
    titles = ['R² Score (Higher is Better)', 'MAE (Lower is Better)', 'RMSE (Lower is Better)']
    
    for ax, metric, title in zip(axes, metrics, titles):
        bars = ax.bar(df['Model'], df[metric],
                      color=[COLORS.get(m, '#999') for m in df['Model']],
                      edgecolor='white', linewidth=1.5)
        for bar, val in zip(bars, df[metric]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f'{val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.tick_params(axis='x', rotation=20)
    
    plt.suptitle('Comprehensive Model Metrics — Weather Prediction', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('results/metrics_comparison.png', dpi=150, bbox_inches='tight')
    print("  Saved results/metrics_comparison.png")
    plt.close()


def plot_scatter_grid():
    """Plot 3: Actual vs Predicted scatter (1x3 grid)."""
    predictions = _get_predictions(sample_size=200)
    y_actual = predictions['Actual']
    
    available_models = [m for m in MODEL_ORDER if m in predictions]
    if len(available_models) == 0:
        print("  No models available for scatter plot.")
        return
    
    n = len(available_models)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]
    
    for idx, model_name in enumerate(available_models):
        ax = axes[idx]
        y_pred = predictions[model_name]
        color = COLORS.get(model_name, '#999')
        
        ax.scatter(y_actual, y_pred, alpha=0.5, color=color, s=30)
        
        # Perfect prediction line
        lims = [min(y_actual.min(), y_pred.min()), max(y_actual.max(), y_pred.max())]
        ax.plot(lims, lims, 'r--', alpha=0.7, label='Perfect Prediction')
        
        from sklearn.metrics import r2_score as r2s
        r2 = r2s(y_actual, y_pred)
        ax.set_title(f'{model_name}\n(R²={r2:.4f})', fontsize=11, fontweight='bold')
        ax.set_xlabel('Actual Temperature (°C)')
        ax.set_ylabel('Predicted Temperature (°C)')
        ax.legend(fontsize=9)
    
    plt.suptitle('Actual vs Predicted Temperature', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/prediction_scatter.png', dpi=150)
    print("  Saved results/prediction_scatter.png")
    plt.close()


def plot_temperature_distribution():
    """Plot 4: Temperature Distribution and Monthly Variation."""
    df = load_data()
    df_raw = pd.read_csv('data/weather_prediction_dataset.csv')
    df_clean = clean_data(df.copy())
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    axes[0].hist(df_clean[TARGET_COLUMN], bins=50, color='#2196F3', edgecolor='white', alpha=0.8)
    axes[0].set_title('Distribution of Basel Mean Temperature', fontweight='bold')
    axes[0].set_xlabel('Temperature (°C)')
    axes[0].set_ylabel('Frequency')
    
    # Monthly average temperature
    if 'MONTH' in df_raw.columns:
        monthly = df_raw.groupby('MONTH')['BASEL_temp_mean'].mean()
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                       'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        axes[1].bar(month_names, monthly.values, color='#4CAF50', edgecolor='white', alpha=0.8)
        axes[1].set_title('Average Basel Temperature by Month', fontweight='bold')
        axes[1].set_xlabel('Month')
        axes[1].set_ylabel('Mean Temperature (°C)')
    
    plt.tight_layout()
    plt.savefig('results/data_distribution.png', dpi=150)
    print("  Saved results/data_distribution.png")
    plt.close()


def plot_feature_importance():
    """Plot 5: Feature Importance from Classical Model."""
    if not os.path.exists('models/classical_model.pkl'):
        print("  Skipping feature importance (train classical model first)")
        return
    
    model = joblib.load('models/classical_model.pkl')
    regressor = model.named_steps['regressor']
    preprocessor = model.named_steps['preprocessor']
    
    # Get feature names
    df = load_data()
    df = clean_data(df)
    feature_names = [c for c in df.columns if c != TARGET_COLUMN]
    
    importances = regressor.feature_importances_
    feat_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    feat_df = feat_df.sort_values('Importance', ascending=True).tail(10)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(feat_df['Feature'], feat_df['Importance'], color='#4CAF50', edgecolor='white')
    ax.set_title('Top 10 Feature Importance (Classical Model)\nFor Basel Temperature Prediction', fontweight='bold')
    ax.set_xlabel('Importance Score')
    
    plt.tight_layout()
    plt.savefig('results/feature_importance.png', dpi=150)
    print("  Saved results/feature_importance.png")
    plt.close()


if __name__ == "__main__":
    print("=" * 60)
    print("  GENERATING RESEARCH VISUALIZATIONS")
    print("=" * 60)
    
    os.makedirs('results', exist_ok=True)
    
    print("\n[1/5] R² Score Comparison...")
    plot_r2_comparison()
    
    print("\n[2/5] Full Metrics Comparison...")
    plot_full_metrics()
    
    print("\n[3/5] Actual vs Predicted Scatter...")
    plot_scatter_grid()
    
    print("\n[4/5] Temperature Distribution...")
    plot_temperature_distribution()
    
    print("\n[5/5] Feature Importance...")
    plot_feature_importance()
    
    print("\n✅ All visualizations saved to results/")
