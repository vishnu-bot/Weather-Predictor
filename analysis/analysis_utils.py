"""
Shared utilities for loading models, data, and generating predictions.
Used by all analysis sub-scripts.
"""
import torch
import pandas as pd
import numpy as np
import joblib
import os
import sys
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SRC = os.path.join(ROOT, 'src')
sys.path.insert(0, SRC)

from data_loader import load_data, clean_data, TARGET_COLUMN
from preprocessing import get_preprocessor
from quantum.quantum_model import PureQuantumModel, HybridQNN

PLOT_DIR = os.path.join(os.path.dirname(__file__), 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)

COLORS = {
    'Classical (Full)': '#2196F3',
    'Pure Quantum (PCA)': '#FF9800',
    'Hybrid Quantum (Residual)': '#4CAF50',
}
MODEL_NAMES = list(COLORS.keys())

sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['font.family'] = 'sans-serif'


def load_full_data(n_samples=500):
    """Load and clean data, subsample to n_samples rows."""
    os.chdir(ROOT)
    df = load_data()
    df = clean_data(df)
    if len(df) > n_samples:
        df = df.sample(n=n_samples, random_state=42)
    X = df.drop(TARGET_COLUMN, axis=1)
    y = df[TARGET_COLUMN].values
    return X, y, df


def get_classical_predictions(X_test_raw):
    """Get predictions from classical model on raw features."""
    model = joblib.load(os.path.join(ROOT, 'models/classical_model.pkl'))
    return model.predict(X_test_raw)


def get_quantum_predictions(X_test_raw, preprocessor_fit_X):
    """Get predictions from pure quantum model."""
    preprocessor_q = joblib.load(os.path.join(ROOT, 'models/preprocessor.pkl'))
    pca = joblib.load(os.path.join(ROOT, 'models/pca.pkl'))
    feat_sc = joblib.load(os.path.join(ROOT, 'models/scaler_pca.pkl'))
    y_sc = joblib.load(os.path.join(ROOT, 'models/scaler_y_pure.pkl'))

    X_proc = preprocessor_q.transform(X_test_raw)
    X_red = pca.transform(X_proc)
    X_sc = feat_sc.transform(X_red)
    X_t = torch.tensor(X_sc, dtype=torch.float32)

    model = PureQuantumModel(n_qubits=8, n_layers=3)
    model.load_state_dict(torch.load(os.path.join(ROOT, 'models/quantum_pure_model.pth'), weights_only=True))
    model.eval()
    with torch.no_grad():
        pred = model(X_t).numpy()
    return y_sc.inverse_transform(pred).flatten()


def get_hybrid_predictions(X_test_raw, preprocessor_fit_X=None):
    """Get predictions from hybrid quantum model."""
    indices = joblib.load(os.path.join(ROOT, 'models/feature_indices.pkl'))
    feat_sc = joblib.load(os.path.join(ROOT, 'models/scaler_quantum.pkl'))
    y_sc = joblib.load(os.path.join(ROOT, 'models/scaler_y.pkl'))

    pp = get_preprocessor()
    if preprocessor_fit_X is not None:
        pp.fit(preprocessor_fit_X)
    else:
        pp.fit(X_test_raw)
    X_proc = pp.transform(X_test_raw)
    X_sel = X_proc[:, indices]
    X_sc = feat_sc.transform(X_sel)
    X_t = torch.tensor(X_sc, dtype=torch.float32)

    model = HybridQNN(n_qubits=len(indices), n_layers=3)
    model.load_state_dict(torch.load(os.path.join(ROOT, 'models/quantum_model_improved.pth'), weights_only=True))
    model.eval()
    with torch.no_grad():
        pred = model(X_t).numpy()
    return y_sc.inverse_transform(pred).flatten()


def get_all_predictions(X, y, test_size=0.2):
    """Split data and get predictions from all 3 models."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    preds = {}
    preds['Classical (Full)'] = get_classical_predictions(X_test)
    preds['Pure Quantum (PCA)'] = get_quantum_predictions(X_test, X)
    preds['Hybrid Quantum (Residual)'] = get_hybrid_predictions(X_test, X)
    return X_train, X_test, y_train, y_test, preds


def compute_metrics(y_true, y_pred):
    """Compute all regression metrics."""
    return {
        'R2': r2_score(y_true, y_pred),
        'MAE': mean_absolute_error(y_true, y_pred),
        'MSE': mean_squared_error(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'Mean_Error': np.mean(y_pred - y_true),
        'Std_Error': np.std(y_pred - y_true),
        'Max_Error': np.max(np.abs(y_pred - y_true)),
        'Median_AE': np.median(np.abs(y_pred - y_true)),
    }


def savefig(fig, name):
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")
