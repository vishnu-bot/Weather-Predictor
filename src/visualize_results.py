"""
Research-Quality Visualizations for LSTM/QLSTM Weather Forecasting.

Generates the following plots in results/:
  1. R² Score Comparison            (Bar Chart)
  2. Comprehensive Metrics          (Grouped: R², MAE, RMSE)
  3. Actual vs Predicted Scatter    (1×3 Grid with regression line)
  4. Time-Series Forecast Overlay   (Last 120 days: actual vs predictions)
  5. Model Performance Radar Chart  (Spider plot)

Run from project root:
    python src/visualize_results.py
"""
import matplotlib
matplotlib.use('Agg')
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
from classical.classical_model import ClassicalLSTM
from quantum.quantum_model import PureQLSTMModel, HybridQLSTMModel, build_sequences

# ── Global Style ──────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.2)
plt.rcParams.update({
    'figure.facecolor': '#FAFAFA',
    'axes.facecolor':   '#FAFAFA',
    'font.family':      'DejaVu Sans',
})

PALETTE = {
    'Classical (LSTM)':       '#2196F3',
    'Pure QLSTM':             '#FF9800',
    'Hybrid QLSTM-Classical': '#4CAF50',
}
MODEL_ORDER = list(PALETTE.keys())
LOOKBACK = 30


# ── Shared Prediction Helper ──────────────────────────────────────────────────

def _get_all_predictions():
    df = load_data()
    df = clean_data(df)
    df = df.sort_index()

    X_all = df.drop(TARGET_COLUMN, axis=1)
    y_all = df[TARGET_COLUMN].values

    preds = {}

    # 1. Classical LSTM
    if os.path.exists('models/classical_model.pth'):
        try:
            preprocessor = joblib.load('models/preprocessor.pkl')
            feat_scaler  = joblib.load('models/scaler_classical.pkl')
            y_scaler     = joblib.load('models/scaler_y_classical.pkl')

            X_proc = preprocessor.transform(X_all)
            X_sc   = feat_scaler.transform(X_proc)
            y_sc   = y_scaler.transform(y_all.reshape(-1, 1)).reshape(-1)

            X_seq, y_seq = build_sequences(X_sc, y_sc, LOOKBACK)
            split        = int(len(X_seq) * 0.8)
            X_te = torch.tensor(X_seq[split:], dtype=torch.float32)

            model = ClassicalLSTM(input_size=X_proc.shape[1], hidden_size=64, num_layers=2)
            model.load_state_dict(torch.load('models/classical_model.pth', weights_only=True))
            model.eval()
            with torch.no_grad():
                pred_sc = model(X_te).numpy()

            preds['Classical (LSTM)'] = y_scaler.inverse_transform(pred_sc).flatten()
            preds['Actual'] = y_scaler.inverse_transform(y_seq[split:].reshape(-1, 1)).flatten()
        except Exception as e:
             print(f"  [WARN] Could not load Classical LSTM: {e}")

    # 2. Pure QLSTM
    if os.path.exists('models/quantum_pure_model.pth'):
        try:
            preprocessor = joblib.load('models/preprocessor.pkl')
            feat_scaler  = joblib.load('models/scaler_pca.pkl')
            y_scaler     = joblib.load('models/scaler_y_pure.pkl')

            X_proc = preprocessor.transform(X_all)
            X_sc   = feat_scaler.transform(X_proc)
            y_sc   = y_scaler.transform(y_all.reshape(-1, 1)).reshape(-1)

            X_seq, y_seq = build_sequences(X_sc, y_sc, LOOKBACK)
            split_s      = int(len(X_seq) * 0.8)
            X_te = torch.tensor(X_seq[split_s:], dtype=torch.float32)

            model = PureQLSTMModel(input_size=X_proc.shape[1], n_qubits=4)
            model.load_state_dict(torch.load('models/quantum_pure_model.pth', weights_only=True))
            model.eval()
            with torch.no_grad():
                pred_sc = model(X_te).numpy()

            preds['Pure QLSTM'] = y_scaler.inverse_transform(pred_sc).flatten()
        except Exception as e:
            print(f"  [WARN] Could not load Pure QLSTM: {e}")

    # 3. Hybrid QLSTM
    if os.path.exists('models/quantum_model_improved.pth'):
        try:
            preprocessor = joblib.load('models/preprocessor.pkl')
            indices      = joblib.load('models/feature_indices.pkl')
            feat_scaler  = joblib.load('models/scaler_quantum.pkl')
            y_scaler     = joblib.load('models/scaler_y.pkl')

            X_proc = preprocessor.transform(X_all)
            X_sel  = X_proc[:, indices]
            X_sc   = feat_scaler.transform(X_sel)
            y_sc   = y_scaler.transform(y_all.reshape(-1, 1)).reshape(-1)

            X_seq2, y_seq2 = build_sequences(X_sc, y_sc, LOOKBACK)
            split_s2       = int(len(X_seq2) * 0.8)
            X_te2 = torch.tensor(X_seq2[split_s2:], dtype=torch.float32)

            model2 = HybridQLSTMModel(input_size=X_sel.shape[1], n_qubits=4)
            model2.load_state_dict(torch.load('models/quantum_model_improved.pth', weights_only=True))
            model2.eval()
            with torch.no_grad():
                pred_sc2 = model2(X_te2).numpy()

            preds['Hybrid QLSTM-Classical'] = y_scaler.inverse_transform(pred_sc2).flatten()
        except Exception as e:
            print(f"  [WARN] Could not load Hybrid QLSTM: {e}")

    return preds


def plot_r2_comparison():
    if not os.path.exists('results/metrics.csv'): return
    df = pd.read_csv('results/metrics.csv')
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = [PALETTE.get(m, '#999') for m in df['Model']]
    bars   = ax.bar(df['Model'], df['R2'], color=colors, edgecolor='white', width=0.55)

    for bar, val in zip(bars, df['R2']):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                f'{val:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=13)

    ax.set_ylabel('R² Score', fontsize=13)
    ax.set_title('Model Accuracy Comparison — R² Score (Time-Series)', fontsize=14, fontweight='bold', pad=12)
    ax.set_ylim(min(df['R2'].min() - 0.2, 0), 1.05)
    plt.xticks(rotation=10, ha='right', fontsize=11)
    plt.tight_layout()
    plt.savefig('results/r2_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_full_metrics():
    if not os.path.exists('results/metrics.csv'): return
    df = pd.read_csv('results/metrics.csv')
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    metrics = ['R2', 'MAE', 'RMSE']
    titles  = ['R² Score (↑ Higher is Better)', 'MAE in °C (↓ Lower is Better)', 'RMSE in °C (↓ Lower is Better)']

    for ax, metric, title in zip(axes, metrics, titles):
        colors = [PALETTE.get(m, '#999') for m in df['Model']]
        bars   = ax.bar(df['Model'], df[metric], color=colors, width=0.5)
        for bar, val in zip(bars, df[metric]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(df[metric]) * 0.015,
                    f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.tick_params(axis='x', rotation=15)
        if metric == 'R2':
             ax.set_ylim(min(df['R2'].min() - 0.2, 0), 1.05)

    plt.suptitle('Comprehensive Model Metrics', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('results/metrics_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_scatter_grid(preds):
    models_to_plot = [m for m in MODEL_ORDER if m in preds]
    if not models_to_plot or 'Actual' not in preds: return

    y_act = preds['Actual']
    n   = len(models_to_plot)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), sharey=True)
    if n == 1: axes = [axes]

    for ax, mname in zip(axes, models_to_plot):
        y_pred = preds[mname]
        minlen = min(len(y_act), len(y_pred))
        ya = y_act[:minlen]
        yp = y_pred[:minlen]

        color = PALETTE.get(mname, '#999')
        ax.scatter(ya, yp, alpha=0.4, color=color, s=22)

        lo = min(ya.min(), yp.min()) - 2
        hi = max(ya.max(), yp.max()) + 2
        ax.plot([lo, hi], [lo, hi], 'k--', linewidth=1.2)

        from sklearn.metrics import r2_score as r2s
        r2 = r2s(ya, yp)
        ax.set_title(f'{mname}\nR²={r2:.4f}', fontsize=11, fontweight='bold')
        ax.set_xlabel('Actual (°C)')
        if ax == axes[0]: ax.set_ylabel('Predicted (°C)')

    plt.tight_layout()
    plt.savefig('results/prediction_scatter.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_forecast_overlay(preds, n_days=120):
    if 'Actual' not in preds: return
    actual = preds['Actual']

    fig, ax = plt.subplots(figsize=(16, 5))
    x = np.arange(min(n_days, len(actual)))

    ax.plot(x, actual[-n_days:][:len(x)], color='#263238', linewidth=1.8, label='Actual', zorder=5)

    for mname in MODEL_ORDER:
        if mname not in preds: continue
        y = preds[mname]
        y_aligned = y[-n_days:][:len(x)]
        ax.plot(x, y_aligned, linewidth=1.3, alpha=0.8, color=PALETTE[mname], linestyle='--', label=mname)

    ax.set_title(f'Weather Forecast — Last {n_days} Test Days', fontsize=13, fontweight='bold')
    ax.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig('results/forecast_overlay.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_radar_chart():
    if not os.path.exists('results/metrics.csv'): return
    df = pd.read_csv('results/metrics.csv')

    r2_norm   = (df['R2']   - df['R2'].min())   / (df['R2'].max()   - df['R2'].min()   + 1e-9)
    mae_norm  = 1 - (df['MAE']  - df['MAE'].min())  / (df['MAE'].max()  - df['MAE'].min()  + 1e-9)
    rmse_norm = 1 - (df['RMSE'] - df['RMSE'].min()) / (df['RMSE'].max() - df['RMSE'].min() + 1e-9)
    speed = np.array([1.0, 0.1, 0.1])[:len(df)]  # QLSTM is significantly slower natively

    categories = ['R² Score', 'MAE (inv)', 'RMSE (inv)', 'Training Speed']
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for i, row in df.iterrows():
        model = row['Model']
        values = [max(r2_norm[i], 0.1), max(mae_norm[i], 0.1), max(rmse_norm[i], 0.1), speed[i]]
        values += values[:1]
        color = PALETTE.get(model, '#999')
        ax.plot(angles, values, linewidth=2, color=color, label=model)
        ax.fill(angles, values, alpha=0.12, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 1.1)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.15))
    plt.tight_layout()
    plt.savefig('results/radar_chart.png', dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    print("=" * 60)
    print("  GENERATING LSTM/QLSTM VISUALIZATIONS")
    print("=" * 60)

    os.makedirs('results', exist_ok=True)

    plot_r2_comparison()
    plot_full_metrics()
    preds = _get_all_predictions()
    plot_scatter_grid(preds)
    plot_forecast_overlay(preds, n_days=120)
    plot_radar_chart()

    print("✅ Visualisations completed!")
