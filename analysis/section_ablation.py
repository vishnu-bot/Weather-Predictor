"""
Section 7: Ablation Studies
Section 8: Scalability Analysis
Section 9: Robustness Testing
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import joblib, os, sys, time

from analysis_utils import (
    ROOT, load_full_data, compute_metrics, COLORS, MODEL_NAMES, PLOT_DIR, savefig,
    get_all_predictions
)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from quantum.quantum_model import PureQuantumModel, HybridQNN
from data_loader import load_data, clean_data, TARGET_COLUMN
from preprocessing import get_preprocessor
from classical.classical_model import build_model


def _train_quantum_quick(X_train, y_train, X_test, y_test, n_qubits, n_layers, model_type='pure', epochs=40):
    """Quick train a quantum model and return metrics."""
    pp = get_preprocessor()
    X_proc = pp.fit_transform(X_train)

    if model_type == 'pure':
        pca = PCA(n_components=n_qubits)
        X_rd = pca.fit_transform(X_proc)
    else:
        classical_model = joblib.load(os.path.join(ROOT, 'models/classical_model.pkl'))
        idx = np.argsort(classical_model.named_steps['regressor'].feature_importances_)[::-1][:n_qubits].tolist()
        X_rd = X_proc[:, idx]

    fs = MinMaxScaler(feature_range=(-np.pi, np.pi))
    X_sc = fs.fit_transform(X_rd)
    ys = StandardScaler()
    y_sc = ys.fit_transform(y_train.reshape(-1, 1))

    X_test_proc = pp.transform(X_test)
    if model_type == 'pure':
        X_test_rd = pca.transform(X_test_proc)
    else:
        X_test_rd = X_test_proc[:, idx]
    X_test_sc = fs.transform(X_test_rd)

    torch.manual_seed(42)
    if model_type == 'pure':
        model = PureQuantumModel(n_qubits=n_qubits, n_layers=n_layers)
    else:
        model = HybridQNN(n_qubits=n_qubits, n_layers=n_layers)

    opt = optim.Adam(model.parameters(), lr=0.01)
    crit = nn.MSELoss()
    X_tr_t = torch.tensor(X_sc, dtype=torch.float32)
    y_tr_t = torch.tensor(y_sc, dtype=torch.float32)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = crit(model(X_tr_t), y_tr_t)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(X_test_sc, dtype=torch.float32)).numpy()
    pred = ys.inverse_transform(pred).flatten()
    return compute_metrics(y_test, pred)


def run_ablation():
    print("\n" + "="*60)
    print("  SECTION 7: ABLATION STUDIES")
    print("="*60)

    X, y, df = load_full_data(500)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # --- Ablation 1: Vary number of qubits ---
    print("\n  Ablation 1: Varying number of qubits (2, 4, 6, 8)...")
    qubit_results = {'Pure Quantum': [], 'Hybrid': []}
    qubit_counts = [2, 4, 6, 8]

    for nq in qubit_counts:
        print(f"    Qubits={nq}...")
        m_pure = _train_quantum_quick(X_train, y_train, X_test, y_test, nq, 3, 'pure', 30)
        m_hybrid = _train_quantum_quick(X_train, y_train, X_test, y_test, nq, 3, 'hybrid', 30)
        qubit_results['Pure Quantum'].append(m_pure['R2'])
        qubit_results['Hybrid'].append(m_hybrid['R2'])
        print(f"      Pure R²={m_pure['R2']:.4f}, Hybrid R²={m_hybrid['R2']:.4f}")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(qubit_counts, qubit_results['Pure Quantum'], 'o-', color=COLORS['Pure Quantum (PCA)'],
            linewidth=2, markersize=8, label='Pure Quantum')
    ax.plot(qubit_counts, qubit_results['Hybrid'], 's-', color=COLORS['Hybrid Quantum (Residual)'],
            linewidth=2, markersize=8, label='Hybrid')
    ax.set_xlabel('Number of Qubits')
    ax.set_ylabel('R² Score')
    ax.set_title('Ablation: Impact of Qubit Count on Performance', fontweight='bold')
    ax.legend()
    ax.set_xticks(qubit_counts)
    plt.tight_layout()
    savefig(fig, 'ablation_qubits.png')

    # --- Ablation 2: Vary circuit depth ---
    print("\n  Ablation 2: Varying circuit depth (1, 2, 3, 4, 5)...")
    layer_results = {'Pure Quantum': [], 'Hybrid': []}
    layer_counts = [1, 2, 3, 4, 5]

    for nl in layer_counts:
        print(f"    Layers={nl}...")
        m_pure = _train_quantum_quick(X_train, y_train, X_test, y_test, 8, nl, 'pure', 30)
        m_hybrid = _train_quantum_quick(X_train, y_train, X_test, y_test, 8, nl, 'hybrid', 30)
        layer_results['Pure Quantum'].append(m_pure['R2'])
        layer_results['Hybrid'].append(m_hybrid['R2'])
        print(f"      Pure R²={m_pure['R2']:.4f}, Hybrid R²={m_hybrid['R2']:.4f}")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(layer_counts, layer_results['Pure Quantum'], 'o-', color=COLORS['Pure Quantum (PCA)'],
            linewidth=2, markersize=8, label='Pure Quantum')
    ax.plot(layer_counts, layer_results['Hybrid'], 's-', color=COLORS['Hybrid Quantum (Residual)'],
            linewidth=2, markersize=8, label='Hybrid')
    ax.set_xlabel('Number of Circuit Layers')
    ax.set_ylabel('R² Score')
    ax.set_title('Ablation: Impact of Circuit Depth on Performance', fontweight='bold')
    ax.legend()
    ax.set_xticks(layer_counts)
    plt.tight_layout()
    savefig(fig, 'ablation_layers.png')

    # --- Ablation 3: Remove quantum component from hybrid ---
    print("\n  Ablation 3: Quantum component removal from hybrid...")
    # Train a purely classical NN with same architecture as hybrid post-processing
    torch.manual_seed(42)
    pp = get_preprocessor()
    X_proc = pp.fit_transform(X_train)
    classical_model = joblib.load(os.path.join(ROOT, 'models/classical_model.pkl'))
    idx = np.argsort(classical_model.named_steps['regressor'].feature_importances_)[::-1][:8].tolist()
    X_sel = X_proc[:, idx]
    fs = MinMaxScaler(feature_range=(-np.pi, np.pi))
    X_sc = fs.fit_transform(X_sel)
    ys = StandardScaler()
    y_sc = ys.fit_transform(y_train.reshape(-1, 1))

    X_test_proc = pp.transform(X_test)
    X_test_sel = X_test_proc[:, idx]
    X_test_sc = fs.transform(X_test_sel)

    # Classical-only NN (same architecture, no quantum)
    class ClassicalOnlyNN(nn.Module):
        def __init__(self, n_features):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_features, 32), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)
            )
        def forward(self, x):
            return self.net(x)

    model_nn = ClassicalOnlyNN(8)
    opt_nn = optim.Adam(model_nn.parameters(), lr=0.01)
    crit = nn.MSELoss()
    X_tr_t = torch.tensor(X_sc, dtype=torch.float32)
    y_tr_t = torch.tensor(y_sc, dtype=torch.float32)

    model_nn.train()
    for _ in range(40):
        opt_nn.zero_grad()
        loss = crit(model_nn(X_tr_t), y_tr_t)
        loss.backward()
        opt_nn.step()

    model_nn.eval()
    with torch.no_grad():
        pred_nn = model_nn(torch.tensor(X_test_sc, dtype=torch.float32)).numpy()
    pred_nn = ys.inverse_transform(pred_nn).flatten()
    m_nn = compute_metrics(y_test, pred_nn)

    m_hybrid_full = _train_quantum_quick(X_train, y_train, X_test, y_test, 8, 3, 'hybrid', 40)

    print(f"    Classical NN only: R²={m_nn['R2']:.4f}")
    print(f"    Full Hybrid (with quantum): R²={m_hybrid_full['R2']:.4f}")
    print(f"    Quantum component contribution: {m_hybrid_full['R2'] - m_nn['R2']:.4f} R² points")

    # Save ablation data
    ablation_df = pd.DataFrame({
        'Qubits': qubit_counts,
        'Pure_Quantum_R2': qubit_results['Pure Quantum'],
        'Hybrid_R2': qubit_results['Hybrid'],
    })
    ablation_df.to_csv(f'{PLOT_DIR}/ablation_qubits.csv', index=False)

    layer_df = pd.DataFrame({
        'Layers': layer_counts,
        'Pure_Quantum_R2': layer_results['Pure Quantum'],
        'Hybrid_R2': layer_results['Hybrid'],
    })
    layer_df.to_csv(f'{PLOT_DIR}/ablation_layers.csv', index=False)


def run_scalability():
    print("\n" + "="*60)
    print("  SECTION 8: SCALABILITY ANALYSIS")
    print("="*60)

    os.chdir(ROOT)
    df_full = load_data()
    df_full = clean_data(df_full)
    dataset_sizes = [50, 100, 200, 300, 400, 500]
    scalability = {name: {'r2': [], 'time': []} for name in MODEL_NAMES}

    for n in dataset_sizes:
        print(f"\n  Dataset size: {n}...")
        df_sub = df_full.sample(n=n, random_state=42)
        X = df_sub.drop(TARGET_COLUMN, axis=1)
        y = df_sub[TARGET_COLUMN].values
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Classical
        t0 = time.time()
        pp = get_preprocessor()
        model = build_model(pp)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        t1 = time.time()
        scalability['Classical (Full)']['r2'].append(compute_metrics(y_test, y_pred)['R2'])
        scalability['Classical (Full)']['time'].append(t1 - t0)
        print(f"    Classical: R²={scalability['Classical (Full)']['r2'][-1]:.4f}, time={t1-t0:.2f}s")

        # Pure Quantum
        t0 = time.time()
        m = _train_quantum_quick(X_train, y_train, X_test, y_test, 8, 3, 'pure', 25)
        t1 = time.time()
        scalability['Pure Quantum (PCA)']['r2'].append(m['R2'])
        scalability['Pure Quantum (PCA)']['time'].append(t1 - t0)
        print(f"    Pure Quantum: R²={m['R2']:.4f}, time={t1-t0:.2f}s")

        # Hybrid
        t0 = time.time()
        m = _train_quantum_quick(X_train, y_train, X_test, y_test, 8, 3, 'hybrid', 25)
        t1 = time.time()
        scalability['Hybrid Quantum (Residual)']['r2'].append(m['R2'])
        scalability['Hybrid Quantum (Residual)']['time'].append(t1 - t0)
        print(f"    Hybrid: R²={m['R2']:.4f}, time={t1-t0:.2f}s")

    # --- Plot: R² vs dataset size ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name in MODEL_NAMES:
        axes[0].plot(dataset_sizes, scalability[name]['r2'], 'o-', color=COLORS[name],
                     linewidth=2, markersize=7, label=name)
        axes[1].plot(dataset_sizes, scalability[name]['time'], 'o-', color=COLORS[name],
                     linewidth=2, markersize=7, label=name)
    axes[0].set_xlabel('Dataset Size')
    axes[0].set_ylabel('R² Score')
    axes[0].set_title('R² vs Dataset Size', fontweight='bold')
    axes[0].legend(fontsize=9)
    axes[1].set_xlabel('Dataset Size')
    axes[1].set_ylabel('Training Time (s)')
    axes[1].set_title('Training Time vs Dataset Size', fontweight='bold')
    axes[1].legend(fontsize=9)
    fig.suptitle('Scalability Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    savefig(fig, 'scalability.png')

    # Save scalability data
    for name in MODEL_NAMES:
        pd.DataFrame({
            'Dataset_Size': dataset_sizes,
            'R2': scalability[name]['r2'],
            'Training_Time_s': scalability[name]['time'],
        }).to_csv(f'{PLOT_DIR}/scalability_{name.replace(" ", "_").replace("(", "").replace(")", "")}.csv', index=False)


def run_robustness():
    print("\n" + "="*60)
    print("  SECTION 9: ROBUSTNESS TESTING")
    print("="*60)

    X, y, df = load_full_data(500)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # --- Noise injection ---
    print("\n  Noise injection test...")
    noise_levels = [0.0, 0.01, 0.05, 0.1, 0.2]
    noise_results = {name: [] for name in MODEL_NAMES}

    # Get baseline preprocessed test data
    model_c = joblib.load(os.path.join(ROOT, 'models/classical_model.pkl'))
    preprocessor_q = joblib.load(os.path.join(ROOT, 'models/preprocessor.pkl'))
    pca = joblib.load(os.path.join(ROOT, 'models/pca.pkl'))
    feat_sc_q = joblib.load(os.path.join(ROOT, 'models/scaler_pca.pkl'))
    y_sc_q = joblib.load(os.path.join(ROOT, 'models/scaler_y_pure.pkl'))
    indices = joblib.load(os.path.join(ROOT, 'models/feature_indices.pkl'))
    feat_sc_h = joblib.load(os.path.join(ROOT, 'models/scaler_quantum.pkl'))
    y_sc_h = joblib.load(os.path.join(ROOT, 'models/scaler_y.pkl'))

    model_pq = PureQuantumModel(n_qubits=8, n_layers=3)
    model_pq.load_state_dict(torch.load(os.path.join(ROOT, 'models/quantum_pure_model.pth'), weights_only=True))
    model_pq.eval()

    model_hy = HybridQNN(n_qubits=len(indices), n_layers=3)
    model_hy.load_state_dict(torch.load(os.path.join(ROOT, 'models/quantum_model_improved.pth'), weights_only=True))
    model_hy.eval()

    pp_h = get_preprocessor()
    pp_h.fit(X)

    for sigma in noise_levels:
        print(f"    σ = {sigma}...")
        if sigma == 0:
            X_noisy = X_test.copy()
        else:
            np.random.seed(42)
            noise = np.random.normal(0, sigma, X_test.shape)
            X_noisy = X_test + noise * X_test.std().values

        # Classical
        pred_c = model_c.predict(X_noisy)
        noise_results['Classical (Full)'].append(compute_metrics(y_test, pred_c)['R2'])

        # Pure Quantum
        X_proc = preprocessor_q.transform(X_noisy)
        X_red = pca.transform(X_proc)
        X_sc = feat_sc_q.transform(X_red)
        with torch.no_grad():
            pred_q = model_pq(torch.tensor(X_sc, dtype=torch.float32)).numpy()
        pred_q = y_sc_q.inverse_transform(pred_q).flatten()
        noise_results['Pure Quantum (PCA)'].append(compute_metrics(y_test, pred_q)['R2'])

        # Hybrid
        X_proc_h = pp_h.transform(X_noisy)
        X_sel_h = X_proc_h[:, indices]
        X_sc_h = feat_sc_h.transform(X_sel_h)
        with torch.no_grad():
            pred_h = model_hy(torch.tensor(X_sc_h, dtype=torch.float32)).numpy()
        pred_h = y_sc_h.inverse_transform(pred_h).flatten()
        noise_results['Hybrid Quantum (Residual)'].append(compute_metrics(y_test, pred_h)['R2'])

    # --- Plot: Noise robustness ---
    fig, ax = plt.subplots(figsize=(10, 6))
    for name in MODEL_NAMES:
        ax.plot(noise_levels, noise_results[name], 'o-', color=COLORS[name],
                linewidth=2, markersize=8, label=name)
    ax.set_xlabel('Noise Level (σ as fraction of feature std)')
    ax.set_ylabel('R² Score')
    ax.set_title('Robustness to Input Noise', fontweight='bold')
    ax.legend()
    plt.tight_layout()
    savefig(fig, 'robustness_noise.png')

    # --- Missing data handling ---
    print("\n  Missing data test...")
    missing_rates = [0.0, 0.05, 0.1, 0.2]
    missing_results = {name: [] for name in MODEL_NAMES}

    for rate in missing_rates:
        print(f"    Missing rate: {rate*100:.0f}%...")
        X_missing = X_test.copy()
        if rate > 0:
            np.random.seed(42)
            mask = np.random.random(X_missing.shape) < rate
            X_missing = X_missing.mask(pd.DataFrame(mask, index=X_missing.index, columns=X_missing.columns))
            X_missing = X_missing.fillna(X_missing.mean())

        pred_c = model_c.predict(X_missing)
        missing_results['Classical (Full)'].append(compute_metrics(y_test, pred_c)['R2'])

        X_proc = preprocessor_q.transform(X_missing)
        X_red = pca.transform(X_proc)
        X_sc = feat_sc_q.transform(X_red)
        with torch.no_grad():
            pred_q = model_pq(torch.tensor(X_sc, dtype=torch.float32)).numpy()
        missing_results['Pure Quantum (PCA)'].append(compute_metrics(y_test, y_sc_q.inverse_transform(pred_q).flatten())['R2'])

        X_proc_h = pp_h.transform(X_missing)
        X_sel_h = X_proc_h[:, indices]
        X_sc_h = feat_sc_h.transform(X_sel_h)
        with torch.no_grad():
            pred_h = model_hy(torch.tensor(X_sc_h, dtype=torch.float32)).numpy()
        missing_results['Hybrid Quantum (Residual)'].append(compute_metrics(y_test, y_sc_h.inverse_transform(pred_h).flatten())['R2'])

    fig, ax = plt.subplots(figsize=(10, 6))
    for name in MODEL_NAMES:
        ax.plot([r*100 for r in missing_rates], missing_results[name], 'o-',
                color=COLORS[name], linewidth=2, markersize=8, label=name)
    ax.set_xlabel('Missing Data Rate (%)')
    ax.set_ylabel('R² Score')
    ax.set_title('Robustness to Missing Data', fontweight='bold')
    ax.legend()
    plt.tight_layout()
    savefig(fig, 'robustness_missing.png')

    # Save robustness data
    pd.DataFrame({'Noise_Level': noise_levels, **{m: noise_results[m] for m in MODEL_NAMES}}).to_csv(
        f'{PLOT_DIR}/robustness_noise.csv', index=False)
    pd.DataFrame({'Missing_Rate': missing_rates, **{m: missing_results[m] for m in MODEL_NAMES}}).to_csv(
        f'{PLOT_DIR}/robustness_missing.csv', index=False)


if __name__ == '__main__':
    run_ablation()
    run_scalability()
    run_robustness()
    print("\n✅ Sections 7, 8, 9 complete.")
