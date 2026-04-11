"""
Section 2: Computational Efficiency Analysis
Section 3: Model Behavior Analysis
Section 5: Quantum Advantage Investigation
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import torch
import torch.nn as nn
import torch.optim as optim
import pennylane as qml
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import joblib, os, sys

from analysis_utils import (
    ROOT, load_full_data, get_classical_predictions, get_quantum_predictions,
    get_hybrid_predictions, compute_metrics, COLORS, MODEL_NAMES, PLOT_DIR, savefig,
    get_all_predictions
)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from quantum.quantum_model import PureQuantumModel, HybridQNN
from data_loader import load_data, clean_data, TARGET_COLUMN
from preprocessing import get_preprocessor
from classical.classical_model import build_model


def run_computational_efficiency():
    print("\n" + "="*60)
    print("  SECTION 2: COMPUTATIONAL EFFICIENCY ANALYSIS")
    print("="*60)

    X, y, df = load_full_data(500)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # --- Inference timing ---
    print("\n  Inference Timing (100 samples):")
    timing_results = {}

    # Classical
    model_c = joblib.load(os.path.join(ROOT, 'models/classical_model.pkl'))
    t0 = time.time()
    for _ in range(10):
        model_c.predict(X_test)
    t_classical = (time.time() - t0) / 10
    timing_results['Classical (Full)'] = t_classical
    print(f"    Classical: {t_classical*1000:.2f}ms")

    # Pure Quantum
    preprocessor_q = joblib.load(os.path.join(ROOT, 'models/preprocessor.pkl'))
    pca = joblib.load(os.path.join(ROOT, 'models/pca.pkl'))
    feat_sc = joblib.load(os.path.join(ROOT, 'models/scaler_pca.pkl'))
    X_proc = preprocessor_q.transform(X_test)
    X_red = pca.transform(X_proc)
    X_sc = feat_sc.transform(X_red)
    X_t = torch.tensor(X_sc, dtype=torch.float32)
    model_q = PureQuantumModel(n_qubits=8, n_layers=3)
    model_q.load_state_dict(torch.load(os.path.join(ROOT, 'models/quantum_pure_model.pth'), weights_only=True))
    model_q.eval()
    t0 = time.time()
    for _ in range(5):
        with torch.no_grad():
            model_q(X_t)
    t_quantum = (time.time() - t0) / 5
    timing_results['Pure Quantum (PCA)'] = t_quantum
    print(f"    Pure Quantum: {t_quantum*1000:.2f}ms")

    # Hybrid
    indices = joblib.load(os.path.join(ROOT, 'models/feature_indices.pkl'))
    feat_sc_h = joblib.load(os.path.join(ROOT, 'models/scaler_quantum.pkl'))
    pp = get_preprocessor()
    pp.fit(X)
    X_proc_h = pp.transform(X_test)
    X_sel = X_proc_h[:, indices]
    X_sc_h = feat_sc_h.transform(X_sel)
    X_t_h = torch.tensor(X_sc_h, dtype=torch.float32)
    model_h = HybridQNN(n_qubits=len(indices), n_layers=3)
    model_h.load_state_dict(torch.load(os.path.join(ROOT, 'models/quantum_model_improved.pth'), weights_only=True))
    model_h.eval()
    t0 = time.time()
    for _ in range(5):
        with torch.no_grad():
            model_h(X_t_h)
    t_hybrid = (time.time() - t0) / 5
    timing_results['Hybrid Quantum (Residual)'] = t_hybrid
    print(f"    Hybrid: {t_hybrid*1000:.2f}ms")

    # --- Quantum circuit analysis ---
    print("\n  Quantum Circuit Properties:")
    n_qubits = 8
    n_layers = 3
    dev = qml.device("lightning.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def sample_circuit(inputs, weights):
        qml.templates.AngleEmbedding(inputs, wires=range(n_qubits))
        qml.templates.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    dummy_inputs = np.random.randn(n_qubits)
    dummy_weights = np.random.randn(n_layers, n_qubits, 3)
    sample_circuit(dummy_inputs, dummy_weights)
    specs = qml.specs(sample_circuit)(dummy_inputs, dummy_weights)
    n_gates = specs.get('num_device_wires', n_qubits)
    gate_types = specs.get('gate_types', {})
    num_trainable = specs.get('num_trainable_params', n_layers * n_qubits * 3)

    print(f"    Number of qubits: {n_qubits}")
    print(f"    Number of layers: {n_layers}")
    print(f"    Trainable parameters: {num_trainable}")
    print(f"    Gate specs: {specs.get('resources', 'N/A')}")

    # Model parameter counts
    print("\n  Model Parameter Counts:")
    pp_model = build_model(get_preprocessor())
    pp_model.fit(X_train, y_train)
    n_classical_params = pp_model.named_steps['regressor'].n_estimators * 10  # approximate
    n_pure_q_params = sum(p.numel() for p in model_q.parameters())
    n_hybrid_params = sum(p.numel() for p in model_h.parameters())
    print(f"    Classical (GBR): ~{n_classical_params} (200 trees × ~10 leaves)")
    print(f"    Pure Quantum: {n_pure_q_params}")
    print(f"    Hybrid Quantum: {n_hybrid_params}")

    # --- Plot: Inference time comparison ---
    fig, ax = plt.subplots(figsize=(10, 6))
    models = list(timing_results.keys())
    times_ms = [timing_results[m] * 1000 for m in models]
    bars = ax.bar(models, times_ms, color=[COLORS[m] for m in models], edgecolor='white', linewidth=1.5)
    for bar, val in zip(bars, times_ms):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{val:.1f}ms', ha='center', va='bottom', fontweight='bold', fontsize=12)
    ax.set_ylabel('Inference Time (ms)')
    ax.set_title('Inference Time Comparison (100 test samples)', fontweight='bold')
    ax.tick_params(axis='x', rotation=15)
    plt.tight_layout()
    savefig(fig, 'inference_time.png')

    # --- Plot: Parameter count comparison ---
    fig, ax = plt.subplots(figsize=(10, 6))
    param_counts = [n_classical_params, n_pure_q_params, n_hybrid_params]
    bars = ax.bar(MODEL_NAMES, param_counts, color=[COLORS[m] for m in MODEL_NAMES], edgecolor='white')
    for bar, val in zip(bars, param_counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{val}', ha='center', va='bottom', fontweight='bold', fontsize=11)
    ax.set_ylabel('Number of Parameters')
    ax.set_title('Model Complexity: Parameter Count', fontweight='bold')
    ax.set_yscale('log')
    plt.tight_layout()
    savefig(fig, 'parameter_count.png')

    # Save efficiency table
    eff_df = pd.DataFrame({
        'Model': MODEL_NAMES,
        'Parameters': param_counts,
        'Inference_Time_ms': times_ms,
        'Time_per_sample_ms': [t / len(X_test) for t in times_ms],
    })
    eff_df.to_csv(f'{PLOT_DIR}/efficiency_table.csv', index=False)
    print(f"  Saved efficiency_table.csv")

    return timing_results


def run_model_behavior():
    print("\n" + "="*60)
    print("  SECTION 3: MODEL BEHAVIOR ANALYSIS")
    print("="*60)

    X, y, df = load_full_data(500)

    # --- Multi-run stability analysis (5 seeds) ---
    print("\n  Multi-run stability analysis (5 seeds)...")
    seeds = [42, 123, 456, 789, 1024]
    stability_results = {name: [] for name in MODEL_NAMES}

    for seed in seeds:
        print(f"    Seed {seed}...")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)

        # Classical
        pp = get_preprocessor()
        model_c = build_model(pp)
        model_c.fit(X_train, y_train)
        y_pred_c = model_c.predict(X_test)
        stability_results['Classical (Full)'].append(compute_metrics(y_test, y_pred_c))

        # Pure Quantum - re-train small
        pp2 = get_preprocessor()
        X_proc = pp2.fit_transform(X_train)
        pca = PCA(n_components=8)
        X_red = pca.fit_transform(X_proc)
        fs = MinMaxScaler(feature_range=(-np.pi, np.pi))
        X_sc = fs.fit_transform(X_red)
        ys = StandardScaler()
        y_sc = ys.fit_transform(y_train.reshape(-1,1))

        X_test_proc = pp2.transform(X_test)
        X_test_red = pca.transform(X_test_proc)
        X_test_sc = fs.transform(X_test_red)

        torch.manual_seed(seed)
        model_pq = PureQuantumModel(n_qubits=8, n_layers=3)
        opt = optim.Adam(model_pq.parameters(), lr=0.01)
        crit = nn.MSELoss()
        X_tr_t = torch.tensor(X_sc, dtype=torch.float32)
        y_tr_t = torch.tensor(y_sc, dtype=torch.float32)

        model_pq.train()
        for ep in range(30):  # short training
            opt.zero_grad()
            loss = crit(model_pq(X_tr_t), y_tr_t)
            loss.backward()
            opt.step()

        model_pq.eval()
        with torch.no_grad():
            pred_q = model_pq(torch.tensor(X_test_sc, dtype=torch.float32)).numpy()
        pred_q = ys.inverse_transform(pred_q).flatten()
        stability_results['Pure Quantum (PCA)'].append(compute_metrics(y_test, pred_q))

        # Hybrid - re-train short
        classical_model = joblib.load(os.path.join(ROOT, 'models/classical_model.pkl'))
        regressor = classical_model.named_steps['regressor']
        importances = regressor.feature_importances_
        sorted_idx = np.argsort(importances)[::-1][:8].tolist()

        pp3 = get_preprocessor()
        X_proc3 = pp3.fit_transform(X_train)
        X_sel = X_proc3[:, sorted_idx]
        fs3 = MinMaxScaler(feature_range=(-np.pi, np.pi))
        X_sc3 = fs3.fit_transform(X_sel)
        ys3 = StandardScaler()
        y_sc3 = ys3.fit_transform(y_train.reshape(-1,1))

        X_test_proc3 = pp3.transform(X_test)
        X_test_sel = X_test_proc3[:, sorted_idx]
        X_test_sc3 = fs3.transform(X_test_sel)

        torch.manual_seed(seed)
        model_h = HybridQNN(n_qubits=8, n_layers=3)
        opt_h = optim.Adam(model_h.parameters(), lr=0.01)

        X_tr_t3 = torch.tensor(X_sc3, dtype=torch.float32)
        y_tr_t3 = torch.tensor(y_sc3, dtype=torch.float32)

        model_h.train()
        for ep in range(30):
            opt_h.zero_grad()
            loss = crit(model_h(X_tr_t3), y_tr_t3)
            loss.backward()
            opt_h.step()

        model_h.eval()
        with torch.no_grad():
            pred_h = model_h(torch.tensor(X_test_sc3, dtype=torch.float32)).numpy()
        pred_h = ys3.inverse_transform(pred_h).flatten()
        stability_results['Hybrid Quantum (Residual)'].append(compute_metrics(y_test, pred_h))

    # Print stability summary
    print("\n  Stability Summary (R² across 5 seeds):")
    stab_data = []
    for name in MODEL_NAMES:
        r2s = [m['R2'] for m in stability_results[name]]
        print(f"    {name}: mean={np.mean(r2s):.4f}, std={np.std(r2s):.4f}, range=[{min(r2s):.4f}, {max(r2s):.4f}]")
        stab_data.append({'Model': name, 'R2_mean': np.mean(r2s), 'R2_std': np.std(r2s),
                          'R2_min': min(r2s), 'R2_max': max(r2s)})
    pd.DataFrame(stab_data).to_csv(f'{PLOT_DIR}/stability_results.csv', index=False)

    # --- Plot: Stability box plot ---
    fig, ax = plt.subplots(figsize=(10, 6))
    data = [[m['R2'] for m in stability_results[name]] for name in MODEL_NAMES]
    bp = ax.boxplot(data, labels=MODEL_NAMES, patch_artist=True, showmeans=True,
                    meanprops=dict(marker='D', markerfacecolor='white', markersize=8))
    for patch, color in zip(bp['boxes'], COLORS.values()):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel('R² Score')
    ax.set_title('Model Stability: R² Across 5 Random Seeds', fontweight='bold')
    plt.tight_layout()
    savefig(fig, 'stability_boxplot.png')

    # --- Training loss curve (re-train quantum models with logging) ---
    print("\n  Generating training loss curves (50 epochs)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    loss_curves = {}
    for model_type in ['Pure Quantum (PCA)', 'Hybrid Quantum (Residual)']:
        pp = get_preprocessor()
        X_proc = pp.fit_transform(X_train)

        if model_type == 'Pure Quantum (PCA)':
            pca = PCA(n_components=8)
            X_rd = pca.fit_transform(X_proc)
        else:
            classical_model = joblib.load(os.path.join(ROOT, 'models/classical_model.pkl'))
            idx = np.argsort(classical_model.named_steps['regressor'].feature_importances_)[::-1][:8].tolist()
            X_rd = X_proc[:, idx]

        fs = MinMaxScaler(feature_range=(-np.pi, np.pi))
        X_sc = fs.fit_transform(X_rd)
        ys = StandardScaler()
        y_sc = ys.fit_transform(y_train.reshape(-1,1))

        X_val_proc = pp.transform(X_test)
        if model_type == 'Pure Quantum (PCA)':
            X_val_rd = pca.transform(X_val_proc)
        else:
            X_val_rd = X_val_proc[:, idx]
        X_val_sc = fs.transform(X_val_rd)
        y_val_sc = ys.transform(y_test.reshape(-1,1))

        torch.manual_seed(42)
        if model_type == 'Pure Quantum (PCA)':
            model = PureQuantumModel(n_qubits=8, n_layers=3)
        else:
            model = HybridQNN(n_qubits=8, n_layers=3)

        opt = optim.Adam(model.parameters(), lr=0.01)
        crit = nn.MSELoss()
        X_tr_t = torch.tensor(X_sc, dtype=torch.float32)
        y_tr_t = torch.tensor(y_sc, dtype=torch.float32)
        X_val_t = torch.tensor(X_val_sc, dtype=torch.float32)
        y_val_t = torch.tensor(y_val_sc, dtype=torch.float32)

        train_losses, val_losses = [], []
        n_epochs = 50
        for ep in range(n_epochs):
            model.train()
            opt.zero_grad()
            loss = crit(model(X_tr_t), y_tr_t)
            loss.backward()
            opt.step()
            train_losses.append(loss.item())

            model.eval()
            with torch.no_grad():
                val_loss = crit(model(X_val_t), y_val_t).item()
            val_losses.append(val_loss)

            if (ep+1) % 10 == 0:
                print(f"    {model_type} Epoch {ep+1}/{n_epochs}: train={loss.item():.4f}, val={val_loss:.4f}")

        loss_curves[model_type] = {'train': train_losses, 'val': val_losses}

    # --- Plot: Loss curves ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, name in zip(axes, ['Pure Quantum (PCA)', 'Hybrid Quantum (Residual)']):
        ax.plot(loss_curves[name]['train'], label='Training Loss', color=COLORS[name], linewidth=2)
        ax.plot(loss_curves[name]['val'], label='Validation Loss', color=COLORS[name], linewidth=2, linestyle='--')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('MSE Loss')
        ax.set_title(f'{name}\nTraining vs Validation Loss', fontweight='bold')
        ax.legend()
        gap = loss_curves[name]['val'][-1] - loss_curves[name]['train'][-1]
        status = "Overfitting" if gap > 0.1 else "Underfitting" if loss_curves[name]['val'][-1] > 0.5 else "Good fit"
        ax.annotate(f'Gap: {gap:.3f} ({status})', xy=(0.5, 0.95), xycoords='axes fraction',
                    ha='center', fontsize=10, fontstyle='italic',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    fig.suptitle('Learning Curves: Overfitting Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    savefig(fig, 'loss_curves.png')

    return stability_results


def run_quantum_advantage():
    print("\n" + "="*60)
    print("  SECTION 5: QUANTUM ADVANTAGE INVESTIGATION")
    print("="*60)

    X, y, df = load_full_data(500)
    X_train, X_test, y_train, y_test, preds = get_all_predictions(X, y)

    metrics = {name: compute_metrics(y_test, preds[name]) for name in MODEL_NAMES}

    print("\n  ═══ QUANTUM ADVANTAGE ASSESSMENT ═══")
    print("\n  1. Accuracy Comparison:")
    for name in MODEL_NAMES:
        print(f"     {name}: R²={metrics[name]['R2']:.4f}, MAE={metrics[name]['MAE']:.4f}°C")

    # Compare pure quantum vs classical
    q_vs_c = metrics['Pure Quantum (PCA)']['R2'] / metrics['Classical (Full)']['R2']
    h_vs_c = metrics['Hybrid Quantum (Residual)']['R2'] / metrics['Classical (Full)']['R2']
    h_vs_q = metrics['Hybrid Quantum (Residual)']['R2'] / metrics['Pure Quantum (PCA)']['R2']

    print(f"\n  2. Relative Performance:")
    print(f"     Quantum/Classical R² ratio: {q_vs_c:.4f} ({'advantage' if q_vs_c > 1 else 'disadvantage'})")
    print(f"     Hybrid/Classical R² ratio:  {h_vs_c:.4f} ({'advantage' if h_vs_c > 1 else 'disadvantage'})")
    print(f"     Hybrid/Quantum R² ratio:    {h_vs_q:.4f} ({'advantage' if h_vs_q > 1 else 'disadvantage'})")

    print(f"\n  3. Feature Mapping Analysis:")
    print(f"     Classical: Uses all {X.shape[1]} features directly")
    print(f"     Pure Quantum: PCA reduces to 8 components → angle encoding")
    print(f"     Hybrid: Top 8 features → angle encoding + skip connection")

    print(f"\n  ═══════════════════════════════════════")
    if metrics['Pure Quantum (PCA)']['R2'] > metrics['Classical (Full)']['R2']:
        verdict = "QUANTUM ADVANTAGE OBSERVED: Pure quantum outperforms classical"
    elif metrics['Hybrid Quantum (Residual)']['R2'] > metrics['Classical (Full)']['R2']:
        verdict = "PARTIAL QUANTUM ADVANTAGE: Hybrid outperforms classical, but pure quantum does not"
    else:
        verdict = "NO CLEAR QUANTUM ADVANTAGE: Classical matches or exceeds quantum models"
    print(f"  VERDICT: {verdict}")

    print(f"\n  4. Analysis of WHY:")
    if metrics['Pure Quantum (PCA)']['R2'] < metrics['Classical (Full)']['R2']:
        gap = metrics['Classical (Full)']['R2'] - metrics['Pure Quantum (PCA)']['R2']
        print(f"     Pure Quantum R² deficit: {gap:.4f}")
        print(f"     Likely causes:")
        print(f"       - PCA dimensionality reduction loses information")
        print(f"       - Limited expressivity with {8} qubits and {3} layers")
        print(f"       - Barren plateau issues in quantum optimization")
        print(f"       - Simulation overhead prevents deep circuit training")

    if metrics['Hybrid Quantum (Residual)']['R2'] > metrics['Classical (Full)']['R2']:
        gain = metrics['Hybrid Quantum (Residual)']['R2'] - metrics['Classical (Full)']['R2']
        print(f"     Hybrid R² improvement over Classical: +{gain:.4f}")
        print(f"     Advantage likely from:")
        print(f"       - Residual/skip connection preserves classical features")
        print(f"       - Quantum circuit adds non-linear feature interactions")
        print(f"       - Combined representation is more expressive")

    # --- Plot: Advantage summary ---
    fig, ax = plt.subplots(figsize=(10, 6))
    r2_vals = [metrics[m]['R2'] for m in MODEL_NAMES]
    bars = ax.bar(MODEL_NAMES, r2_vals, color=[COLORS[m] for m in MODEL_NAMES], edgecolor='white', linewidth=2)
    for bar, val in zip(bars, r2_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=12)
    ax.axhline(y=metrics['Classical (Full)']['R2'], color='red', linestyle='--', alpha=0.7, label='Classical Baseline')
    ax.set_ylabel('R² Score')
    ax.set_title(f'Quantum Advantage Assessment\n{verdict}', fontweight='bold')
    ax.legend()
    ax.set_ylim(0, 1.1)
    plt.tight_layout()
    savefig(fig, 'quantum_advantage.png')

    # --- Feature correlation heatmap ---
    print("\n  Generating feature correlation heatmap...")
    corr = df.corr()
    top_features = corr[TARGET_COLUMN].abs().sort_values(ascending=False).head(15).index.tolist()
    corr_subset = df[top_features].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_subset, dtype=bool))
    sns.heatmap(corr_subset, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, square=True, linewidths=0.5, ax=ax, vmin=-1, vmax=1,
                annot_kws={'size': 8})
    ax.set_title(f'Feature Correlation Heatmap (Top 15 Features)', fontweight='bold')
    plt.tight_layout()
    savefig(fig, 'feature_correlation_heatmap.png')


if __name__ == '__main__':
    run_computational_efficiency()
    run_model_behavior()
    run_quantum_advantage()
    print("\n✅ Sections 2, 3, 5 complete.")
