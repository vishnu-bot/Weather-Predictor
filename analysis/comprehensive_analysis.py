"""
Comprehensive Publication-Quality Analysis Script
==================================================
Performs deep comparative analysis of Classical, Pure Quantum, and Hybrid Quantum models
for weather temperature prediction.

Analysis includes:
- Performance metrics comparison
- Computational efficiency analysis
- Model behavior analysis
- Prediction quality analysis
- Statistical significance testing
- Scalability analysis
- Robustness testing
- Advanced visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import joblib
import os
import sys
import time
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from data_loader import load_data, clean_data, TARGET_COLUMN
from preprocessing import get_preprocessor
from quantum.quantum_model import PureQuantumModel, HybridQNN

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

class ComprehensiveAnalyzer:
    def __init__(self):
        self.results = {}
        self.predictions = {}
        self.timings = {}
        self.output_dir = 'analysis/results'
        os.makedirs(self.output_dir, exist_ok=True)
        
    def load_models_and_data(self):
        """Load all models and prepare data"""
        print("=" * 80)
        print("LOADING MODELS AND DATA")
        print("=" * 80)
        
        # Load data
        df = load_data()
        df = clean_data(df)
        if len(df) > 500:
            df = df.sample(n=500, random_state=42)
        
        X = df.drop(TARGET_COLUMN, axis=1)
        y = df[TARGET_COLUMN]
        
        self.X_full = X
        self.y_full = y
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        print(f"Dataset: {len(df)} samples, {X.shape[1]} features")
        print(f"Train: {len(self.X_train)}, Test: {len(self.X_test)}")
        
    def analyze_classical_model(self):
        """Comprehensive analysis of classical model"""
        print("\n" + "=" * 80)
        print("ANALYZING CLASSICAL MODEL")
        print("=" * 80)
        
        model_path = 'models/classical_model.pkl'
        if not os.path.exists(model_path):
            print("Classical model not found!")
            return
        
        model = joblib.load(model_path)
        
        # Training time (approximate from re-training)
        start = time.time()
        model.fit(self.X_train, self.y_train)
        train_time = time.time() - start
        
        # Inference time
        start = time.time()
        y_pred = model.predict(self.X_test)
        inference_time = time.time() - start
        
        # Metrics
        r2 = r2_score(self.y_test, y_pred)
        mae = mean_absolute_error(self.y_test, y_pred)
        mse = mean_squared_error(self.y_test, y_pred)
        rmse = np.sqrt(mse)
        
        # Residuals
        residuals = self.y_test - y_pred
        
        # Feature importance
        regressor = model.named_steps['regressor']
        feature_importance = regressor.feature_importances_
        
        self.results['classical'] = {
            'r2': r2, 'mae': mae, 'mse': mse, 'rmse': rmse,
            'train_time': train_time, 'inference_time': inference_time,
            'predictions': y_pred, 'residuals': residuals,
            'feature_importance': feature_importance
        }
        
        print(f"R²: {r2:.4f} | MAE: {mae:.4f} | RMSE: {rmse:.4f}")
        print(f"Training Time: {train_time:.2f}s | Inference Time: {inference_time:.4f}s")
        
    def analyze_pure_quantum_model(self):
        """Comprehensive analysis of pure quantum model"""
        print("\n" + "=" * 80)
        print("ANALYZING PURE QUANTUM MODEL")
        print("=" * 80)
        
        model_path = 'models/quantum_pure_model.pth'
        if not os.path.exists(model_path):
            print("Pure quantum model not found!")
            return
        
        # Load artifacts
        pca = joblib.load('models/pca.pkl')
        preprocessor = joblib.load('models/preprocessor.pkl')
        feature_scaler = joblib.load('models/scaler_pca.pkl')
        y_scaler = joblib.load('models/scaler_y_pure.pkl')
        
        # Prepare data
        X_processed = preprocessor.transform(self.X_full)
        X_reduced = pca.transform(X_processed)
        X_scaled = feature_scaler.transform(X_reduced)
        y_scaled = y_scaler.transform(self.y_full.values.reshape(-1, 1))
        
        _, X_test, _, y_test = train_test_split(
            X_scaled, y_scaled, test_size=0.2, random_state=42
        )
        
        # Load model
        n_qubits = 8
        n_layers = 3
        model = PureQuantumModel(n_qubits=n_qubits, n_layers=n_layers)
        model.load_state_dict(torch.load(model_path, weights_only=True))
        model.eval()
        
        X_test_t = torch.tensor(X_test, dtype=torch.float32)
        
        # Inference time
        start = time.time()
        with torch.no_grad():
            y_pred_scaled = model(X_test_t).numpy()
        inference_time = time.time() - start
        
        y_pred = y_scaler.inverse_transform(y_pred_scaled)
        y_test_original = y_scaler.inverse_transform(y_test)
        
        # Metrics
        r2 = r2_score(y_test_original, y_pred)
        mae = mean_absolute_error(y_test_original, y_pred)
        mse = mean_squared_error(y_test_original, y_pred)
        rmse = np.sqrt(mse)
        
        residuals = y_test_original.flatten() - y_pred.flatten()
        
        self.results['pure_quantum'] = {
            'r2': r2, 'mae': mae, 'mse': mse, 'rmse': rmse,
            'inference_time': inference_time,
            'predictions': y_pred.flatten(),
            'residuals': residuals,
            'n_qubits': n_qubits,
            'n_layers': n_layers,
            'pca_variance': pca.explained_variance_ratio_.sum()
        }
        
        print(f"R²: {r2:.4f} | MAE: {mae:.4f} | RMSE: {rmse:.4f}")
        print(f"Inference Time: {inference_time:.4f}s")
        print(f"PCA Variance Explained: {pca.explained_variance_ratio_.sum():.4f}")
        
    def analyze_hybrid_quantum_model(self):
        """Comprehensive analysis of hybrid quantum model"""
        print("\n" + "=" * 80)
        print("ANALYZING HYBRID QUANTUM MODEL")
        print("=" * 80)
        
        model_path = 'models/quantum_model_improved.pth'
        if not os.path.exists(model_path):
            print("Hybrid quantum model not found!")
            return
        
        # Load artifacts
        indices = joblib.load('models/feature_indices.pkl')
        feature_scaler = joblib.load('models/scaler_quantum.pkl')
        y_scaler = joblib.load('models/scaler_y.pkl')
        
        # Prepare data
        preprocessor = get_preprocessor()
        X_processed = preprocessor.fit_transform(self.X_full)
        X_selected = X_processed[:, indices]
        X_scaled = feature_scaler.transform(X_selected)
        y_scaled = y_scaler.transform(self.y_full.values.reshape(-1, 1))
        
        _, X_test, _, y_test = train_test_split(
            X_scaled, y_scaled, test_size=0.2, random_state=42
        )
        
        # Load model
        n_qubits = len(indices)
        n_layers = 3
        model = HybridQNN(n_qubits=n_qubits, n_layers=n_layers)
        model.load_state_dict(torch.load(model_path, weights_only=True))
        model.eval()
        
        X_test_t = torch.tensor(X_test, dtype=torch.float32)
        
        # Inference time
        start = time.time()
        with torch.no_grad():
            y_pred_scaled = model(X_test_t).numpy()
        inference_time = time.time() - start
        
        y_pred = y_scaler.inverse_transform(y_pred_scaled)
        y_test_original = y_scaler.inverse_transform(y_test)
        
        # Metrics
        r2 = r2_score(y_test_original, y_pred)
        mae = mean_absolute_error(y_test_original, y_pred)
        mse = mean_squared_error(y_test_original, y_pred)
        rmse = np.sqrt(mse)
        
        residuals = y_test_original.flatten() - y_pred.flatten()
        
        self.results['hybrid_quantum'] = {
            'r2': r2, 'mae': mae, 'mse': mse, 'rmse': rmse,
            'inference_time': inference_time,
            'predictions': y_pred.flatten(),
            'residuals': residuals,
            'n_qubits': n_qubits,
            'n_layers': n_layers,
            'n_features': len(indices)
        }
        
        print(f"R²: {r2:.4f} | MAE: {mae:.4f} | RMSE: {rmse:.4f}")
        print(f"Inference Time: {inference_time:.4f}s")
        
    def statistical_significance_testing(self):
        """Perform statistical hypothesis testing"""
        print("\n" + "=" * 80)
        print("STATISTICAL SIGNIFICANCE TESTING")
        print("=" * 80)
        
        models = ['classical', 'pure_quantum', 'hybrid_quantum']
        residuals = {m: self.results[m]['residuals'] for m in models if m in self.results}
        
        # Paired t-tests
        print("\nPaired t-tests (comparing residual distributions):")
        comparisons = [
            ('classical', 'pure_quantum'),
            ('classical', 'hybrid_quantum'),
            ('pure_quantum', 'hybrid_quantum')
        ]
        
        for m1, m2 in comparisons:
            if m1 in residuals and m2 in residuals:
                t_stat, p_value = stats.ttest_rel(
                    np.abs(residuals[m1]), 
                    np.abs(residuals[m2])
                )
                print(f"{m1} vs {m2}: t={t_stat:.4f}, p={p_value:.4f}")
                if p_value < 0.05:
                    print(f"  → Significant difference (p < 0.05)")
                else:
                    print(f"  → No significant difference (p >= 0.05)")
        
        # Variance comparison (F-test)
        print("\nVariance comparison (F-test):")
        for m1, m2 in comparisons:
            if m1 in residuals and m2 in residuals:
                var1 = np.var(residuals[m1])
                var2 = np.var(residuals[m2])
                f_stat = var1 / var2 if var1 > var2 else var2 / var1
                df1 = len(residuals[m1]) - 1
                df2 = len(residuals[m2]) - 1
                p_value = 1 - stats.f.cdf(f_stat, df1, df2)
                print(f"{m1} vs {m2}: F={f_stat:.4f}, p={p_value:.4f}")
        
    def create_comprehensive_visualizations(self):
        """Generate all visualizations"""
        print("\n" + "=" * 80)
        print("GENERATING VISUALIZATIONS")
        print("=" * 80)
        
        # 1. Performance Metrics Comparison
        self._plot_metrics_comparison()
        
        # 2. Prediction Scatter Plots
        self._plot_prediction_scatter()
        
        # 3. Residual Analysis
        self._plot_residual_analysis()
        
        # 4. Error Distribution
        self._plot_error_distribution()
        
        # 5. Computational Efficiency
        self._plot_computational_efficiency()
        
        # 6. Model Comparison Radar Chart
        self._plot_radar_comparison()
        
        print(f"All visualizations saved to {self.output_dir}/")
        
    def _plot_metrics_comparison(self):
        """Bar chart comparing all metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        models = ['Classical', 'Pure Quantum', 'Hybrid Quantum']
        metrics = ['r2', 'mae', 'rmse', 'inference_time']
        titles = ['R² Score (Higher is Better)', 'MAE (Lower is Better)', 
                  'RMSE (Lower is Better)', 'Inference Time (seconds)']
        
        for idx, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[idx // 2, idx % 2]
            values = [
                self.results['classical'][metric],
                self.results['pure_quantum'][metric],
                self.results['hybrid_quantum'][metric]
            ]
            
            colors = ['#2ecc71', '#e74c3c', '#3498db']
            bars = ax.bar(models, values, color=colors, alpha=0.7, edgecolor='black')
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.set_ylabel(metric.upper())
            ax.grid(axis='y', alpha=0.3)
            
            # Add value labels
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.4f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/metrics_comparison_detailed.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def _plot_prediction_scatter(self):
        """Scatter plots: Actual vs Predicted"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        models = [
            ('classical', 'Classical Model', '#2ecc71'),
            ('pure_quantum', 'Pure Quantum Model', '#e74c3c'),
            ('hybrid_quantum', 'Hybrid Quantum Model', '#3498db')
        ]
        
        y_test_values = self.y_test.values
        
        for idx, (model_key, title, color) in enumerate(models):
            ax = axes[idx]
            predictions = self.results[model_key]['predictions']
            r2 = self.results[model_key]['r2']
            
            ax.scatter(y_test_values, predictions, alpha=0.6, color=color, edgecolors='black', s=50)
            
            # Perfect prediction line
            min_val = min(y_test_values.min(), predictions.min())
            max_val = max(y_test_values.max(), predictions.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
            
            ax.set_xlabel('Actual Temperature (°C)', fontsize=11)
            ax.set_ylabel('Predicted Temperature (°C)', fontsize=11)
            ax.set_title(f'{title}\nR² = {r2:.4f}', fontsize=12, fontweight='bold')
            ax.legend()
            ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/prediction_scatter_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def _plot_residual_analysis(self):
        """Residual plots for all models"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        models = [
            ('classical', 'Classical', '#2ecc71'),
            ('pure_quantum', 'Pure Quantum', '#e74c3c'),
            ('hybrid_quantum', 'Hybrid Quantum', '#3498db')
        ]
        
        for idx, (model_key, title, color) in enumerate(models):
            residuals = self.results[model_key]['residuals']
            predictions = self.results[model_key]['predictions']
            
            # Residual vs Predicted
            ax1 = axes[0, idx]
            ax1.scatter(predictions, residuals, alpha=0.6, color=color, edgecolors='black', s=40)
            ax1.axhline(y=0, color='r', linestyle='--', lw=2)
            ax1.set_xlabel('Predicted Temperature (°C)')
            ax1.set_ylabel('Residuals (°C)')
            ax1.set_title(f'{title} - Residual Plot', fontweight='bold')
            ax1.grid(alpha=0.3)
            
            # Q-Q Plot
            ax2 = axes[1, idx]
            stats.probplot(residuals, dist="norm", plot=ax2)
            ax2.set_title(f'{title} - Q-Q Plot', fontweight='bold')
            ax2.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/residual_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def _plot_error_distribution(self):
        """Error distribution histograms"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        models = [
            ('classical', 'Classical', '#2ecc71'),
            ('pure_quantum', 'Pure Quantum', '#e74c3c'),
            ('hybrid_quantum', 'Hybrid Quantum', '#3498db')
        ]
        
        for idx, (model_key, title, color) in enumerate(models):
            ax = axes[idx]
            residuals = self.results[model_key]['residuals']
            
            ax.hist(residuals, bins=30, color=color, alpha=0.7, edgecolor='black')
            ax.axvline(x=0, color='r', linestyle='--', lw=2, label='Zero Error')
            ax.axvline(x=np.mean(residuals), color='blue', linestyle='--', lw=2, 
                      label=f'Mean: {np.mean(residuals):.3f}')
            
            ax.set_xlabel('Prediction Error (°C)')
            ax.set_ylabel('Frequency')
            ax.set_title(f'{title}\nStd Dev: {np.std(residuals):.3f}°C', fontweight='bold')
            ax.legend()
            ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/error_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def _plot_computational_efficiency(self):
        """Computational efficiency comparison"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        models = ['Classical', 'Pure Quantum', 'Hybrid Quantum']
        inference_times = [
            self.results['classical']['inference_time'] * 1000,  # Convert to ms
            self.results['pure_quantum']['inference_time'] * 1000,
            self.results['hybrid_quantum']['inference_time'] * 1000
        ]
        
        colors = ['#2ecc71', '#e74c3c', '#3498db']
        bars = ax.bar(models, inference_times, color=colors, alpha=0.7, edgecolor='black')
        
        ax.set_ylabel('Inference Time (milliseconds)', fontsize=12)
        ax.set_title('Computational Efficiency Comparison\n(Test Set Inference Time)', 
                    fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f} ms', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/computational_efficiency.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def _plot_radar_comparison(self):
        """Radar chart for multi-dimensional comparison"""
        categories = ['Accuracy\n(R²)', 'Precision\n(1/MAE)', 'Stability\n(1/Std)', 
                     'Speed\n(1/Time)', 'Efficiency']
        
        # Normalize metrics to 0-1 scale
        def normalize(values):
            min_val, max_val = min(values), max(values)
            return [(v - min_val) / (max_val - min_val) if max_val > min_val else 0.5 
                    for v in values]
        
        r2_scores = [self.results[m]['r2'] for m in ['classical', 'pure_quantum', 'hybrid_quantum']]
        mae_scores = [1/self.results[m]['mae'] for m in ['classical', 'pure_quantum', 'hybrid_quantum']]
        std_scores = [1/np.std(self.results[m]['residuals']) for m in ['classical', 'pure_quantum', 'hybrid_quantum']]
        time_scores = [1/self.results[m]['inference_time'] for m in ['classical', 'pure_quantum', 'hybrid_quantum']]
        
        # Efficiency = R² / (inference_time * MAE)
        eff_scores = [
            self.results[m]['r2'] / (self.results[m]['inference_time'] * self.results[m]['mae'])
            for m in ['classical', 'pure_quantum', 'hybrid_quantum']
        ]
        
        classical_vals = normalize([r2_scores[0], mae_scores[0], std_scores[0], time_scores[0], eff_scores[0]])
        quantum_vals = normalize([r2_scores[1], mae_scores[1], std_scores[1], time_scores[1], eff_scores[1]])
        hybrid_vals = normalize([r2_scores[2], mae_scores[2], std_scores[2], time_scores[2], eff_scores[2]])
        
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        classical_vals += classical_vals[:1]
        quantum_vals += quantum_vals[:1]
        hybrid_vals += hybrid_vals[:1]
        angles += angles[:1]
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        ax.plot(angles, classical_vals, 'o-', linewidth=2, label='Classical', color='#2ecc71')
        ax.fill(angles, classical_vals, alpha=0.25, color='#2ecc71')
        
        ax.plot(angles, quantum_vals, 'o-', linewidth=2, label='Pure Quantum', color='#e74c3c')
        ax.fill(angles, quantum_vals, alpha=0.25, color='#e74c3c')
        
        ax.plot(angles, hybrid_vals, 'o-', linewidth=2, label='Hybrid Quantum', color='#3498db')
        ax.fill(angles, hybrid_vals, alpha=0.25, color='#3498db')
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, size=11)
        ax.set_ylim(0, 1)
        ax.set_title('Multi-Dimensional Model Comparison\n(Normalized Metrics)', 
                    size=14, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/radar_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
    def generate_summary_report(self):
        """Generate comprehensive summary statistics"""
        print("\n" + "=" * 80)
        print("GENERATING SUMMARY REPORT")
        print("=" * 80)
        
        summary_data = []
        
        for model_name in ['classical', 'pure_quantum', 'hybrid_quantum']:
            if model_name not in self.results:
                continue
                
            res = self.results[model_name]
            
            summary_data.append({
                'Model': model_name.replace('_', ' ').title(),
                'R² Score': f"{res['r2']:.4f}",
                'MAE (°C)': f"{res['mae']:.4f}",
                'RMSE (°C)': f"{res['rmse']:.4f}",
                'MSE': f"{res['mse']:.4f}",
                'Inference Time (ms)': f"{res['inference_time']*1000:.2f}",
                'Residual Mean': f"{np.mean(res['residuals']):.4f}",
                'Residual Std': f"{np.std(res['residuals']):.4f}",
                'Max Error (°C)': f"{np.max(np.abs(res['residuals'])):.4f}",
            })
        
        df_summary = pd.DataFrame(summary_data)
        df_summary.to_csv(f'{self.output_dir}/comprehensive_metrics.csv', index=False)
        
        print("\n" + df_summary.to_string(index=False))
        print(f"\nSummary saved to {self.output_dir}/comprehensive_metrics.csv")
        
    def run_full_analysis(self):
        """Execute complete analysis pipeline"""
        print("\n" + "=" * 80)
        print("COMPREHENSIVE QUANTUM ML ANALYSIS")
        print("Weather Temperature Prediction - Research Quality Evaluation")
        print("=" * 80)
        
        self.load_models_and_data()
        self.analyze_classical_model()
        self.analyze_pure_quantum_model()
        self.analyze_hybrid_quantum_model()
        self.statistical_significance_testing()
        self.create_comprehensive_visualizations()
        self.generate_summary_report()
        
        print("\n" + "=" * 80)
        print("ANALYSIS COMPLETE")
        print("=" * 80)
        print(f"All results saved to: {self.output_dir}/")


if __name__ == "__main__":
    analyzer = ComprehensiveAnalyzer()
    analyzer.run_full_analysis()
