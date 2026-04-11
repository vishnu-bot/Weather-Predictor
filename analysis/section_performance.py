"""
Section 1: Performance Metrics Comparison
Section 4: Prediction Quality Analysis
Section 6: Statistical Testing
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from analysis_utils import (
    load_full_data, get_all_predictions, compute_metrics,
    COLORS, MODEL_NAMES, PLOT_DIR, savefig
)

def run_performance_analysis():
    print("\n" + "="*60)
    print("  SECTION 1: PERFORMANCE METRICS COMPARISON")
    print("="*60)

    X, y, df = load_full_data(500)
    X_train, X_test, y_train, y_test, preds = get_all_predictions(X, y)

    # Compute detailed metrics for each model
    all_metrics = {}
    for name in MODEL_NAMES:
        m = compute_metrics(y_test, preds[name])
        all_metrics[name] = m
        print(f"\n{name}:")
        for k, v in m.items():
            print(f"  {k}: {v:.4f}")

    # Save metrics table
    df_metrics = pd.DataFrame(all_metrics).T
    df_metrics.index.name = 'Model'
    df_metrics.to_csv(f'{PLOT_DIR}/detailed_metrics.csv')
    print(f"\n  Saved detailed_metrics.csv")

    # --- Plot 1: Comprehensive metrics bar chart ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metrics_to_plot = [('R2', 'R² Score (Higher = Better)'),
                       ('MAE', 'MAE in °C (Lower = Better)'),
                       ('RMSE', 'RMSE in °C (Lower = Better)'),
                       ('Median_AE', 'Median Absolute Error °C (Lower = Better)')]
    for ax, (metric, title) in zip(axes.flat, metrics_to_plot):
        vals = [all_metrics[m][metric] for m in MODEL_NAMES]
        bars = ax.bar(MODEL_NAMES, vals,
                      color=[COLORS[m] for m in MODEL_NAMES],
                      edgecolor='white', linewidth=1.5)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01*max(vals),
                    f'{val:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=11)
        ax.set_title(title, fontweight='bold', fontsize=11)
        ax.tick_params(axis='x', rotation=15)
    fig.suptitle('Comprehensive Performance Metrics Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    savefig(fig, 'performance_metrics_comparison.png')

    # --- Plot 2: Radar/Spider chart ---
    normalized = {}
    for metric in ['R2', 'MAE', 'RMSE', 'Max_Error', 'Median_AE']:
        vals = [all_metrics[m][metric] for m in MODEL_NAMES]
        vmin, vmax = min(vals), max(vals)
        if metric == 'R2':
            normalized[metric] = [(v - vmin) / (vmax - vmin + 1e-10) for v in vals]
        else:
            normalized[metric] = [1 - (v - vmin) / (vmax - vmin + 1e-10) for v in vals]

    categories = list(normalized.keys())
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for i, name in enumerate(MODEL_NAMES):
        values = [normalized[c][i] for c in categories]
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2, label=name, color=list(COLORS.values())[i])
        ax.fill(angles, values, alpha=0.15, color=list(COLORS.values())[i])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_title('Model Performance Radar Chart\n(Normalized, outer = better)', fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    savefig(fig, 'performance_radar.png')

    return y_test, preds, all_metrics


def run_prediction_quality(y_test, preds):
    print("\n" + "="*60)
    print("  SECTION 4: PREDICTION QUALITY ANALYSIS")
    print("="*60)

    # --- Plot 3: Predicted vs Actual scatter (1x3) ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, name in zip(axes, MODEL_NAMES):
        y_pred = preds[name]
        residuals = y_pred - y_test
        ax.scatter(y_test, y_pred, alpha=0.5, s=30, color=COLORS[name], edgecolors='white', linewidths=0.3)
        lims = [min(y_test.min(), y_pred.min()) - 2, max(y_test.max(), y_pred.max()) + 2]
        ax.plot(lims, lims, 'r--', alpha=0.7, linewidth=1.5, label='Perfect')
        r2 = 1 - np.sum(residuals**2) / np.sum((y_test - y_test.mean())**2)
        ax.set_title(f'{name}\nR² = {r2:.4f}', fontweight='bold')
        ax.set_xlabel('Actual Temperature (°C)')
        ax.set_ylabel('Predicted Temperature (°C)')
        ax.legend()
    fig.suptitle('Predicted vs Actual Temperature', fontsize=14, fontweight='bold')
    plt.tight_layout()
    savefig(fig, 'predicted_vs_actual.png')

    # --- Plot 4: Error distribution histograms ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, name in zip(axes, MODEL_NAMES):
        errors = preds[name] - y_test
        ax.hist(errors, bins=25, color=COLORS[name], edgecolor='white', alpha=0.8, density=True)
        mu, sigma = np.mean(errors), np.std(errors)
        x = np.linspace(errors.min(), errors.max(), 100)
        ax.plot(x, stats.norm.pdf(x, mu, sigma), 'k--', linewidth=2, label=f'N({mu:.2f}, {sigma:.2f})')
        ax.axvline(0, color='red', linestyle=':', linewidth=1.5)
        ax.set_title(f'{name}\nμ={mu:.2f}°C, σ={sigma:.2f}°C', fontweight='bold')
        ax.set_xlabel('Prediction Error (°C)')
        ax.set_ylabel('Density')
        ax.legend(fontsize=9)
    fig.suptitle('Error Distribution Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    savefig(fig, 'error_distribution.png')

    # --- Plot 5: Residual analysis ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, name in zip(axes, MODEL_NAMES):
        residuals = preds[name] - y_test
        ax.scatter(y_test, residuals, alpha=0.5, s=25, color=COLORS[name], edgecolors='white', linewidths=0.3)
        ax.axhline(0, color='red', linestyle='--', linewidth=1.5)
        ax.set_title(f'{name}', fontweight='bold')
        ax.set_xlabel('Actual Temperature (°C)')
        ax.set_ylabel('Residual (°C)')
        z = np.polyfit(y_test, residuals, 1)
        p = np.poly1d(z)
        xs = np.linspace(y_test.min(), y_test.max(), 100)
        ax.plot(xs, p(xs), 'k-', alpha=0.5, linewidth=1.5, label=f'Trend (slope={z[0]:.3f})')
        ax.legend(fontsize=9)
    fig.suptitle('Residual Analysis (Predicted - Actual)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    savefig(fig, 'residual_analysis.png')

    # --- Plot 6: Error by temperature range ---
    bins = pd.cut(y_test, bins=5)
    fig, ax = plt.subplots(figsize=(12, 6))
    bin_labels = [str(b) for b in sorted(bins.unique())]
    x_pos = np.arange(len(bin_labels))
    width = 0.25
    for i, name in enumerate(MODEL_NAMES):
        abs_errors = np.abs(preds[name] - y_test)
        bin_errors = [abs_errors[bins == b].mean() for b in sorted(bins.unique())]
        ax.bar(x_pos + i * width, bin_errors, width, label=name, color=COLORS[name], edgecolor='white')
    ax.set_xlabel('Temperature Range (°C)')
    ax.set_ylabel('Mean Absolute Error (°C)')
    ax.set_title('Prediction Error by Temperature Range', fontweight='bold')
    ax.set_xticks(x_pos + width)
    ax.set_xticklabels(bin_labels, rotation=15)
    ax.legend()
    plt.tight_layout()
    savefig(fig, 'error_by_temp_range.png')

    # --- Case studies ---
    print("\n  Case Studies - Best/Worst predictions per model:")
    for name in MODEL_NAMES:
        abs_err = np.abs(preds[name] - y_test)
        best_idx = np.argmin(abs_err)
        worst_idx = np.argmax(abs_err)
        print(f"\n  {name}:")
        print(f"    Best:  actual={y_test[best_idx]:.1f}°C, predicted={preds[name][best_idx]:.1f}°C, error={abs_err[best_idx]:.3f}°C")
        print(f"    Worst: actual={y_test[worst_idx]:.1f}°C, predicted={preds[name][worst_idx]:.1f}°C, error={abs_err[worst_idx]:.3f}°C")


def run_statistical_testing(y_test, preds):
    print("\n" + "="*60)
    print("  SECTION 6: ADVANCED STATISTICAL TESTING")
    print("="*60)

    residuals = {name: preds[name] - y_test for name in MODEL_NAMES}

    # Paired t-tests
    print("\n  Paired t-tests on residuals (|error|):")
    pairs = [('Classical (Full)', 'Pure Quantum (PCA)'),
             ('Classical (Full)', 'Hybrid Quantum (Residual)'),
             ('Pure Quantum (PCA)', 'Hybrid Quantum (Residual)')]
    t_test_results = []
    for a, b in pairs:
        abs_a = np.abs(residuals[a])
        abs_b = np.abs(residuals[b])
        t_stat, p_val = stats.ttest_rel(abs_a, abs_b)
        sig = "Yes" if p_val < 0.05 else "No"
        print(f"    {a} vs {b}: t={t_stat:.4f}, p={p_val:.6f}, significant={sig}")
        t_test_results.append({'Pair': f'{a} vs {b}', 't_stat': t_stat, 'p_value': p_val, 'Significant': sig})

    pd.DataFrame(t_test_results).to_csv(f'{PLOT_DIR}/t_test_results.csv', index=False)

    # Confidence intervals
    print("\n  95% Confidence Intervals for MAE:")
    ci_results = []
    for name in MODEL_NAMES:
        abs_errors = np.abs(residuals[name])
        n = len(abs_errors)
        mean_ae = np.mean(abs_errors)
        se = stats.sem(abs_errors)
        ci = stats.t.interval(0.95, n-1, loc=mean_ae, scale=se)
        print(f"    {name}: MAE={mean_ae:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]")
        ci_results.append({'Model': name, 'MAE': mean_ae, 'CI_Lower': ci[0], 'CI_Upper': ci[1]})

    # Levene's test for variance equality
    print("\n  Levene's Test for Variance Equality:")
    stat, p = stats.levene(*[np.abs(residuals[m]) for m in MODEL_NAMES])
    print(f"    Statistic={stat:.4f}, p={p:.6f}")
    print(f"    Variances are {'significantly different' if p < 0.05 else 'not significantly different'}")

    # Effect size (Cohen's d)
    print("\n  Cohen's d Effect Sizes:")
    for a, b in pairs:
        abs_a = np.abs(residuals[a])
        abs_b = np.abs(residuals[b])
        pooled_std = np.sqrt((np.var(abs_a) + np.var(abs_b)) / 2)
        d = (np.mean(abs_a) - np.mean(abs_b)) / pooled_std
        magnitude = "negligible" if abs(d) < 0.2 else "small" if abs(d) < 0.5 else "medium" if abs(d) < 0.8 else "large"
        print(f"    {a} vs {b}: d={d:.4f} ({magnitude})")

    # --- Plot: Confidence interval visualization ---
    df_ci = pd.DataFrame(ci_results)
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, row in df_ci.iterrows():
        color = COLORS[row['Model']]
        ax.errorbar(row['MAE'], i, xerr=[[row['MAE'] - row['CI_Lower']], [row['CI_Upper'] - row['MAE']]],
                    fmt='o', color=color, markersize=10, capsize=8, capthick=2, linewidth=2)
        ax.text(row['CI_Upper'] + 0.05, i, f"{row['MAE']:.3f} [{row['CI_Lower']:.3f}, {row['CI_Upper']:.3f}]",
                va='center', fontsize=10)
    ax.set_yticks(range(len(df_ci)))
    ax.set_yticklabels(df_ci['Model'])
    ax.set_xlabel('Mean Absolute Error (°C)')
    ax.set_title('95% Confidence Intervals for MAE', fontweight='bold')
    plt.tight_layout()
    savefig(fig, 'confidence_intervals.png')

    # --- Plot: Box plot of absolute errors ---
    fig, ax = plt.subplots(figsize=(10, 6))
    data = [np.abs(residuals[m]) for m in MODEL_NAMES]
    bp = ax.boxplot(data, labels=MODEL_NAMES, patch_artist=True, showmeans=True,
                    meanprops=dict(marker='D', markerfacecolor='white', markersize=8))
    for patch, color in zip(bp['boxes'], COLORS.values()):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel('Absolute Error (°C)')
    ax.set_title('Distribution of Absolute Prediction Errors', fontweight='bold')
    plt.tight_layout()
    savefig(fig, 'error_boxplot.png')

    return residuals


if __name__ == '__main__':
    y_test, preds, metrics = run_performance_analysis()
    run_prediction_quality(y_test, preds)
    run_statistical_testing(y_test, preds)
    print("\n✅ Sections 1, 4, 6 complete.")
