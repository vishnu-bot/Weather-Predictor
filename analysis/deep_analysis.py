"""
Master script: runs all analysis sections in order.
Generates ~20+ plots and CSV files in analysis/plots/
"""
import os
import sys
import time

# Ensure working directory is project root
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
os.chdir(ROOT)

# Add analysis dir to path so sub-scripts can import analysis_utils
sys.path.insert(0, os.path.dirname(__file__))

def main():
    start = time.time()
    print("=" * 70)
    print("  COMPREHENSIVE WEATHER PREDICTION MODEL ANALYSIS")
    print("  Classical vs Pure Quantum vs Hybrid Quantum-Classical")
    print("=" * 70)

    from section_performance import run_performance_analysis, run_prediction_quality, run_statistical_testing
    from section_efficiency import run_computational_efficiency, run_model_behavior, run_quantum_advantage
    from section_ablation import run_ablation, run_scalability, run_robustness

    # === Sections 1, 4, 6 ===
    print("\n\n▶ Running Performance, Prediction Quality, and Statistical Testing...")
    y_test, preds, metrics = run_performance_analysis()
    run_prediction_quality(y_test, preds)
    run_statistical_testing(y_test, preds)

    # === Sections 2, 3, 5 ===
    print("\n\n▶ Running Computational Efficiency, Model Behavior, and Quantum Advantage...")
    run_computational_efficiency()
    run_model_behavior()
    run_quantum_advantage()

    # === Sections 7, 8, 9 ===
    print("\n\n▶ Running Ablation, Scalability, and Robustness...")
    run_ablation()
    run_scalability()
    run_robustness()

    elapsed = time.time() - start
    print("\n" + "=" * 70)
    print(f"  ✅ ALL ANALYSES COMPLETE in {elapsed:.1f}s")
    print(f"  📊 Plots saved to: analysis/plots/")
    print("=" * 70)

    # List all generated files
    plot_dir = os.path.join(os.path.dirname(__file__), 'plots')
    files = sorted(os.listdir(plot_dir))
    print(f"\n  Generated {len(files)} files:")
    for f in files:
        if f != '.gitkeep':
            size = os.path.getsize(os.path.join(plot_dir, f))
            print(f"    {f} ({size/1024:.1f} KB)")

if __name__ == '__main__':
    main()
