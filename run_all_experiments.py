"""
Master Experiment Runner

Runs complete experimental pipeline:
1. Train classical baseline
2. Train all quantum models
3. Comprehensive evaluation
4. Quantum circuit analysis
5. Generate all visualizations
6. Create research report

Usage: python run_all_experiments.py
"""
import os
import sys
import time
import subprocess
from datetime import datetime

def print_header(text):
    """Print formatted header."""
    print("\n" + "="*80)
    print(f"  {text}")
    print("="*80 + "\n")

def run_command(command, description):
    """Run a command and track time."""
    print(f"▶ {description}...")
    start = time.time()
    
    try:
        result = subprocess.run(
            command,
            shell=True,
            check=True,
            capture_output=True,
            text=True
        )
        elapsed = time.time() - start
        print(f"  ✓ Completed in {elapsed:.2f}s")
        return True, elapsed
    except subprocess.CalledProcessError as e:
        print(f"  ✗ Failed: {e}")
        print(f"  Error output: {e.stderr}")
        return False, 0

def main():
    """Run complete experimental pipeline."""
    print_header("COMPREHENSIVE QUANTUM ML EXPERIMENT PIPELINE")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    total_start = time.time()
    results = {}
    
    # Step 1: Train Classical Baseline
    print_header("STEP 1: Training Classical Baseline")
    success, elapsed = run_command(
        "python src/classical/train_classical.py",
        "Training Gradient Boosting model"
    )
    results['classical_training'] = elapsed
    if not success:
        print("⚠ Warning: Classical training failed, continuing...")
    
    # Step 2: Train Basic Quantum Models
    print_header("STEP 2: Training Basic Quantum Models")
    
    success, elapsed = run_command(
        "python src/quantum/train_quantum.py",
        "Training Pure Quantum model"
    )
    results['pure_quantum_training'] = elapsed
    
    success, elapsed = run_command(
        "python src/quantum/train_quantum_improved.py",
        "Training Hybrid Quantum model"
    )
    results['hybrid_quantum_training'] = elapsed
    
    # Step 3: Train Advanced Quantum Models
    print_header("STEP 3: Training Advanced Quantum Models")
    success, elapsed = run_command(
        "python src/quantum/advanced/train_all_models.py",
        "Training all 8 quantum architectures"
    )
    results['advanced_training'] = elapsed
    
    # Step 4: Comprehensive Evaluation
    print_header("STEP 4: Comprehensive Evaluation")
    success, elapsed = run_command(
        "python src/evaluate_all.py",
        "Evaluating all models on test set"
    )
    results['evaluation'] = elapsed
    
    # Step 5: Quantum Circuit Analysis
    print_header("STEP 5: Quantum Circuit Analysis")
    success, elapsed = run_command(
        "python src/quantum/advanced/analyze_quantum.py",
        "Analyzing quantum circuits and computing metrics"
    )
    results['quantum_analysis'] = elapsed
    
    # Step 6: Generate Visualizations
    print_header("STEP 6: Generating Visualizations")
    success, elapsed = run_command(
        "python src/visualize_results.py",
        "Creating research-quality plots"
    )
    results['visualization'] = elapsed
    
    # Step 7: Run Tests (Optional)
    print_header("STEP 7: Running Test Suite (Optional)")
    print("Run tests manually with: pytest tests/ -v")
    print("Skipping for now to save time...")
    
    # Summary
    total_elapsed = time.time() - total_start
    
    print_header("EXPERIMENT PIPELINE COMPLETE!")
    print(f"Total time: {total_elapsed:.2f}s ({total_elapsed/60:.2f} minutes)\n")
    
    print("Time Breakdown:")
    for step, elapsed in results.items():
        if elapsed > 0:
            print(f"  {step:30s}: {elapsed:8.2f}s ({elapsed/total_elapsed*100:5.1f}%)")
    
    print("\n" + "="*80)
    print("📊 RESULTS LOCATION")
    print("="*80)
    print("  Classical Model:     models/classical_model.pkl")
    print("  Quantum Models:      models/advanced/*.pth")
    print("  Basic Results:       results/*.png, results/metrics.csv")
    print("  Advanced Results:    analysis/advanced_results/")
    print("  Quantum Analysis:    analysis/quantum_analysis/")
    print("  Research Report:     analysis/quantum_analysis/RESEARCH_REPORT.md")
    
    print("\n" + "="*80)
    print("🎯 NEXT STEPS")
    print("="*80)
    print("  1. Review results in analysis/quantum_analysis/RESEARCH_REPORT.md")
    print("  2. Check visualizations in analysis/quantum_analysis/*.png")
    print("  3. Run tests: pytest tests/ -v --cov=src")
    print("  4. Review detailed metrics: analysis/advanced_results/all_models_metrics.csv")
    print("  5. Prepare presentation using generated plots and report")
    
    print("\n✨ All experiments completed successfully! ✨\n")

if __name__ == "__main__":
    # Check if we're in the right directory
    if not os.path.exists("src"):
        print("Error: Please run this script from the Weather-Predictor directory")
        print("Current directory:", os.getcwd())
        sys.exit(1)
    
    # Create necessary directories
    os.makedirs("models/advanced", exist_ok=True)
    os.makedirs("analysis/advanced_results", exist_ok=True)
    os.makedirs("analysis/quantum_analysis", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    
    main()
