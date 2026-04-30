"""
MASTER EXECUTION SCRIPT
=======================
Runs the ENTIRE project pipeline from start to finish:
1. Train Classical Model
2. Train Pure Quantum Model
3. Train Hybrid Quantum Model
4. Evaluate All Models
5. Run Comprehensive Analysis
6. Run Advanced Analysis
7. Generate Tables and Insights

This script executes everything in the correct order.
Total runtime: ~30-45 minutes
"""

import os
import sys
import time
import subprocess
from datetime import datetime

def print_header(text):
    """Print formatted header"""
    print("\n" + "=" * 80)
    print(f"  {text}")
    print("=" * 80 + "\n")

def print_section(text):
    """Print formatted section"""
    print("\n" + "-" * 80)
    print(f"  {text}")
    print("-" * 80 + "\n")

def run_script(script_path, description, estimated_time):
    """Run a Python script and handle errors"""
    print_section(f"Running: {description}")
    print(f"Script: {script_path}")
    print(f"Estimated time: {estimated_time}")
    print()
    
    start_time = time.time()
    
    try:
        # Run the script
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=False,
            text=True,
            check=True
        )
        
        elapsed = time.time() - start_time
        print(f"\n✅ Completed in {elapsed:.1f} seconds")
        return True
        
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        print(f"\n❌ Failed after {elapsed:.1f} seconds")
        print(f"Error: {e}")
        return False
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"\n❌ Unexpected error after {elapsed:.1f} seconds")
        print(f"Error: {e}")
        return False

def check_data_exists():
    """Check if dataset exists"""
    print_section("Checking Prerequisites")
    
    data_path = 'data/weather_prediction_dataset.csv'
    if not os.path.exists(data_path):
        print(f"❌ ERROR: Dataset not found at {data_path}")
        print("\nPlease ensure the dataset is in the correct location.")
        return False
    
    print(f"✅ Dataset found: {data_path}")
    return True

def main():
    """Main execution function"""
    print_header("MASTER EXECUTION SCRIPT")
    print("This script will run the ENTIRE project pipeline:")
    print()
    print("PHASE 1: Model Training")
    print("  1. Train Classical Model (~10 seconds)")
    print("  2. Train Pure Quantum Model (~2-3 minutes)")
    print("  3. Train Hybrid Quantum Model (~3-4 minutes)")
    print()
    print("PHASE 2: Evaluation")
    print("  4. Evaluate All Models (~30 seconds)")
    print("  5. Visualize Results (~30 seconds)")
    print()
    print("PHASE 3: Comprehensive Analysis")
    print("  6. Run Comprehensive Analysis (~5-10 minutes)")
    print("  7. Run Advanced Analysis (~10-15 minutes)")
    print("  8. Generate Tables and Insights (~30 seconds)")
    print()
    print("TOTAL ESTIMATED TIME: 30-45 minutes")
    print()
    print("Press Ctrl+C to cancel, or wait 10 seconds to continue...")
    
    try:
        time.sleep(10)
    except KeyboardInterrupt:
        print("\n\n❌ Execution cancelled by user.")
        return
    
    overall_start = time.time()
    
    # Check prerequisites
    if not check_data_exists():
        print("\n❌ Prerequisites not met. Exiting.")
        return
    
    # Track success/failure
    results = {}
    
    # =========================================================================
    # PHASE 1: MODEL TRAINING
    # =========================================================================
    print_header("PHASE 1: MODEL TRAINING")
    
    # 1. Train Classical Model
    success = run_script(
        'src/classical/train_classical.py',
        'Train Classical Model (Gradient Boosting)',
        '~10 seconds'
    )
    results['Classical Training'] = success
    
    if not success:
        print("\n⚠️  Classical model training failed. Cannot continue.")
        return
    
    # 2. Train Pure Quantum Model
    success = run_script(
        'src/quantum/train_quantum.py',
        'Train Pure Quantum Model (PCA + Quantum Circuit)',
        '~2-3 minutes'
    )
    results['Pure Quantum Training'] = success
    
    if not success:
        print("\n⚠️  Pure quantum model training failed. Continuing anyway...")
    
    # 3. Train Hybrid Quantum Model
    success = run_script(
        'src/quantum/train_quantum_improved.py',
        'Train Hybrid Quantum Model (Top Features + Residual)',
        '~3-4 minutes'
    )
    results['Hybrid Quantum Training'] = success
    
    if not success:
        print("\n⚠️  Hybrid quantum model training failed. Continuing anyway...")
    
    # =========================================================================
    # PHASE 2: EVALUATION
    # =========================================================================
    print_header("PHASE 2: EVALUATION")
    
    # 4. Evaluate All Models
    success = run_script(
        'src/evaluate_all.py',
        'Evaluate All Models (Unified Evaluation)',
        '~30 seconds'
    )
    results['Model Evaluation'] = success
    
    # 5. Visualize Results
    success = run_script(
        'src/visualize_results.py',
        'Generate Basic Visualizations',
        '~30 seconds'
    )
    results['Basic Visualization'] = success
    
    # =========================================================================
    # PHASE 3: COMPREHENSIVE ANALYSIS
    # =========================================================================
    print_header("PHASE 3: COMPREHENSIVE ANALYSIS")
    
    # 6. Comprehensive Analysis
    success = run_script(
        'analysis/comprehensive_analysis.py',
        'Run Comprehensive Analysis (Metrics, Stats, Visualizations)',
        '~5-10 minutes'
    )
    results['Comprehensive Analysis'] = success
    
    # 7. Advanced Analysis
    success = run_script(
        'analysis/advanced_analysis.py',
        'Run Advanced Analysis (Ablation, Scalability, Robustness)',
        '~10-15 minutes'
    )
    results['Advanced Analysis'] = success
    
    # 8. Generate Tables
    success = run_script(
        'analysis/generate_tables.py',
        'Generate Comparison Tables and Key Insights',
        '~30 seconds'
    )
    results['Table Generation'] = success
    
    # =========================================================================
    # FINAL REPORT
    # =========================================================================
    overall_elapsed = time.time() - overall_start
    
    print_header("EXECUTION COMPLETE")
    
    print("RESULTS SUMMARY:")
    print()
    
    all_success = True
    for task, success in results.items():
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"  {task:.<50} {status}")
        if not success:
            all_success = False
    
    print()
    print(f"Total execution time: {overall_elapsed/60:.1f} minutes")
    print()
    
    if all_success:
        print("🎉 ALL TASKS COMPLETED SUCCESSFULLY!")
        print()
        print("Generated outputs:")
        print("  📁 models/ - Trained model files")
        print("  📁 results/ - Basic evaluation results")
        print("  📁 analysis/results/ - Comprehensive analysis visualizations")
        print("  📁 analysis/advanced_results/ - Advanced analysis outputs")
        print("  📁 analysis/tables/ - Comparison tables")
        print()
        print("Documentation:")
        print("  📄 analysis/RESEARCH_REPORT.md - Full research paper")
        print("  📄 analysis/EXECUTIVE_SUMMARY.md - Quick reference")
        print("  📄 analysis/KEY_INSIGHTS.md - Deep insights")
        print("  📄 analysis/VIVA_QUICK_REFERENCE.md - Viva defense guide")
        print()
        print("Next steps:")
        print("  1. Review all visualizations in analysis/results/")
        print("  2. Read analysis/EXECUTIVE_SUMMARY.md")
        print("  3. Study analysis/RESEARCH_REPORT.md")
        print("  4. Prepare for viva using analysis/VIVA_QUICK_REFERENCE.md")
        print()
        print("🚀 YOUR PROJECT IS READY FOR SUBMISSION!")
    else:
        print("⚠️  Some tasks failed. Please review the errors above.")
        print()
        print("Common issues:")
        print("  - Missing dependencies: pip install -r requirements.txt")
        print("  - Insufficient memory: Reduce dataset size in scripts")
        print("  - Path issues: Ensure you're running from project root")
    
    print()
    print("=" * 80)
    print("  Thank you for using the Master Execution Script!")
    print("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ Execution interrupted by user.")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
