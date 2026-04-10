"""
Fix PennyLane Compatibility Issue

This script fixes the version mismatch between PennyLane and PennyLane-Lightning.
"""
import subprocess
import sys

def run_command(cmd):
    """Run a command and print output."""
    print(f"Running: {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print(result.stderr)
    return result.returncode == 0

print("="*60)
print("  FIXING PENNYLANE COMPATIBILITY ISSUE")
print("="*60)

print("\nStep 1: Uninstalling incompatible versions...")
run_command("pip uninstall pennylane pennylane-lightning -y")

print("\nStep 2: Installing compatible versions...")
run_command("pip install pennylane==0.33.1 pennylane-lightning==0.33.1 autoray==0.6.12")

print("\nStep 3: Verifying installation...")
try:
    import pennylane as qml
    print(f"✓ PennyLane version: {qml.__version__}")
    
    # Test device creation
    dev = qml.device("lightning.qubit", wires=2)
    print(f"✓ Lightning device created successfully")
    
    print("\n" + "="*60)
    print("  ✓ FIX COMPLETE - PennyLane is working!")
    print("="*60)
    
except Exception as e:
    print(f"\n✗ Error: {e}")
    print("\nTrying alternative fix...")
    
    # Alternative: Use default.qubit instead
    print("\nInstalling default PennyLane device...")
    run_command("pip install pennylane==0.33.1")
    
    print("\nNote: If lightning still doesn't work, we'll use 'default.qubit' device")
    print("This is slower but will work correctly.")
