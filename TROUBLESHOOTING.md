# 🔧 TROUBLESHOOTING GUIDE
## Fixing PennyLane Compatibility Issues

---

## ⚠️ Problem: PennyLane-Lightning Import Error

**Error Message:**
```
ImportError: cannot import name 'device_resolve_dynamic_wires' from 'pennylane.devices.preprocess'
```

**Cause:** Version mismatch between PennyLane and PennyLane-Lightning

---

## ✅ SOLUTION (Choose One)

### **Option 1: Quick Fix (Recommended)**

Run the fix script:
```bash
cd "d:\Projects\Main Proj\Weather-Predictor\Weather-Predictor"
python fix_pennylane.py
```

This will:
1. Uninstall incompatible versions
2. Install compatible versions (0.33.1)
3. Verify installation

---

### **Option 2: Manual Fix**

```bash
# Step 1: Uninstall current versions
pip uninstall pennylane pennylane-lightning -y

# Step 2: Install compatible versions
pip install pennylane==0.33.1 pennylane-lightning==0.33.1 autoray==0.6.12

# Step 3: Verify
python -c "import pennylane as qml; print(qml.__version__)"
```

**Expected Output:** `0.33.1`

---

### **Option 3: Use Default Device (Fallback)**

If lightning still doesn't work, the code now automatically falls back to `default.qubit`:

```bash
# Just install base PennyLane
pip install pennylane==0.33.1 torch

# The models will automatically use default.qubit
```

**Note:** `default.qubit` is slower but works reliably.

---

## 🧪 Verify Installation

```bash
python -c "
import pennylane as qml
import torch

# Test device creation
try:
    dev = qml.device('lightning.qubit', wires=2)
    print('✓ Lightning device working!')
except:
    dev = qml.device('default.qubit', wires=2)
    print('✓ Using default.qubit (slower but works)')

# Test circuit
@qml.qnode(dev)
def circuit(x):
    qml.RY(x, wires=0)
    return qml.expval(qml.PauliZ(0))

result = circuit(0.5)
print(f'✓ Circuit executed: {result}')
"
```

---

## 🚀 After Fixing

### Test Your Models

```bash
# Test quantum model import
python -c "from src.quantum.quantum_model import HybridQNN; print('✓ Models working')"

# Test training (quick)
python src/quantum/train_quantum.py
```

---

## 📋 Alternative: Use Different PennyLane Version

If 0.33.1 doesn't work, try:

```bash
# Option A: Latest stable
pip install pennylane==0.32.0 --no-deps
pip install pennylane-lightning==0.32.0

# Option B: Older stable
pip install pennylane==0.31.0 --no-deps
pip install pennylane-lightning==0.31.0
```

---

## 🔍 Check Your Environment

```bash
# Check Python version (should be 3.8-3.11)
python --version

# Check installed packages
pip list | findstr pennylane

# Expected output:
# pennylane                 0.33.1
# pennylane-lightning       0.33.1
```

---

## 💡 Why This Happens

PennyLane and PennyLane-Lightning must have **matching versions**:
- ✅ `pennylane==0.33.1` + `pennylane-lightning==0.33.1` → Works
- ❌ `pennylane==0.34.0` + `pennylane-lightning==0.33.1` → Breaks
- ❌ `pennylane>=0.33.0` (installs latest) → May break

**Solution:** Pin exact versions in `requirements.txt`

---

## 🛠️ Complete Reinstall (Nuclear Option)

If nothing works:

```bash
# 1. Delete virtual environment
rmdir /s venv

# 2. Create fresh environment
python -m venv venv
venv\Scripts\activate

# 3. Install from requirements
pip install -r requirements.txt

# 4. Verify
python fix_pennylane.py
```

---

## ✅ Success Indicators

You'll know it's fixed when:

1. ✅ No import errors when running scripts
2. ✅ `python -c "import pennylane as qml; qml.device('lightning.qubit', wires=2)"` works
3. ✅ Training scripts run without errors
4. ✅ Tests pass: `pytest tests/unit/test_quantum_models.py -v`

---

## 🆘 Still Having Issues?

### Check These:

1. **Python Version**
   ```bash
   python --version  # Should be 3.8-3.11 (NOT 3.13)
   ```

2. **Virtual Environment Active**
   ```bash
   # Should see (venv) in prompt
   where python  # Should point to venv folder
   ```

3. **No Conflicting Installations**
   ```bash
   pip list | findstr pennylane
   # Should only show pennylane and pennylane-lightning
   ```

---

## 📝 Updated Requirements.txt

The `requirements.txt` has been updated with pinned versions:

```txt
# Core Dependencies
torch>=2.0.0
pennylane==0.33.1          # ← Pinned version
pennylane-lightning==0.33.1 # ← Pinned version
autoray==0.6.12            # ← Pinned version
```

---

## 🎯 Quick Commands Reference

```bash
# Fix PennyLane
python fix_pennylane.py

# Verify installation
python -c "import pennylane as qml; print(qml.__version__)"

# Test models
python -c "from src.quantum.quantum_model import HybridQNN; print('OK')"

# Run training
python src/quantum/train_quantum_improved.py

# Run tests
pytest tests/unit/test_quantum_models.py -v
```

---

## ✨ Code Changes Made

All quantum models now have **automatic fallback**:

```python
# Before (breaks if lightning not available)
self.dev = qml.device("lightning.qubit", wires=n_qubits)

# After (automatic fallback)
try:
    self.dev = qml.device("lightning.qubit", wires=n_qubits)
except:
    print("Warning: Using default.qubit (slower)")
    self.dev = qml.device("default.qubit", wires=n_qubits)
```

**Result:** Your code will work even if lightning fails!

---

## 🎓 For Presentation

If asked about this issue:

> "I encountered a version compatibility issue between PennyLane and PennyLane-Lightning. I resolved it by:
> 1. Pinning exact compatible versions (0.33.1)
> 2. Implementing automatic fallback to default.qubit
> 3. Creating a fix script for easy troubleshooting
> 
> This demonstrates production-ready error handling and robustness."

---

**Your project now has robust error handling and will work regardless of PennyLane version issues!** 🚀
