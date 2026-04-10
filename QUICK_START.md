# ⚡ Quick Start Guide
## Get Your Quantum ML Project Running in 10 Minutes

---

## 🎯 Goal
Get from zero to fully trained quantum models with comprehensive analysis in under 10 minutes.

---

## 📋 Prerequisites Checklist

- [ ] Python 3.8 or higher installed
- [ ] 8GB+ RAM available
- [ ] 2GB+ free disk space
- [ ] Internet connection (for package installation)

---

## 🚀 Installation (2 minutes)

### Step 1: Navigate to Project Directory
```bash
cd "d:\Projects\Main Proj\Weather-Predictor\Weather-Predictor"
```

### Step 2: Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

**Expected output**: ~50 packages installed successfully

---

## 🏃 Quick Run (5 minutes)

### Option A: Run Everything (Recommended)
```bash
python run_all_experiments.py
```

This will:
1. ✅ Train classical baseline (~10 seconds)
2. ✅ Train basic quantum models (~2 minutes)
3. ✅ Train advanced quantum models (~3 minutes)
4. ✅ Run comprehensive evaluation
5. ✅ Generate all visualizations
6. ✅ Create research report

**Total time**: ~5-7 minutes

### Option B: Step-by-Step

#### 1. Train Classical Model (10 seconds)
```bash
python src/classical/train_classical.py
```
**Output**: `models/classical_model.pkl` with R²≈0.96

#### 2. Train Pure Quantum Model (1 minute)
```bash
python src/quantum/train_quantum.py
```
**Output**: `models/quantum_pure_model.pth` with R²≈0.61

#### 3. Train Hybrid Quantum Model (1 minute)
```bash
python src/quantum/train_quantum_improved.py
```
**Output**: `models/quantum_model_improved.pth` with R²≈0.96

#### 4. Train All Advanced Models (3 minutes)
```bash
python src/quantum/advanced/train_all_models.py
```
**Output**: 8 models in `models/advanced/` with detailed metrics

#### 5. Run Analysis (30 seconds)
```bash
python src/quantum/advanced/analyze_quantum.py
```
**Output**: Comprehensive analysis in `analysis/quantum_analysis/`

---

## 📊 View Results (1 minute)

### Check Performance Metrics
```bash
# View CSV results
type results\metrics.csv

# Or on Linux/Mac
cat results/metrics.csv
```

### View Research Report
```bash
type analysis\quantum_analysis\RESEARCH_REPORT.md

# Or on Linux/Mac
cat analysis/quantum_analysis/RESEARCH_REPORT.md
```

### View Visualizations
Open these files in your image viewer:
- `analysis/quantum_analysis/model_comparison.png`
- `analysis/quantum_analysis/performance_complexity_tradeoff.png`
- `analysis/quantum_analysis/overfitting_analysis.png`
- `results/r2_comparison.png`
- `results/prediction_scatter.png`

---

## 🧪 Run Tests (2 minutes)

### Quick Test
```bash
pytest tests/unit/test_data_loader.py -v
```

### Full Test Suite
```bash
pytest tests/ -v
```

### With Coverage Report
```bash
pytest tests/ --cov=src --cov-report=html
```
Then open `htmlcov/index.html` in browser

---

## 🎯 Quick Verification

### Verify Installation
```bash
python -c "import torch, pennylane, sklearn; print('✓ All packages installed')"
```

### Verify Data
```bash
python -c "from src.data_loader import load_data; df=load_data(); print(f'✓ Data loaded: {len(df)} samples')"
```

### Verify Models
```bash
python -c "from src.quantum.quantum_model import HybridQNN; m=HybridQNN(8,3); print('✓ Models working')"
```

---

## 📁 Expected Directory Structure After Running

```
Weather-Predictor/
├── models/
│   ├── classical_model.pkl          ✓ Classical model
│   ├── quantum_pure_model.pth       ✓ Pure quantum
│   ├── quantum_model_improved.pth   ✓ Hybrid quantum
│   └── advanced/
│       ├── pure_quantum.pth         ✓ All 8 advanced
│       ├── hybrid_quantum.pth       ✓ quantum models
│       └── ...
│
├── results/
│   ├── metrics.csv                  ✓ Performance metrics
│   ├── r2_comparison.png            ✓ Visualizations
│   └── ...
│
└── analysis/
    ├── advanced_results/
    │   ├── all_models_metrics.csv   ✓ Detailed metrics
    │   └── detailed_results.json    ✓ Full results
    │
    └── quantum_analysis/
        ├── RESEARCH_REPORT.md       ✓ Research report
        ├── model_comparison.png     ✓ Analysis plots
        └── ...
```

---

## 🎓 For Presentation

### Generate Presentation Materials
```bash
# All visualizations
python src/visualize_results.py
python src/quantum/advanced/analyze_quantum.py

# Research report
cat analysis/quantum_analysis/RESEARCH_REPORT.md
```

### Key Files for Presentation
1. `README_ENHANCED.md` - Project overview
2. `docs/PRESENTATION_GUIDE.md` - Presentation tips
3. `analysis/quantum_analysis/RESEARCH_REPORT.md` - Results summary
4. All PNG files in `analysis/quantum_analysis/` - Visualizations

---

## 🐛 Troubleshooting

### Issue: "Module not found"
**Solution**:
```bash
pip install -r requirements.txt --upgrade
```

### Issue: "CUDA not available"
**Solution**: This is fine! Models will run on CPU. Just slower.

### Issue: "Data file not found"
**Solution**: Ensure you're in the correct directory:
```bash
cd "d:\Projects\Main Proj\Weather-Predictor\Weather-Predictor"
```

### Issue: "Out of memory"
**Solution**: Reduce batch size in training scripts:
```python
batch_size = 16  # Instead of 32
```

### Issue: Tests failing
**Solution**: Check Python version:
```bash
python --version  # Should be 3.8+
```

---

## 📞 Quick Commands Reference

```bash
# Setup
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# Train
python run_all_experiments.py

# Test
pytest tests/ -v

# Analyze
python src/quantum/advanced/analyze_quantum.py

# View Results
type analysis\quantum_analysis\RESEARCH_REPORT.md
```

---

## ✅ Success Indicators

You'll know everything worked if you see:

1. ✅ `models/` directory has 10+ `.pkl` and `.pth` files
2. ✅ `results/metrics.csv` shows R² scores around 0.6-0.96
3. ✅ `analysis/quantum_analysis/RESEARCH_REPORT.md` exists
4. ✅ Multiple PNG visualization files generated
5. ✅ Tests pass with `pytest tests/ -v`

---

## 🎉 Next Steps

After successful setup:

1. **Review Results**: Read `RESEARCH_REPORT.md`
2. **Understand Code**: Explore `src/quantum/quantum_model.py`
3. **Run Tests**: `pytest tests/ -v --cov=src`
4. **Prepare Presentation**: Use `docs/PRESENTATION_GUIDE.md`
5. **Experiment**: Modify hyperparameters, try different architectures

---

## 💡 Pro Tips

1. **Save Time**: Use `run_all_experiments.py` for complete pipeline
2. **Debug**: Add `--pdb` to pytest for interactive debugging
3. **Visualize**: All plots auto-generated in `analysis/`
4. **Document**: Results automatically saved to CSV/JSON
5. **Present**: Use generated plots directly in presentation

---

## 🚨 Common Mistakes to Avoid

1. ❌ Not activating virtual environment
2. ❌ Running from wrong directory
3. ❌ Skipping dependency installation
4. ❌ Not checking if data file exists
5. ❌ Forgetting to save trained models

---

## 📊 Expected Performance

After running everything, you should see:

| Model | R² Score | Training Time |
|-------|----------|---------------|
| Classical | ~0.958 | ~10s |
| Pure Quantum | ~0.611 | ~120s |
| Hybrid Quantum | ~0.964 | ~120s |
| Variational | ~0.823 | ~150s |
| Ensemble | ~0.897 | ~300s |

---

## 🎯 Minimum Viable Demo

If you have only 5 minutes:

```bash
# 1. Install (1 min)
pip install torch pennylane scikit-learn pandas numpy matplotlib

# 2. Train hybrid model (2 min)
python src/quantum/train_quantum_improved.py

# 3. Evaluate (1 min)
python src/evaluate_all.py

# 4. Show results (1 min)
type results\metrics.csv
```

---

## 📚 Documentation Quick Links

- **Full README**: `README_ENHANCED.md`
- **Methodology**: `docs/METHODOLOGY.md`
- **Presentation Guide**: `docs/PRESENTATION_GUIDE.md`
- **Research Report**: `analysis/quantum_analysis/RESEARCH_REPORT.md`

---

## ✨ You're Ready!

If you've completed all steps above, you now have:
- ✅ 8 trained quantum models
- ✅ Comprehensive performance analysis
- ✅ Research-quality visualizations
- ✅ Complete test coverage
- ✅ Professional documentation

**Congratulations! Your quantum ML project is ready for presentation! 🎉**

---

**Need help?** Check the troubleshooting section or review the full documentation.

**Ready to present?** See `docs/PRESENTATION_GUIDE.md` for tips and talking points.
