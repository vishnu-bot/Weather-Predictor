# 🚀 QUICK START GUIDE

## Run Everything in One Command

This guide shows you how to execute the entire project pipeline from start to finish.

---

## ⚡ Super Quick Start (One Command)

```bash
# Run EVERYTHING (training + evaluation + analysis)
python run_everything.py
```

**What this does:**
1. ✅ Trains Classical Model (~10 seconds)
2. ✅ Trains Pure Quantum Model (~2-3 minutes)
3. ✅ Trains Hybrid Quantum Model (~3-4 minutes)
4. ✅ Evaluates all models (~30 seconds)
5. ✅ Generates basic visualizations (~30 seconds)
6. ✅ Runs comprehensive analysis (~5-10 minutes)
7. ✅ Runs advanced analysis (~10-15 minutes)
8. ✅ Generates tables and insights (~30 seconds)

**Total time:** 30-45 minutes

**Output:** 
- All trained models in `models/`
- All visualizations in `results/` and `analysis/results/`
- All tables in `analysis/tables/`
- Complete documentation in `analysis/`

---

## 📋 Prerequisites

### 1. Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Unix/Mac:
source venv/bin/activate

# Install all dependencies
pip install -r requirements.txt
```

### 2. Verify Dataset

Ensure `data/weather_prediction_dataset.csv` exists in the project directory.

---

## 🎯 Step-by-Step (If You Want Control)

### Phase 1: Train Models

```bash
# Train classical model (fast)
python src/classical/train_classical.py

# Train pure quantum model (slow)
python src/quantum/train_quantum.py

# Train hybrid quantum model (slow)
python src/quantum/train_quantum_improved.py
```

### Phase 2: Evaluate

```bash
# Evaluate all models
python src/evaluate_all.py

# Generate basic visualizations
python src/visualize_results.py
```

### Phase 3: Comprehensive Analysis

```bash
# Run all analyses at once
cd analysis
python run_all_analyses.py

# OR run individually:
python comprehensive_analysis.py    # Main analysis
python advanced_analysis.py         # Advanced analysis
python generate_tables.py           # Tables and insights
```

---

## 📊 What You Get

### Models (in `models/`)
- `classical_model.pkl` - Trained Gradient Boosting model
- `quantum_pure_model.pth` - Pure quantum model weights
- `quantum_model_improved.pth` - Hybrid quantum model weights
- Various preprocessor and scaler files

### Visualizations (11 total)
**Basic (in `results/`):**
- R² comparison bar chart
- Metrics comparison
- Prediction scatter plots
- Feature importance
- Data distribution

**Comprehensive (in `analysis/results/`):**
- Detailed metrics comparison (2×2 grid)
- Prediction scatter comparison (1×3 grid)
- Residual analysis (2×3 grid)
- Error distribution (1×3 grid)
- Computational efficiency
- Radar chart (multi-dimensional)

**Advanced (in `analysis/advanced_results/`):**
- Ablation study (residual connection impact)
- Scalability analysis
- Robustness testing
- Circuit depth analysis
- Feature importance comparison

### Tables (in `analysis/tables/`)
1. Performance metrics
2. Architecture comparison
3. Statistical tests
4. Residual statistics
5. Computational complexity
6. Advantages/disadvantages
7. Quantum advantage breakdown

### Documentation (in `analysis/`)
- **RESEARCH_REPORT.md** - Full 30+ page research paper
- **EXECUTIVE_SUMMARY.md** - 5-page quick reference
- **KEY_INSIGHTS.md** - Deep insights and findings
- **VIVA_QUICK_REFERENCE.md** - Viva defense cheat sheet
- **README.md** - Complete usage guide

---

## 🎓 After Running Everything

### 1. Review Outputs
```bash
# Check visualizations
start analysis/results/  # Windows
open analysis/results/   # Mac
xdg-open analysis/results/  # Linux

# Check tables
cd analysis/tables
dir  # Windows
ls   # Unix/Mac
```

### 2. Read Documentation
Start with these in order:
1. `analysis/EXECUTIVE_SUMMARY.md` (5 minutes)
2. `analysis/RESEARCH_REPORT.md` (1 hour)
3. `analysis/KEY_INSIGHTS.md` (30 minutes)
4. `analysis/VIVA_QUICK_REFERENCE.md` (15 minutes)

### 3. Prepare Your Deliverables

**For Final Year Project:**
- Use `RESEARCH_REPORT.md` as template
- Insert visualizations as figures
- Include tables in results section

**For Presentation:**
- Use `EXECUTIVE_SUMMARY.md` for slides
- Show 3-4 key visualizations
- Highlight main findings

**For Viva Defense:**
- Study `VIVA_QUICK_REFERENCE.md`
- Memorize key numbers
- Practice Q&A

---

## 🐛 Troubleshooting

### Issue: "Module not found"
**Solution:**
```bash
pip install -r requirements.txt
```

### Issue: "Dataset not found"
**Solution:**
Ensure `data/weather_prediction_dataset.csv` exists

### Issue: "Out of memory"
**Solution:**
Reduce dataset size in scripts (change 500 to 200)

### Issue: Scripts running slowly
**Solution:**
This is normal for quantum simulation. Pure and hybrid quantum models take 2-4 minutes each.

### Issue: "Model not found" in analysis
**Solution:**
Train models first:
```bash
python src/classical/train_classical.py
python src/quantum/train_quantum.py
python src/quantum/train_quantum_improved.py
```

---

## ⏱️ Time Estimates

| Task | Time |
|------|------|
| Classical training | ~10 seconds |
| Pure quantum training | ~2-3 minutes |
| Hybrid quantum training | ~3-4 minutes |
| Evaluation | ~30 seconds |
| Basic visualization | ~30 seconds |
| Comprehensive analysis | ~5-10 minutes |
| Advanced analysis | ~10-15 minutes |
| Table generation | ~30 seconds |
| **TOTAL** | **30-45 minutes** |

---

## 💻 System Requirements

**Minimum:**
- CPU: Any modern processor
- RAM: 8GB
- Storage: 1GB free space
- Python: 3.8+

**Recommended:**
- CPU: Multi-core processor
- RAM: 16GB
- Storage: 2GB free space
- Python: 3.10+

**Note:** GPU is NOT required. Quantum simulation runs on CPU.

---

## 📞 Need Help?

1. Check `analysis/README.md` for detailed instructions
2. Review error messages carefully
3. Ensure all dependencies are installed
4. Verify dataset exists
5. Check you're running from project root directory

---

## ✅ Success Checklist

After running `python run_everything.py`, verify:

- [ ] `models/` directory contains 10+ files
- [ ] `results/` directory contains 5+ PNG files
- [ ] `analysis/results/` directory contains 6+ PNG files
- [ ] `analysis/advanced_results/` directory contains 5+ PNG files
- [ ] `analysis/tables/` directory contains 7 CSV files
- [ ] All documentation files exist in `analysis/`
- [ ] Console shows "ALL TASKS COMPLETED SUCCESSFULLY"

---

## 🎉 You're Done!

Your project is now complete with:
- ✅ All models trained
- ✅ All evaluations performed
- ✅ All visualizations generated
- ✅ All tables created
- ✅ All documentation written

**Next steps:**
1. Review all outputs
2. Read documentation
3. Prepare your report
4. Study for viva defense

**Your project is ready to be one of the best of 2026!** 🚀

---

## 📚 Quick Reference

**Run everything:**
```bash
python run_everything.py
```

**Run just analysis:**
```bash
cd analysis
python run_all_analyses.py
```

**Read documentation:**
```bash
# Start here
analysis/EXECUTIVE_SUMMARY.md

# Then read
analysis/RESEARCH_REPORT.md
```

**Check outputs:**
```bash
# Visualizations
analysis/results/
analysis/advanced_results/

# Tables
analysis/tables/

# Metrics
results/metrics.csv
analysis/results/comprehensive_metrics.csv
```

---

**Last Updated:** 2025  
**Version:** 1.0  
**Status:** Ready to Use

---

*This quick start guide gets you from zero to complete analysis in 30-45 minutes!*
