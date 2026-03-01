# Quantum vs Classical Weather Temperature Prediction

A comparative study of Classical Machine Learning and Quantum Machine Learning for weather temperature prediction, built as a final year research project.

## Research Objective

Investigate whether Quantum Machine Learning (QML) techniques can match or outperform classical ML models for predicting daily mean temperature — and understand the current limitations of quantum approaches.

## The 3 Models

| # | Model | Approach | Features | R² Score |
|---|-------|----------|----------|----------|
| 1 | **Classical (Full)** | Gradient Boosting | All ~154 features | **0.9580** |
| 2 | **Pure Quantum** | Quantum Circuit + Linear | 8 PCA components | 0.6107 |
| 3 | **Hybrid Quantum** | Quantum + Residual Skip | Top 8 important features | **0.9638** |

## Key Findings

- **Classical ML** achieves excellent accuracy (~96%) with Gradient Boosting on this dataset.
- **Pure Quantum** achieves R²=0.61 — significantly better than the crop yield predecessor, showing quantum circuits can learn meaningful weather correlations.
- **Hybrid Quantum** with a residual connection achieves the **best score** (R²=0.964), slightly outperforming the classical model.
- The **residual connection** was the key architectural innovation that boosted quantum model performance from ~0.61 to ~0.96.

## Tech Stack

- **Quantum ML**: [PennyLane](https://pennylane.ai/) (quantum circuits), PennyLane-Lightning (high-performance simulator)
- **Classical ML**: scikit-learn (Gradient Boosting Regressor)
- **Deep Learning**: PyTorch (hybrid neural network training)
- **Data**: pandas, numpy, scikit-learn (preprocessing, PCA)
- **Visualization**: matplotlib, seaborn

## Project Structure

```
├── data/
│   └── weather_prediction_dataset.csv  # Dataset (3,654 daily records)
├── models/                             # Saved model weights & preprocessors
├── results/                            # Evaluation metrics & plots
│   ├── metrics.csv                     # All model metrics
│   ├── r2_comparison.png               # R² bar chart
│   ├── metrics_comparison.png          # R², MAE, RMSE comparison
│   ├── prediction_scatter.png          # Actual vs Predicted (1×3 grid)
│   ├── feature_importance.png          # Top 10 features
│   └── data_distribution.png           # Temperature distribution
├── src/
│   ├── data_loader.py                  # Data loading & cleaning
│   ├── preprocessing.py                # Feature preprocessing pipeline
│   ├── evaluate_all.py                 # Unified 3-model evaluation
│   ├── visualize_results.py            # Research-quality visualizations
│   ├── classical/
│   │   ├── classical_model.py          # GBR model builder
│   │   ├── train_classical.py          # Model 1: Classical (Full)
│   │   ├── analyze_features.py         # Feature importance analysis
│   │   └── predict_classical.py        # Classical prediction
│   └── quantum/
│       ├── quantum_model.py            # PureQuantumModel + HybridQNN
│       ├── train_quantum.py            # Model 2: Pure Quantum (PCA)
│       ├── train_quantum_improved.py   # Model 3: Hybrid Quantum
│       └── predict_quantum.py          # Quantum prediction
└── README.md
```

## Quick Start

### Setup
```bash
python -m venv venv
source venv/bin/activate
pip install torch pennylane pennylane-lightning pandas numpy scikit-learn joblib matplotlib seaborn
pip install 'autoray==0.6.12'   # Pin for PennyLane compatibility
```

### Train All Models
```bash
# Classical model (fast, ~10 seconds)
python src/classical/train_classical.py

# Quantum models (slower, ~2 minutes each on simulator)
python src/quantum/train_quantum.py
python src/quantum/train_quantum_improved.py
```

### Evaluate & Visualize
```bash
python src/evaluate_all.py          # Prints metrics + saves CSV
python src/visualize_results.py     # Generates 5 research plots
```

## Dataset

The dataset contains **3,654 daily weather records** from 18 European cities (2000–2009) with features:
- **Weather Variables**: Cloud cover, humidity, pressure, global radiation, precipitation, sunshine, wind speed, wind gust
- **Temperature**: Mean, min, max per city
- **Cities**: Basel, Budapest, De Bilt, Dresden, Düsseldorf, Heathrow, Kassel, Ljubljana, Maastricht, Malmö, Montélimar, München, Oslo, Perpignan, Roma, Sonnblick, Stockholm, Tours
- **Target**: `BASEL_temp_mean` — Basel's daily mean temperature (°C)

Training uses a **500-row subsample** for consistency between classical and quantum models.

## Acknowledgments

- [PennyLane](https://pennylane.ai/) — Quantum machine learning framework
- [PyTorch](https://pytorch.org/) — Deep learning backend
- [scikit-learn](https://scikit-learn.org/) — Classical ML and preprocessing
