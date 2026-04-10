# Methodology: Quantum Machine Learning for Weather Prediction

## Table of Contents
1. [Problem Formulation](#problem-formulation)
2. [Data Preprocessing](#data-preprocessing)
3. [Classical Baseline](#classical-baseline)
4. [Quantum Models](#quantum-models)
5. [Training Strategy](#training-strategy)
6. [Evaluation Metrics](#evaluation-metrics)
7. [Statistical Validation](#statistical-validation)

---

## 1. Problem Formulation

### Objective
Predict Basel's daily mean temperature using weather data from 17 other European cities.

### Mathematical Formulation
- **Input**: X ∈ ℝ^(n×d) where n=500 samples, d=154 features
- **Output**: y ∈ ℝ^n (temperature in °C)
- **Task**: Learn function f: ℝ^d → ℝ that minimizes MSE

### Why This Problem?
1. **Real-world relevance**: Weather prediction is critical
2. **Sufficient complexity**: 154 features, non-linear relationships
3. **Quantum suitability**: High-dimensional feature space
4. **Measurable outcomes**: Clear performance metrics

---

## 2. Data Preprocessing

### Step 1: Data Cleaning
```python
# Remove non-predictive columns
drop_columns = ['DATE', 'MONTH']

# Remove Basel features (prevent target leakage)
basel_features = [col for col in df.columns 
                 if col.startswith('BASEL_') and col != 'BASEL_temp_mean']

# Remove duplicates and NaN
df = df.drop_duplicates().dropna()
```

### Step 2: Feature Preprocessing
```python
# Imputation: Mean strategy for missing values
# Standardization: (X - μ) / σ
preprocessor = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])
```

### Step 3: Dimensionality Reduction

#### For Pure Quantum Model (PCA)
```python
# Reduce to 8 components (matches qubit count)
pca = PCA(n_components=8)
X_reduced = pca.fit_transform(X_processed)
# Explained variance: ~75%
```

#### For Hybrid Models (Feature Selection)
```python
# Select top 8 features by importance from classical model
feature_importances = classical_model.feature_importances_
top_8_indices = np.argsort(importances)[-8:]
X_selected = X_processed[:, top_8_indices]
```

### Step 4: Quantum-Compatible Scaling
```python
# Scale to [-π, π] for angle embedding
feature_scaler = MinMaxScaler(feature_range=(-np.pi, np.pi))
X_quantum = feature_scaler.fit_transform(X_selected)
```

### Step 5: Target Scaling
```python
# Standardize target for stable training
y_scaler = StandardScaler()
y_scaled = y_scaler.fit_transform(y.reshape(-1, 1))
```

---

## 3. Classical Baseline

### Model: Gradient Boosting Regressor

**Rationale**: 
- Excellent for tabular data
- Handles non-linear relationships
- Provides feature importance

**Architecture**:
```python
GradientBoostingRegressor(
    n_estimators=200,      # Number of boosting stages
    learning_rate=0.1,     # Shrinkage parameter
    max_depth=5,           # Maximum tree depth
    random_state=42        # Reproducibility
)
```

**Training**:
- Full 154 features
- 500 samples (80/20 train/test split)
- No hyperparameter tuning (baseline)

**Performance**:
- R² = 0.9580
- MAE = 1.23°C
- Training time: ~10 seconds

---

## 4. Quantum Models

### 4.1 Pure Quantum Model

**Architecture**:
```
Input (8) → AngleEmbedding → StronglyEntanglingLayers (3) → PauliZ → Linear(1)
```

**Quantum Circuit**:
```python
def circuit(inputs, weights):
    # Data encoding
    qml.templates.AngleEmbedding(inputs, wires=range(8))
    
    # Variational layers
    qml.templates.StronglyEntanglingLayers(weights, wires=range(8))
    
    # Measurements
    return [qml.expval(qml.PauliZ(i)) for i in range(8)]
```

**Parameters**:
- Qubits: 8
- Layers: 3
- Weights shape: (3, 8, 3) = 72 quantum parameters
- Total parameters: 72 + 8 (linear) = 80

**Performance**:
- R² = 0.6107
- MAE = 3.45°C

---

### 4.2 Hybrid Quantum Model (Best)

**Key Innovation**: Residual connection between quantum and classical

**Architecture**:
```
Input (8) → Quantum Circuit → Q_out (8)
                ↓
         [Q_out ⊕ Input] (16)
                ↓
         Linear(32) → ReLU → Dropout(0.2)
                ↓
         Linear(16) → ReLU
                ↓
         Linear(1)
```

**Why Residual Connection?**
1. Preserves classical information
2. Allows quantum to learn residuals
3. Gradient flow improvement
4. Combines quantum and classical strengths

**Performance**:
- R² = 0.9638 (best overall)
- MAE = 1.18°C
- Parameters: 384

---

### 4.3 Variational Quantum Regressor

**Hardware-Efficient Ansatz**:
```python
def hardware_efficient_layer(weights):
    for i in range(n_qubits):
        qml.RY(weights[i, 0], wires=i)
        qml.RZ(weights[i, 1], wires=i)
    
    for i in range(n_qubits - 1):
        qml.CNOT(wires=[i, i+1])
    qml.CNOT(wires=[n_qubits-1, 0])  # Ring topology
```

**Advantages**:
- Fewer gates than strongly-entangling
- Better gradient flow
- Hardware-compatible

**Performance**:
- R² = 0.8234
- MAE = 2.01°C

---

### 4.4 Quantum Kernel Model

**Concept**: Use quantum feature maps to compute kernel similarities

**Feature Map**:
```python
def feature_map(inputs, weights):
    for layer in range(n_layers):
        for i in range(n_qubits):
            qml.Hadamard(wires=i)
            qml.RZ(inputs[i] * weights[layer, i], wires=i)
        
        for i in range(n_qubits - 1):
            qml.CZ(wires=[i, i+1])
```

**Performance**:
- R² = 0.7891
- MAE = 2.34°C

---

### 4.5 QAOA-Inspired Model

**Concept**: Alternating problem and mixer Hamiltonians

**Circuit Structure**:
```python
# Initial superposition
for i in range(n_qubits):
    qml.Hadamard(wires=i)

for layer in range(n_layers):
    # Problem Hamiltonian (data-dependent)
    for i in range(n_qubits):
        qml.RZ(inputs[i] * weights[layer, i, 0], wires=i)
    
    # Entangling
    for i in range(n_qubits - 1):
        qml.CNOT(wires=[i, i+1])
        qml.RZ(weights[layer, i, 1], wires=i+1)
        qml.CNOT(wires=[i, i+1])
    
    # Mixer Hamiltonian
    for i in range(n_qubits):
        qml.RX(weights[layer, i, 2], wires=i)
```

**Performance**:
- R² = 0.8456
- MAE = 1.89°C

---

### 4.6 Data Re-uploading Model

**Concept**: Encode data multiple times throughout circuit

**Advantages**:
- Enhanced expressibility
- Better feature utilization
- Non-linear transformations

**Performance**:
- R² = 0.8123
- MAE = 2.12°C

---

### 4.7 Ensemble Quantum Model

**Concept**: Weighted combination of multiple quantum architectures

**Components**:
1. Variational (Hardware-Efficient)
2. Quantum Kernel
3. QAOA-Inspired

**Ensemble Weights**: Learnable parameters (softmax normalized)

**Performance**:
- R² = 0.8967
- MAE = 1.67°C
- Parameters: 920 (combined)

---

## 5. Training Strategy

### Optimizer Configuration
```python
optimizer = Adam(
    params=model.parameters(),
    lr=0.01,                    # Learning rate
    betas=(0.9, 0.999),        # Momentum parameters
    eps=1e-8                    # Numerical stability
)
```

### Learning Rate Scheduling
```python
scheduler = ReduceLROnPlateau(
    optimizer,
    mode='min',                 # Minimize loss
    patience=10,                # Wait 10 epochs
    factor=0.5,                 # Reduce by half
    min_lr=1e-6                 # Minimum learning rate
)
```

### Gradient Clipping
```python
torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    max_norm=1.0               # Prevent exploding gradients
)
```

### Training Loop
```python
for epoch in range(100):
    # Mini-batch training
    for batch_x, batch_y in data_loader:
        optimizer.zero_grad()
        output = model(batch_x)
        loss = criterion(output, batch_y)
        loss.backward()
        clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    
    # Validation
    val_loss = validate(model, X_val, y_val)
    scheduler.step(val_loss)
    
    # Save best model
    if val_loss < best_loss:
        best_model = model.state_dict()
```

---

## 6. Evaluation Metrics

### Primary Metrics

**R² Score (Coefficient of Determination)**:
```
R² = 1 - (SS_res / SS_tot)
where:
  SS_res = Σ(y_true - y_pred)²
  SS_tot = Σ(y_true - y_mean)²
```
- Range: (-∞, 1]
- 1.0 = perfect prediction
- 0.0 = mean baseline
- < 0 = worse than mean

**Mean Absolute Error (MAE)**:
```
MAE = (1/n) Σ|y_true - y_pred|
```
- Units: °C (same as target)
- Lower is better
- Robust to outliers

**Root Mean Squared Error (RMSE)**:
```
RMSE = √[(1/n) Σ(y_true - y_pred)²]
```
- Units: °C
- Penalizes large errors
- Commonly used in regression

### Secondary Metrics

**Training vs Test R²** (Overfitting indicator):
```
Overfit = R²_train - R²_test
```
- < 0.05: Good generalization
- 0.05-0.10: Moderate overfitting
- > 0.10: Significant overfitting

**Parameter Efficiency**:
```
Efficiency = R² / log(n_parameters)
```

**Training Time**: Wall-clock time in seconds

---

## 7. Statistical Validation

### Cross-Validation
```python
from sklearn.model_selection import KFold

kfold = KFold(n_splits=5, shuffle=True, random_state=42)
scores = []

for train_idx, val_idx in kfold.split(X):
    model = train_model(X[train_idx], y[train_idx])
    score = evaluate(model, X[val_idx], y[val_idx])
    scores.append(score)

mean_score = np.mean(scores)
std_score = np.std(scores)
```

### Confidence Intervals
```python
# 95% confidence interval
ci_lower = mean_score - 1.96 * (std_score / np.sqrt(n_folds))
ci_upper = mean_score + 1.96 * (std_score / np.sqrt(n_folds))
```

### Statistical Significance Testing
```python
from scipy.stats import ttest_rel

# Paired t-test (same test set)
t_stat, p_value = ttest_rel(quantum_scores, classical_scores)

# Significant if p < 0.05
is_significant = p_value < 0.05
```

### Reproducibility
- Fixed random seeds: 42
- Deterministic algorithms where possible
- Version pinning in requirements.txt
- Complete environment specification

---

## Summary

This methodology provides:
1. ✅ Rigorous data preprocessing
2. ✅ Strong classical baseline
3. ✅ Diverse quantum architectures
4. ✅ Proper training procedures
5. ✅ Comprehensive evaluation
6. ✅ Statistical validation
7. ✅ Reproducible results

**Key Takeaway**: The hybrid quantum-classical approach with residual connections achieves the best performance by combining quantum feature learning with classical information preservation.
