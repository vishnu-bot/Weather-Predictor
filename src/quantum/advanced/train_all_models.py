"""
Comprehensive Training Script for All Quantum Models.

Trains and evaluates:
1. Pure Quantum Model
2. Hybrid Quantum Model
3. Variational Quantum Regressor
4. Quantum Kernel Model
5. QAOA-Inspired Model
6. Data Re-uploading Model
7. Ensemble Quantum Model

Includes detailed logging, checkpointing, and analysis.
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib
import os
import sys
import time
import json
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from data_loader import load_data, clean_data, TARGET_COLUMN
from preprocessing import get_preprocessor
from quantum.quantum_model import PureQuantumModel, HybridQNN
from quantum.advanced.advanced_models import (
    VariationalQuantumRegressor, QuantumKernelModel,
    QAOAInspiredModel, DataReuploadingModel, EnsembleQuantumModel
)


class QuantumModelTrainer:
    """Unified trainer for all quantum models."""
    
    def __init__(self, model_name, model, X_train, y_train, X_test, y_test,
                 lr=0.01, epochs=100, batch_size=16):
        self.model_name = model_name
        self.model = model
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=10, factor=0.5
        )
        
        self.train_losses = []
        self.val_losses = []
        self.best_loss = float('inf')
        self.best_model_state = None
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        n_samples = self.X_train.shape[0]
        permutation = torch.randperm(n_samples)
        epoch_loss = 0
        n_batches = 0
        
        for i in range(0, n_samples, self.batch_size):
            idx = permutation[i:i+self.batch_size]
            batch_x, batch_y = self.X_train[idx], self.y_train[idx]
            
            self.optimizer.zero_grad()
            outputs = self.model(batch_x)
            loss = self.criterion(outputs, batch_y)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        
        return epoch_loss / n_batches
    
    def validate(self):
        """Validate model."""
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(self.X_test)
            loss = self.criterion(outputs, self.y_test)
        return loss.item()
    
    def train(self):
        """Full training loop."""
        print(f"\n{'='*60}")
        print(f"Training {self.model_name}")
        print(f"{'='*60}")
        
        start_time = time.time()
        
        for epoch in tqdm(range(self.epochs), desc="Training"):
            train_loss = self.train_epoch()
            val_loss = self.validate()
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            # Save best model
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.best_model_state = self.model.state_dict().copy()
            
            if (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch+1}/{self.epochs} | "
                      f"Train Loss: {train_loss:.4f} | "
                      f"Val Loss: {val_loss:.4f}")
        
        training_time = time.time() - start_time
        
        # Load best model
        self.model.load_state_dict(self.best_model_state)
        
        return training_time
    
    def evaluate(self, y_scaler=None):
        """Evaluate model and return metrics."""
        self.model.eval()
        
        with torch.no_grad():
            y_pred_scaled = self.model(self.X_test).numpy()
            y_train_pred_scaled = self.model(self.X_train).numpy()
        
        # Inverse transform if scaler provided
        if y_scaler:
            y_pred = y_scaler.inverse_transform(y_pred_scaled)
            y_test_original = y_scaler.inverse_transform(self.y_test.numpy())
            y_train_pred = y_scaler.inverse_transform(y_train_pred_scaled)
            y_train_original = y_scaler.inverse_transform(self.y_train.numpy())
        else:
            y_pred = y_pred_scaled
            y_test_original = self.y_test.numpy()
            y_train_pred = y_train_pred_scaled
            y_train_original = self.y_train.numpy()
        
        # Test metrics
        r2_test = r2_score(y_test_original, y_pred)
        mae_test = mean_absolute_error(y_test_original, y_pred)
        mse_test = mean_squared_error(y_test_original, y_pred)
        rmse_test = np.sqrt(mse_test)
        
        # Train metrics
        r2_train = r2_score(y_train_original, y_train_pred)
        mae_train = mean_absolute_error(y_train_original, y_train_pred)
        
        print(f"\n{self.model_name} Performance:")
        print(f"  Test  R²:   {r2_test:.4f}")
        print(f"  Test  MAE:  {mae_test:.4f}")
        print(f"  Test  RMSE: {rmse_test:.4f}")
        print(f"  Train R²:   {r2_train:.4f}")
        print(f"  Overfit:    {r2_train - r2_test:.4f}")
        
        return {
            'model': self.model_name,
            'r2_test': r2_test,
            'mae_test': mae_test,
            'mse_test': mse_test,
            'rmse_test': rmse_test,
            'r2_train': r2_train,
            'mae_train': mae_train,
            'overfit': r2_train - r2_test,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }


def prepare_data(n_features=8, sample_size=500):
    """Prepare data for quantum models."""
    print("Loading and preparing data...")
    
    df = load_data()
    df = clean_data(df)
    
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
    
    X = df.drop(TARGET_COLUMN, axis=1)
    y = df[TARGET_COLUMN]
    
    # Preprocess
    preprocessor = get_preprocessor()
    X_processed = preprocessor.fit_transform(X)
    
    # Select top features
    X_selected = X_processed[:, :n_features]
    
    # Scale features to [-pi, pi]
    feature_scaler = MinMaxScaler(feature_range=(-np.pi, np.pi))
    X_scaled = feature_scaler.fit_transform(X_selected)
    
    # Scale target
    y_array = y.values.reshape(-1, 1)
    y_scaler = StandardScaler()
    y_scaled = y_scaler.fit_transform(y_array)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_scaled, test_size=0.2, random_state=42
    )
    
    # Convert to tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32)
    
    print(f"Data prepared: {X_train_t.shape[0]} train, {X_test_t.shape[0]} test samples")
    
    return X_train_t, y_train_t, X_test_t, y_test_t, y_scaler, feature_scaler


def train_all_models():
    """Train all quantum models and compare results."""
    print("="*80)
    print("COMPREHENSIVE QUANTUM MODEL TRAINING & EVALUATION")
    print("="*80)
    
    # Prepare data
    n_qubits = 8
    n_layers = 3
    X_train, y_train, X_test, y_test, y_scaler, feature_scaler = prepare_data(
        n_features=n_qubits, sample_size=500
    )
    
    # Define all models
    models = {
        'Pure Quantum': PureQuantumModel(n_qubits=n_qubits, n_layers=n_layers),
        'Hybrid Quantum': HybridQNN(n_qubits=n_qubits, n_layers=n_layers),
        'Variational (HW-Eff)': VariationalQuantumRegressor(
            n_qubits=n_qubits, n_layers=n_layers, ansatz='hardware_efficient'
        ),
        'Variational (Strong-Ent)': VariationalQuantumRegressor(
            n_qubits=n_qubits, n_layers=n_layers, ansatz='strongly_entangling'
        ),
        'Quantum Kernel': QuantumKernelModel(n_qubits=n_qubits, n_layers=n_layers),
        'QAOA-Inspired': QAOAInspiredModel(n_qubits=n_qubits, n_layers=n_layers),
        'Data Re-uploading': DataReuploadingModel(n_qubits=n_qubits, n_layers=n_layers),
        'Ensemble': EnsembleQuantumModel(n_qubits=n_qubits, n_layers=n_layers, n_circuits=3)
    }
    
    results = []
    training_times = {}
    
    # Train each model
    for model_name, model in models.items():
        trainer = QuantumModelTrainer(
            model_name=model_name,
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            lr=0.01,
            epochs=100,
            batch_size=16
        )
        
        training_time = trainer.train()
        training_times[model_name] = training_time
        
        metrics = trainer.evaluate(y_scaler=y_scaler)
        metrics['training_time'] = training_time
        metrics['parameters'] = sum(p.numel() for p in model.parameters())
        
        results.append(metrics)
        
        # Save model
        os.makedirs('models/advanced', exist_ok=True)
        model_path = f"models/advanced/{model_name.lower().replace(' ', '_')}.pth"
        torch.save(model.state_dict(), model_path)
        print(f"Model saved to {model_path}")
    
    # Save scalers
    joblib.dump(y_scaler, 'models/advanced/y_scaler.pkl')
    joblib.dump(feature_scaler, 'models/advanced/feature_scaler.pkl')
    
    # Create results DataFrame
    df_results = pd.DataFrame(results)
    
    # Save results
    os.makedirs('analysis/advanced_results', exist_ok=True)
    df_results.to_csv('analysis/advanced_results/all_models_metrics.csv', index=False)
    
    # Save detailed results as JSON
    detailed_results = {
        'models': results,
        'training_times': training_times,
        'configuration': {
            'n_qubits': n_qubits,
            'n_layers': n_layers,
            'sample_size': 500,
            'epochs': 100,
            'batch_size': 32
        }
    }
    
    with open('analysis/advanced_results/detailed_results.json', 'w') as f:
        json.dump(detailed_results, f, indent=2, default=str)
    
    # Print summary
    print("\n" + "="*80)
    print("TRAINING COMPLETE - SUMMARY")
    print("="*80)
    print(df_results[['model', 'r2_test', 'mae_test', 'rmse_test', 'training_time']].to_string(index=False))
    
    # Find best model
    best_model = df_results.loc[df_results['r2_test'].idxmax()]
    print(f"\n🏆 Best Model: {best_model['model']} (R² = {best_model['r2_test']:.4f})")
    
    return df_results


if __name__ == "__main__":
    results = train_all_models()
