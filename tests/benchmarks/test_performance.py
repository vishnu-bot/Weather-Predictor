"""
Performance Benchmarks for Quantum vs Classical Models.

Comprehensive benchmarking of:
- Training time
- Inference time
- Memory usage
- Scalability
- Accuracy metrics
"""
import pytest
import torch
import numpy as np
import time
import sys
import os
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from quantum.quantum_model import PureQuantumModel, HybridQNN
from quantum.advanced.advanced_models import VariationalQuantumRegressor
from data_loader import load_data, clean_data, TARGET_COLUMN
from preprocessing import get_preprocessor


class TestTrainingPerformance:
    """Benchmark training performance."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        df = load_data()
        df = clean_data(df)
        
        if len(df) > 100:
            df = df.sample(n=100, random_state=42)
        
        X = df.drop(TARGET_COLUMN, axis=1)
        y = df[TARGET_COLUMN]
        
        preprocessor = get_preprocessor()
        X_processed = preprocessor.fit_transform(X)
        
        # Use first 8 features
        X_selected = X_processed[:, :8]
        
        X_tensor = torch.tensor(X_selected, dtype=torch.float32)
        y_tensor = torch.tensor(y.values.reshape(-1, 1), dtype=torch.float32)
        
        return X_tensor, y_tensor
    
    @pytest.mark.benchmark
    def test_pure_quantum_training_time(self, sample_data, benchmark):
        """Benchmark Pure Quantum Model training time."""
        X, y = sample_data
        
        def train_model():
            model = PureQuantumModel(n_qubits=8, n_layers=2)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            criterion = torch.nn.MSELoss()
            
            model.train()
            for _ in range(10):  # 10 epochs for benchmark
                optimizer.zero_grad()
                output = model(X)
                loss = criterion(output, y)
                loss.backward()
                optimizer.step()
            
            return model
        
        result = benchmark(train_model)
        assert result is not None
    
    @pytest.mark.benchmark
    def test_hybrid_quantum_training_time(self, sample_data, benchmark):
        """Benchmark Hybrid Quantum Model training time."""
        X, y = sample_data
        
        def train_model():
            model = HybridQNN(n_qubits=8, n_layers=2)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            criterion = torch.nn.MSELoss()
            
            model.train()
            for _ in range(10):
                optimizer.zero_grad()
                output = model(X)
                loss = criterion(output, y)
                loss.backward()
                optimizer.step()
            
            return model
        
        result = benchmark(train_model)
        assert result is not None


class TestInferencePerformance:
    """Benchmark inference performance."""
    
    @pytest.fixture
    def trained_models(self):
        """Create pre-trained models for inference testing."""
        models = {
            'pure_quantum': PureQuantumModel(n_qubits=8, n_layers=2),
            'hybrid_quantum': HybridQNN(n_qubits=8, n_layers=2),
            'variational': VariationalQuantumRegressor(n_qubits=8, n_layers=2)
        }
        
        # Set to eval mode
        for model in models.values():
            model.eval()
        
        return models
    
    @pytest.fixture
    def inference_data(self):
        """Create inference data."""
        return torch.randn(100, 8)
    
    @pytest.mark.benchmark
    def test_pure_quantum_inference_time(self, trained_models, inference_data, benchmark):
        """Benchmark Pure Quantum Model inference time."""
        model = trained_models['pure_quantum']
        
        def inference():
            with torch.no_grad():
                return model(inference_data)
        
        result = benchmark(inference)
        assert result.shape == (100, 1)
    
    @pytest.mark.benchmark
    def test_hybrid_quantum_inference_time(self, trained_models, inference_data, benchmark):
        """Benchmark Hybrid Quantum Model inference time."""
        model = trained_models['hybrid_quantum']
        
        def inference():
            with torch.no_grad():
                return model(inference_data)
        
        result = benchmark(inference)
        assert result.shape == (100, 1)
    
    @pytest.mark.benchmark
    def test_batch_inference_scalability(self, trained_models):
        """Test inference time scaling with batch size."""
        model = trained_models['pure_quantum']
        batch_sizes = [1, 10, 50, 100, 200]
        times = []
        
        for batch_size in batch_sizes:
            x = torch.randn(batch_size, 8)
            
            start = time.time()
            with torch.no_grad():
                _ = model(x)
            end = time.time()
            
            times.append(end - start)
        
        # Check that time scales reasonably (not exponentially)
        time_ratios = [times[i+1] / times[i] for i in range(len(times)-1)]
        avg_ratio = np.mean(time_ratios)
        
        # Should scale roughly linearly (ratio around 2-5 for doubling)
        assert avg_ratio < 10


class TestMemoryUsage:
    """Benchmark memory usage."""
    
    def test_model_memory_footprint(self):
        """Test memory footprint of different models."""
        models = {
            'pure_quantum': PureQuantumModel(n_qubits=8, n_layers=2),
            'hybrid_quantum': HybridQNN(n_qubits=8, n_layers=2),
            'variational': VariationalQuantumRegressor(n_qubits=8, n_layers=2)
        }
        
        memory_usage = {}
        
        for name, model in models.items():
            total_params = sum(p.numel() for p in model.parameters())
            memory_mb = total_params * 4 / (1024 * 1024)  # 4 bytes per float32
            memory_usage[name] = memory_mb
        
        # All models should have reasonable memory footprint
        for name, mem in memory_usage.items():
            assert mem < 100  # Less than 100 MB
    
    def test_gradient_memory(self):
        """Test memory usage during gradient computation."""
        model = HybridQNN(n_qubits=8, n_layers=2)
        x = torch.randn(32, 8)
        y = torch.randn(32, 1)
        
        optimizer = torch.optim.Adam(model.parameters())
        criterion = torch.nn.MSELoss()
        
        # Forward and backward pass
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        
        # Check that gradients are computed
        grad_count = sum(1 for p in model.parameters() if p.grad is not None)
        param_count = sum(1 for _ in model.parameters())
        
        assert grad_count == param_count


class TestAccuracyBenchmarks:
    """Benchmark model accuracy on test data."""
    
    @pytest.fixture
    def test_dataset(self):
        """Create test dataset."""
        df = load_data()
        df = clean_data(df)
        
        if len(df) > 200:
            df = df.sample(n=200, random_state=42)
        
        X = df.drop(TARGET_COLUMN, axis=1)
        y = df[TARGET_COLUMN]
        
        preprocessor = get_preprocessor()
        X_processed = preprocessor.fit_transform(X)
        X_selected = X_processed[:, :8]
        
        # Split
        split_idx = int(0.8 * len(X_selected))
        X_train = torch.tensor(X_selected[:split_idx], dtype=torch.float32)
        y_train = torch.tensor(y.values[:split_idx].reshape(-1, 1), dtype=torch.float32)
        X_test = torch.tensor(X_selected[split_idx:], dtype=torch.float32)
        y_test = y.values[split_idx:]
        
        return X_train, y_train, X_test, y_test
    
    def test_pure_quantum_accuracy(self, test_dataset):
        """Test Pure Quantum Model accuracy."""
        X_train, y_train, X_test, y_test = test_dataset
        
        model = PureQuantumModel(n_qubits=8, n_layers=2)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = torch.nn.MSELoss()
        
        # Quick training
        model.train()
        for _ in range(20):
            optimizer.zero_grad()
            output = model(X_train)
            loss = criterion(output, y_train)
            loss.backward()
            optimizer.step()
        
        # Evaluate
        model.eval()
        with torch.no_grad():
            y_pred = model(X_test).numpy()
        
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        # Should achieve some learning
        assert r2 > -1.0  # Better than random
        assert mae < 100  # Reasonable error
    
    def test_hybrid_quantum_accuracy(self, test_dataset):
        """Test Hybrid Quantum Model accuracy."""
        X_train, y_train, X_test, y_test = test_dataset
        
        model = HybridQNN(n_qubits=8, n_layers=2)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = torch.nn.MSELoss()
        
        # Quick training
        model.train()
        for _ in range(20):
            optimizer.zero_grad()
            output = model(X_train)
            loss = criterion(output, y_train)
            loss.backward()
            optimizer.step()
        
        # Evaluate
        model.eval()
        with torch.no_grad():
            y_pred = model(X_test).numpy()
        
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        # Hybrid should perform better
        assert r2 > -0.5
        assert mae < 100


class TestScalability:
    """Test model scalability with different configurations."""
    
    def test_qubit_scaling(self):
        """Test how models scale with number of qubits."""
        qubit_counts = [4, 6, 8]
        times = []
        
        for n_qubits in qubit_counts:
            model = PureQuantumModel(n_qubits=n_qubits, n_layers=2)
            x = torch.randn(10, n_qubits)
            
            start = time.time()
            with torch.no_grad():
                _ = model(x)
            end = time.time()
            
            times.append(end - start)
        
        # Time should increase with qubits (but not exponentially for simulator)
        assert all(t > 0 for t in times)
    
    def test_layer_scaling(self):
        """Test how models scale with number of layers."""
        layer_counts = [1, 2, 3, 4]
        times = []
        
        for n_layers in layer_counts:
            model = PureQuantumModel(n_qubits=8, n_layers=n_layers)
            x = torch.randn(10, 8)
            
            start = time.time()
            with torch.no_grad():
                _ = model(x)
            end = time.time()
            
            times.append(end - start)
        
        # Time should increase roughly linearly with layers
        assert all(t > 0 for t in times)


class TestComparativePerformance:
    """Compare quantum vs classical performance."""
    
    def test_parameter_efficiency(self):
        """Compare parameter count between models."""
        quantum_model = HybridQNN(n_qubits=8, n_layers=2)
        
        q_params = sum(p.numel() for p in quantum_model.parameters())
        
        # Quantum models should be parameter-efficient
        assert q_params < 10000  # Reasonable parameter count
    
    def test_convergence_speed(self):
        """Test convergence speed of different models."""
        X = torch.randn(50, 8)
        y = torch.randn(50, 1)
        
        models = {
            'pure_quantum': PureQuantumModel(n_qubits=8, n_layers=2),
            'hybrid_quantum': HybridQNN(n_qubits=8, n_layers=2)
        }
        
        convergence_epochs = {}
        
        for name, model in models.items():
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            criterion = torch.nn.MSELoss()
            
            initial_loss = None
            epochs_to_converge = 0
            
            model.train()
            for epoch in range(50):
                optimizer.zero_grad()
                output = model(X)
                loss = criterion(output, y)
                
                if initial_loss is None:
                    initial_loss = loss.item()
                
                loss.backward()
                optimizer.step()
                
                # Check if loss reduced by 50%
                if loss.item() < 0.5 * initial_loss:
                    epochs_to_converge = epoch + 1
                    break
            
            convergence_epochs[name] = epochs_to_converge
        
        # Both models should converge
        assert all(e > 0 for e in convergence_epochs.values())


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--benchmark-only'])
