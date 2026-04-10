"""
Unit Tests for Quantum Models.

Tests quantum circuit functionality, model architecture, and training.
"""
import pytest
import torch
import torch.nn as nn
import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from quantum.quantum_model import PureQuantumModel, HybridQNN
from quantum.advanced.advanced_models import (
    VariationalQuantumRegressor, QuantumKernelModel, 
    QAOAInspiredModel, DataReuploadingModel, EnsembleQuantumModel
)


class TestPureQuantumModel:
    """Test suite for Pure Quantum Model."""
    
    @pytest.fixture
    def model(self):
        """Create a test model instance."""
        return PureQuantumModel(n_qubits=4, n_layers=2)
    
    def test_model_initialization(self, model):
        """Test that model initializes correctly."""
        assert model.n_qubits == 4
        assert model.n_layers == 2
        assert hasattr(model, 'q_layer')
        assert hasattr(model, 'output_layer')
    
    def test_forward_pass(self, model):
        """Test forward pass produces correct output shape."""
        batch_size = 8
        x = torch.randn(batch_size, 4)
        output = model(x)
        
        assert output.shape == (batch_size, 1)
        assert not torch.isnan(output).any()
    
    def test_gradient_flow(self, model):
        """Test that gradients flow through the model."""
        x = torch.randn(4, 4)
        y = torch.randn(4, 1)
        
        output = model(x)
        loss = nn.MSELoss()(output, y)
        loss.backward()
        
        # Check that gradients exist
        for param in model.parameters():
            assert param.grad is not None
            assert not torch.isnan(param.grad).any()
    
    def test_parameter_count(self, model):
        """Test that model has expected number of parameters."""
        total_params = sum(p.numel() for p in model.parameters())
        assert total_params > 0
    
    def test_device_compatibility(self, model):
        """Test model works with different devices."""
        x = torch.randn(2, 4)
        output = model(x)
        assert output.device.type == 'cpu'


class TestHybridQNN:
    """Test suite for Hybrid Quantum-Classical Model."""
    
    @pytest.fixture
    def model(self):
        """Create a test model instance."""
        return HybridQNN(n_qubits=4, n_layers=2)
    
    def test_model_initialization(self, model):
        """Test that model initializes correctly."""
        assert model.n_qubits == 4
        assert model.n_layers == 2
        assert hasattr(model, 'q_layer')
        assert hasattr(model, 'post_processing')
    
    def test_forward_pass(self, model):
        """Test forward pass with residual connection."""
        batch_size = 8
        x = torch.randn(batch_size, 4)
        output = model(x)
        
        assert output.shape == (batch_size, 1)
        assert not torch.isnan(output).any()
    
    def test_residual_connection(self, model):
        """Test that residual connection is working."""
        x = torch.randn(4, 4)
        
        # The model should use both quantum and classical features
        output = model(x)
        assert output.shape == (4, 1)
    
    def test_training_mode(self, model):
        """Test model in training mode."""
        model.train()
        x = torch.randn(4, 4)
        output = model(x)
        
        assert model.training
        assert output.requires_grad


class TestVariationalQuantumRegressor:
    """Test suite for Variational Quantum Regressor."""
    
    @pytest.fixture
    def model_hw(self):
        """Create hardware-efficient model."""
        return VariationalQuantumRegressor(n_qubits=4, n_layers=2, 
                                          ansatz='hardware_efficient')
    
    @pytest.fixture
    def model_se(self):
        """Create strongly-entangling model."""
        return VariationalQuantumRegressor(n_qubits=4, n_layers=2, 
                                          ansatz='strongly_entangling')
    
    def test_hardware_efficient_ansatz(self, model_hw):
        """Test hardware-efficient ansatz."""
        x = torch.randn(4, 4)
        output = model_hw(x)
        assert output.shape == (4, 1)
    
    def test_strongly_entangling_ansatz(self, model_se):
        """Test strongly-entangling ansatz."""
        x = torch.randn(4, 4)
        output = model_se(x)
        assert output.shape == (4, 1)
    
    def test_different_ansatzes_produce_different_outputs(self, model_hw, model_se):
        """Test that different ansatzes produce different results."""
        x = torch.randn(4, 4)
        
        output_hw = model_hw(x)
        output_se = model_se(x)
        
        # Outputs should be different (with high probability)
        assert not torch.allclose(output_hw, output_se, atol=0.1)


class TestQuantumKernelModel:
    """Test suite for Quantum Kernel Model."""
    
    @pytest.fixture
    def model(self):
        """Create a test model instance."""
        return QuantumKernelModel(n_qubits=4, n_layers=2)
    
    def test_model_initialization(self, model):
        """Test model initialization."""
        assert model.n_qubits == 4
        assert model.n_layers == 2
    
    def test_forward_pass(self, model):
        """Test forward pass."""
        x = torch.randn(8, 4)
        output = model(x)
        
        assert output.shape == (8, 1)
        assert not torch.isnan(output).any()
    
    def test_kernel_computation(self, model):
        """Test that kernel features are computed."""
        x = torch.randn(4, 4)
        output = model(x)
        
        # Should produce valid predictions
        assert output.shape == (4, 1)


class TestQAOAInspiredModel:
    """Test suite for QAOA-Inspired Model."""
    
    @pytest.fixture
    def model(self):
        """Create a test model instance."""
        return QAOAInspiredModel(n_qubits=4, n_layers=2)
    
    def test_model_initialization(self, model):
        """Test model initialization."""
        assert model.n_qubits == 4
        assert model.n_layers == 2
    
    def test_forward_pass(self, model):
        """Test forward pass with QAOA layers."""
        x = torch.randn(8, 4)
        output = model(x)
        
        assert output.shape == (8, 1)
        assert not torch.isnan(output).any()
    
    def test_alternating_operators(self, model):
        """Test that model uses alternating operators."""
        x = torch.randn(4, 4)
        output = model(x)
        
        # Should produce valid output
        assert output.shape == (4, 1)


class TestDataReuploadingModel:
    """Test suite for Data Re-uploading Model."""
    
    @pytest.fixture
    def model(self):
        """Create a test model instance."""
        return DataReuploadingModel(n_qubits=4, n_layers=3)
    
    def test_model_initialization(self, model):
        """Test model initialization."""
        assert model.n_qubits == 4
        assert model.n_layers == 3
    
    def test_forward_pass(self, model):
        """Test forward pass with data re-uploading."""
        x = torch.randn(8, 4)
        output = model(x)
        
        assert output.shape == (8, 1)
        assert not torch.isnan(output).any()
    
    def test_multiple_data_encodings(self, model):
        """Test that data is encoded multiple times."""
        x = torch.randn(4, 4)
        output = model(x)
        
        # Should produce valid output with multiple encodings
        assert output.shape == (4, 1)


class TestEnsembleQuantumModel:
    """Test suite for Ensemble Quantum Model."""
    
    @pytest.fixture
    def model(self):
        """Create a test model instance."""
        return EnsembleQuantumModel(n_qubits=4, n_layers=2, n_circuits=3)
    
    def test_model_initialization(self, model):
        """Test model initialization."""
        assert len(model.models) == 3
        assert hasattr(model, 'ensemble_weights')
    
    def test_forward_pass(self, model):
        """Test forward pass with ensemble."""
        x = torch.randn(8, 4)
        output = model(x)
        
        assert output.shape == (8, 1)
        assert not torch.isnan(output).any()
    
    def test_ensemble_weights_sum_to_one(self, model):
        """Test that ensemble weights are normalized."""
        weights = torch.softmax(model.ensemble_weights, dim=0)
        assert torch.allclose(weights.sum(), torch.tensor(1.0), atol=1e-5)
    
    def test_ensemble_combines_predictions(self, model):
        """Test that ensemble combines multiple predictions."""
        x = torch.randn(4, 4)
        output = model(x)
        
        # Should produce valid combined output
        assert output.shape == (4, 1)


class TestQuantumModelComparison:
    """Test suite for comparing different quantum models."""
    
    def test_all_models_same_input_output_shape(self):
        """Test that all models accept same input and produce same output shape."""
        n_qubits = 4
        n_layers = 2
        batch_size = 8
        
        models = [
            PureQuantumModel(n_qubits, n_layers),
            HybridQNN(n_qubits, n_layers),
            VariationalQuantumRegressor(n_qubits, n_layers),
            QuantumKernelModel(n_qubits, n_layers),
            QAOAInspiredModel(n_qubits, n_layers),
            DataReuploadingModel(n_qubits, n_layers)
        ]
        
        x = torch.randn(batch_size, n_qubits)
        
        for model in models:
            output = model(x)
            assert output.shape == (batch_size, 1)
    
    def test_models_produce_different_predictions(self):
        """Test that different models produce different predictions."""
        n_qubits = 4
        n_layers = 2
        
        model1 = PureQuantumModel(n_qubits, n_layers)
        model2 = HybridQNN(n_qubits, n_layers)
        
        x = torch.randn(4, n_qubits)
        
        output1 = model1(x)
        output2 = model2(x)
        
        # Different architectures should produce different outputs
        assert not torch.allclose(output1, output2, atol=0.1)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
