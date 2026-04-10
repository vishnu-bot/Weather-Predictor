"""
Advanced Quantum Models Package

Contains cutting-edge quantum machine learning architectures and analysis tools.
"""

from .advanced_models import (
    VariationalQuantumRegressor,
    QuantumKernelModel,
    QAOAInspiredModel,
    DataReuploadingModel,
    EnsembleQuantumModel
)

from .circuit_analysis import (
    QuantumCircuitAnalyzer,
    compare_quantum_classical_complexity,
    quantum_advantage_analysis
)

__all__ = [
    'VariationalQuantumRegressor',
    'QuantumKernelModel',
    'QAOAInspiredModel',
    'DataReuploadingModel',
    'EnsembleQuantumModel',
    'QuantumCircuitAnalyzer',
    'compare_quantum_classical_complexity',
    'quantum_advantage_analysis'
]

__version__ = '1.0.0'
__author__ = 'Weather Predictor Team'
