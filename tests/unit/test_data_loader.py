"""
Unit Tests for Data Loading and Preprocessing.

Tests data integrity, preprocessing pipeline, and edge cases.
"""
import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from data_loader import load_data, clean_data, TARGET_COLUMN
from preprocessing import get_preprocessor


class TestDataLoader:
    """Test suite for data loading functionality."""
    
    def test_load_data_success(self):
        """Test successful data loading."""
        df = load_data()
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert TARGET_COLUMN in df.columns
    
    def test_load_data_file_not_found(self):
        """Test handling of missing data file."""
        with pytest.raises(FileNotFoundError):
            load_data('nonexistent_file.csv')
    
    def test_column_names_stripped(self):
        """Test that column names have whitespace stripped."""
        df = load_data()
        for col in df.columns:
            assert col == col.strip()
    
    def test_target_column_exists(self):
        """Test that target column exists in dataset."""
        df = load_data()
        assert TARGET_COLUMN in df.columns
    
    def test_data_types(self):
        """Test that data has correct types."""
        df = load_data()
        # All columns except DATE/MONTH should be numeric
        numeric_cols = [col for col in df.columns 
                       if col not in ['DATE', 'MONTH']]
        for col in numeric_cols:
            assert pd.api.types.is_numeric_dtype(df[col])


class TestDataCleaning:
    """Test suite for data cleaning functionality."""
    
    def test_clean_data_removes_date_columns(self):
        """Test that DATE and MONTH columns are removed."""
        df = load_data()
        df_clean = clean_data(df)
        
        assert 'DATE' not in df_clean.columns
        assert 'MONTH' not in df_clean.columns
    
    def test_clean_data_removes_basel_leakage(self):
        """Test that Basel columns (except target) are removed."""
        df = load_data()
        df_clean = clean_data(df)
        
        basel_cols = [col for col in df_clean.columns 
                     if col.startswith('BASEL_') and col != TARGET_COLUMN]
        assert len(basel_cols) == 0
    
    def test_clean_data_keeps_target(self):
        """Test that target column is preserved."""
        df = load_data()
        df_clean = clean_data(df)
        
        assert TARGET_COLUMN in df_clean.columns
    
    def test_clean_data_removes_duplicates(self):
        """Test that duplicate rows are removed."""
        df = load_data()
        df_with_dupes = pd.concat([df, df.iloc[:5]], ignore_index=True)
        df_clean = clean_data(df_with_dupes)
        
        assert len(df_clean) == len(df_clean.drop_duplicates())
    
    def test_clean_data_removes_nan(self):
        """Test that rows with NaN values are removed."""
        df = load_data()
        df_clean = clean_data(df)
        
        assert df_clean.isna().sum().sum() == 0
    
    def test_clean_data_preserves_shape(self):
        """Test that cleaning preserves reasonable data shape."""
        df = load_data()
        df_clean = clean_data(df)
        
        assert len(df_clean) > 0
        assert df_clean.shape[1] > 0


class TestPreprocessing:
    """Test suite for preprocessing pipeline."""
    
    def test_preprocessor_creation(self):
        """Test that preprocessor is created successfully."""
        preprocessor = get_preprocessor()
        assert preprocessor is not None
        assert hasattr(preprocessor, 'fit_transform')
    
    def test_preprocessor_fit_transform(self):
        """Test that preprocessor can fit and transform data."""
        df = load_data()
        df_clean = clean_data(df)
        X = df_clean.drop(TARGET_COLUMN, axis=1)
        
        preprocessor = get_preprocessor()
        X_transformed = preprocessor.fit_transform(X)
        
        assert X_transformed.shape[0] == X.shape[0]
        assert X_transformed.shape[1] == X.shape[1]
    
    def test_preprocessor_scaling(self):
        """Test that preprocessor scales data correctly."""
        df = load_data()
        df_clean = clean_data(df)
        X = df_clean.drop(TARGET_COLUMN, axis=1)
        
        preprocessor = get_preprocessor()
        X_transformed = preprocessor.fit_transform(X)
        
        # Check that data is approximately standardized
        assert np.abs(X_transformed.mean()) < 0.1
        assert np.abs(X_transformed.std() - 1.0) < 0.2
    
    def test_preprocessor_handles_missing_values(self):
        """Test that preprocessor handles missing values."""
        df = load_data()
        df_clean = clean_data(df)
        X = df_clean.drop(TARGET_COLUMN, axis=1)
        
        # Introduce some NaN values
        X_with_nan = X.copy()
        X_with_nan.iloc[0, 0] = np.nan
        
        preprocessor = get_preprocessor()
        X_transformed = preprocessor.fit_transform(X_with_nan)
        
        # Check no NaN in output
        assert not np.isnan(X_transformed).any()
    
    def test_preprocessor_transform_consistency(self):
        """Test that transform produces consistent results."""
        df = load_data()
        df_clean = clean_data(df)
        X = df_clean.drop(TARGET_COLUMN, axis=1)
        
        preprocessor = get_preprocessor()
        preprocessor.fit(X)
        
        X_transformed1 = preprocessor.transform(X)
        X_transformed2 = preprocessor.transform(X)
        
        np.testing.assert_array_almost_equal(X_transformed1, X_transformed2)


class TestDataIntegrity:
    """Test suite for data integrity checks."""
    
    def test_no_infinite_values(self):
        """Test that data contains no infinite values."""
        df = load_data()
        df_clean = clean_data(df)
        
        assert not np.isinf(df_clean.select_dtypes(include=[np.number])).any().any()
    
    def test_target_distribution(self):
        """Test that target variable has reasonable distribution."""
        df = load_data()
        df_clean = clean_data(df)
        
        target = df_clean[TARGET_COLUMN]
        
        # Temperature should be in reasonable range (-20 to 40 Celsius)
        assert target.min() > -30
        assert target.max() < 50
        assert target.std() > 0
    
    def test_feature_variance(self):
        """Test that features have non-zero variance."""
        df = load_data()
        df_clean = clean_data(df)
        X = df_clean.drop(TARGET_COLUMN, axis=1)
        
        variances = X.var()
        assert (variances > 0).all()
    
    def test_sample_size_sufficient(self):
        """Test that dataset has sufficient samples."""
        df = load_data()
        df_clean = clean_data(df)
        
        assert len(df_clean) >= 100  # Minimum for meaningful ML


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
