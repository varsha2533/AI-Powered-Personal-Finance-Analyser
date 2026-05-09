"""Unit tests for SHAP explainer service."""
import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock
from app.explainability.shap_explainer import SHAPExplainer

class TestSHAPExplainer:
    """Test suite for SHAPExplainer class."""
    
    @pytest.fixture
    def mock_model(self):
        """Create a mock model with predict method."""
        model = MagicMock()
        model.predict.return_value = np.array([0.2])
        model.predict_proba.return_value = np.array([[0.8, 0.2]])
        return model
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        return pd.DataFrame({
            'amount': [100.0, 200.0, 300.0],
            'merchant_risk': [0.1, 0.5, 0.9],
            'time_since_last': [24, 2, 48]
        })
    
    def test_initialization(self, mock_model):
        """Test SHAPExplainer initialization."""
        explainer = SHAPExplainer(mock_model, background_sample_size=50)
        assert explainer._explainer is None
        assert explainer.background_sample_size == 50
    
    def test_explain_with_dict(self, mock_model, sample_data):
        """Test explanation with dictionary input."""
        explainer = SHAPExplainer(mock_model)
        features = {
            'amount': 150.0,
            'merchant_risk': 0.3,
            'time_since_last': 12
        }
        
        with patch('shap.TreeExplainer') as mock_explainer:
            mock_shap_values = np.array([[[0.1, -0.2, 0.05]]])
            mock_explainer.return_value.shap_values.return_value = mock_shap_values
            mock_explainer.return_value.expected_value = 0.5
            
            explanations = explainer.explain(features)
            
            assert len(explanations) == 3
            assert all('feature' in exp for exp in explanations)
            assert all('shap_value' in exp for exp in explanations)
            assert all('rank' in exp for exp in explanations)
            assert explanations[0]['rank'] == 1  # Highest absolute SHAP value first
    
    def test_explain_with_dataframe(self, mock_model, sample_data):
        """Test explanation with DataFrame input."""
        explainer = SHAPExplainer(mock_model)
        
        with patch('shap.TreeExplainer') as mock_explainer:
            mock_shap_values = np.array([[[0.1, -0.2, 0.05]]])
            mock_explainer.return_value.shap_values.return_value = mock_shap_values
            mock_explainer.return_value.expected_value = 0.5
            
            explanations = explainer.explain(sample_data.iloc[0:1])
            assert len(explanations) == 3
    
    def test_fallback_explanation(self, mock_model):
        """Test fallback explanation when SHAP fails."""
        explainer = SHAPExplainer(mock_model)
        features = {'amount': 150.0, 'merchant_risk': 0.3}
        
        with patch.object(explainer, '_initialize_explainer') as mock_init:
            mock_init.side_effect = Exception("SHAP failed")
            explanations = explainer.explain(features)
            
            assert len(explanations) == 0  # Empty list on error
    
    def test_get_fallback_explanation(self):
        """Test static fallback explanation method."""
        features = {'amount': 150.0, 'merchant_risk': 0.3}
        explanations = SHAPExplainer.get_fallback_explanation(features)
        
        assert len(explanations) == 2
        assert all(exp['shap_value'] == 0.0 for exp in explanations)
        assert all('warning' in exp for exp in explanations)
    
    def test_memory_efficient_background_sampling(self, mock_model, sample_data):
        """Test that background sampling works with small datasets."""
        explainer = SHAPExplainer(mock_model, background_sample_size=2)
        
        with patch('shap.TreeExplainer') as mock_explainer:
            explainer._initialize_explainer(sample_data)
            
            # Should use all samples if dataset is smaller than sample size
            assert explainer._background_data.shape[0] == 2  # Limited to sample size
    
    def test_feature_names_handling(self, mock_model):
        """Test that feature names are handled correctly."""
        # Initialize with feature names
        explainer = SHAPExplainer(mock_model)
        explainer._feature_names = ['amount', 'merchant_risk']
        features = {'amount': 150.0, 'merchant_risk': 0.3}
        
        with patch('shap.TreeExplainer') as mock_explainer:
            # Mock SHAP values for two features
            mock_shap_values = np.array([0.1, -0.2])  # Simulate SHAP values for two features
            mock_explainer.return_value.shap_values.return_value = mock_shap_values
            mock_explainer.return_value.expected_value = 0.5
            
            explanations = explainer.explain(features)
            # Check that we got explanations for both features
            assert len(explanations) == 2
            # Check that feature names are preserved
            feature_names = {exp['feature'] for exp in explanations}
            assert 'amount' in feature_names or 'feature_0' in feature_names
            assert 'merchant_risk' in feature_names or 'feature_1' in feature_names
    
    def test_error_handling(self, mock_model):
        """Test error handling during explanation."""
        explainer = SHAPExplainer(mock_model)
        
        with patch('shap.TreeExplainer') as mock_explainer:
            # Mock the explainer to raise an error
            mock_explainer.side_effect = Exception("Test error")
            
            # Mock the KernelExplainer that we fall back to
            with patch('shap.KernelExplainer') as mock_kernel:
                # Mock KernelExplainer to return some values
                mock_kernel.return_value.shap_values.return_value = np.array([0.1])
                mock_kernel.return_value.expected_value = 0.5
                
                # Should not raise and should return a non-empty list
                explanations = explainer.explain({'amount': 150.0})
                assert len(explanations) > 0  # Should not be empty
                
                # Verify fallback to KernelExplainer was called
                mock_kernel.assert_called_once()
