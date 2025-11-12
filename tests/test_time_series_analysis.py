"""Unit tests for time series analysis package."""

import unittest
import numpy as np
import tempfile
import shutil
from pathlib import Path

from src.main import TimeSeriesAnalysisApp
from src.data_generation import TimeSeriesGenerator, TimeSeriesPreprocessor
from src.clustering import TimeSeriesClusterer
from src.forecasting import TimeSeriesForecaster
from src.anomaly_detection import TimeSeriesAnomalyDetector
from src.config import Config


class TestTimeSeriesGenerator(unittest.TestCase):
    """Test cases for TimeSeriesGenerator."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.generator = TimeSeriesGenerator(random_seed=42)
    
    def test_generate_synthetic_data(self):
        """Test synthetic data generation."""
        data, labels = self.generator.generate_synthetic_data(
            n_series=30, length=20, n_clusters=3
        )
        
        self.assertEqual(data.shape, (30, 20, 1))
        self.assertEqual(labels.shape, (30,))
        self.assertEqual(len(np.unique(labels)), 3)
    
    def test_generate_realistic_data(self):
        """Test realistic data generation."""
        data, labels = self.generator.generate_realistic_data(
            n_series=20, length=50, n_clusters=2
        )
        
        self.assertEqual(data.shape, (20, 50, 1))
        self.assertEqual(labels.shape, (20,))
        self.assertEqual(len(np.unique(labels)), 2)
    
    def test_pattern_generators(self):
        """Test pattern generation functions."""
        patterns = self.generator._get_pattern_generators(3)
        self.assertEqual(len(patterns), 3)
        
        # Test that patterns produce different outputs
        length = 10
        outputs = [pattern(length) for pattern in patterns]
        
        # Check that outputs are different
        for i in range(len(outputs)):
            for j in range(i + 1, len(outputs)):
                self.assertFalse(np.array_equal(outputs[i], outputs[j]))


class TestTimeSeriesPreprocessor(unittest.TestCase):
    """Test cases for TimeSeriesPreprocessor."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.preprocessor = TimeSeriesPreprocessor()
        self.data = np.random.randn(10, 20, 1)
    
    def test_normalize_standard(self):
        """Test standard normalization."""
        normalized = self.preprocessor.normalize(self.data, method="standard", fit=True)
        
        self.assertEqual(normalized.shape, self.data.shape)
        # Check that mean is approximately 0 and std is approximately 1
        self.assertAlmostEqual(np.mean(normalized), 0, places=1)
        self.assertAlmostEqual(np.std(normalized), 1, places=1)
    
    def test_normalize_minmax(self):
        """Test min-max normalization."""
        normalized = self.preprocessor.normalize(self.data, method="minmax", fit=True)
        
        self.assertEqual(normalized.shape, self.data.shape)
        # Check that values are in [0, 1] range
        self.assertGreaterEqual(np.min(normalized), 0)
        self.assertLessEqual(np.max(normalized), 1)
    
    def test_detrend(self):
        """Test detrending functionality."""
        detrended = self.preprocessor.detrend(self.data)
        
        self.assertEqual(detrended.shape, self.data.shape)
    
    def test_smooth(self):
        """Test smoothing functionality."""
        smoothed = self.preprocessor.smooth(self.data, window_size=3)
        
        self.assertEqual(smoothed.shape, self.data.shape)


class TestTimeSeriesClusterer(unittest.TestCase):
    """Test cases for TimeSeriesClusterer."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.clusterer = TimeSeriesClusterer(random_seed=42)
        self.data = np.random.randn(20, 30, 1)
        self.true_labels = np.random.randint(0, 3, 20)
    
    def test_kmeans_clustering_dtw(self):
        """Test KMeans clustering with DTW."""
        labels, model = self.clusterer._kmeans_clustering(self.data, "dtw", 3)
        
        self.assertEqual(len(labels), self.data.shape[0])
        self.assertIsNotNone(model)
    
    def test_hierarchical_clustering(self):
        """Test hierarchical clustering."""
        labels, model = self.clusterer._hierarchical_clustering(self.data, "euclidean", 3)
        
        self.assertEqual(len(labels), self.data.shape[0])
        self.assertIsNotNone(model)
    
    def test_cluster_time_series(self):
        """Test complete clustering pipeline."""
        results = self.clusterer.cluster_time_series(
            self.data, algorithms=["kmeans"], metrics=["dtw"], n_clusters=3
        )
        
        self.assertIsInstance(results, dict)
        self.assertIn("kmeans_dtw", results)
    
    def test_evaluate_clustering(self):
        """Test clustering evaluation."""
        labels = np.random.randint(0, 3, 20)
        evaluation = self.clusterer._evaluate_clustering(
            self.data, labels, self.true_labels, "euclidean"
        )
        
        self.assertIsInstance(evaluation, dict)
        self.assertIn("silhouette_score", evaluation)
        self.assertIn("adjusted_rand_index", evaluation)


class TestTimeSeriesForecaster(unittest.TestCase):
    """Test cases for TimeSeriesForecaster."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.forecaster = TimeSeriesForecaster(random_seed=42)
        self.data = np.random.randn(10, 30, 1)
    
    def test_create_sequences(self):
        """Test sequence creation for neural networks."""
        series = np.random.randn(20)
        X, y = self.forecaster._create_sequences(series, 5)
        
        self.assertEqual(X.shape[0], y.shape[0])
        self.assertEqual(X.shape[1], 5)
    
    def test_forecast_time_series(self):
        """Test complete forecasting pipeline."""
        results = self.forecaster.forecast_time_series(
            self.data, models=["lstm"], forecast_horizon=10
        )
        
        self.assertIsInstance(results, dict)
        self.assertIn("lstm", results)


class TestTimeSeriesAnomalyDetector(unittest.TestCase):
    """Test cases for TimeSeriesAnomalyDetector."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.detector = TimeSeriesAnomalyDetector(random_seed=42)
        self.data = np.random.randn(20, 30, 1)
    
    def test_isolation_forest_detection(self):
        """Test Isolation Forest anomaly detection."""
        labels, evaluation = self.detector._isolation_forest_detection(
            self.data, contamination=0.1, true_labels=None
        )
        
        self.assertEqual(len(labels), self.data.shape[0])
        self.assertIsInstance(evaluation, dict)
    
    def test_statistical_detection(self):
        """Test statistical anomaly detection."""
        labels, evaluation = self.detector._statistical_detection(
            self.data, true_labels=None
        )
        
        self.assertEqual(len(labels), self.data.shape[0])
        self.assertIsInstance(evaluation, dict)
    
    def test_detect_anomalies(self):
        """Test complete anomaly detection pipeline."""
        results = self.detector.detect_anomalies(
            self.data, methods=["isolation_forest"], contamination=0.1
        )
        
        self.assertIsInstance(results, dict)
        self.assertIn("isolation_forest", results)


class TestTimeSeriesAnalysisApp(unittest.TestCase):
    """Test cases for TimeSeriesAnalysisApp."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.app = TimeSeriesAnalysisApp(random_seed=42)
    
    def test_generate_data(self):
        """Test data generation."""
        data, labels = self.app.generate_data(n_series=20, length=30, n_clusters=2)
        
        self.assertEqual(data.shape, (20, 30, 1))
        self.assertEqual(labels.shape, (20,))
    
    def test_preprocess_data(self):
        """Test data preprocessing."""
        self.app.generate_data(n_series=10, length=20)
        processed_data = self.app.preprocess_data(normalize=True)
        
        self.assertEqual(processed_data.shape, self.app.data.shape)
    
    def test_run_clustering_analysis(self):
        """Test clustering analysis."""
        self.app.generate_data(n_series=15, length=25)
        results = self.app.run_clustering_analysis()
        
        self.assertIsInstance(results, dict)
    
    def test_get_analysis_summary(self):
        """Test analysis summary generation."""
        self.app.generate_data(n_series=10, length=20)
        summary = self.app.get_analysis_summary()
        
        self.assertIsInstance(summary, dict)
        self.assertIn("data_info", summary)


class TestConfig(unittest.TestCase):
    """Test cases for Config class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.config_path = Path(self.temp_dir) / "test_config.yaml"
    
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    def test_config_initialization(self):
        """Test config initialization with default values."""
        config = Config()
        
        self.assertIsInstance(config.get("data.n_series"), int)
        self.assertIsInstance(config.get("clustering.algorithms"), list)
    
    def test_config_get_set(self):
        """Test config get and set operations."""
        config = Config()
        
        # Test get with default
        value = config.get("test.key", "default_value")
        self.assertEqual(value, "default_value")
        
        # Test set and get
        config.update("test.key", "new_value")
        value = config.get("test.key")
        self.assertEqual(value, "new_value")


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete pipeline."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.app = TimeSeriesAnalysisApp(random_seed=42)
    
    def test_complete_analysis_pipeline(self):
        """Test the complete analysis pipeline."""
        results = self.app.run_complete_analysis(
            n_series=20,
            length=30,
            n_clusters=2,
            realistic=False,
            save_plots=False,
            interactive=False
        )
        
        self.assertIsInstance(results, dict)
        self.assertIn("summary", results)
        self.assertIn("clustering_results", results)
        self.assertIn("forecasting_results", results)
        self.assertIn("anomaly_results", results)
        
        # Check that all components have results
        summary = results["summary"]
        self.assertIsNotNone(summary["data_info"])
        self.assertIsNotNone(summary["clustering_results"])
        self.assertIsNotNone(summary["forecasting_results"])
        self.assertIsNotNone(summary["anomaly_results"])


if __name__ == "__main__":
    # Run tests
    unittest.main(verbosity=2)
