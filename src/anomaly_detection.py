"""Anomaly detection module for time series analysis."""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from .config import config

logger = logging.getLogger(__name__)


class Autoencoder(nn.Module):
    """Autoencoder neural network for anomaly detection."""
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 32,
        encoding_size: int = 16,
        dropout: float = 0.2
    ) -> None:
        """Initialize autoencoder model.
        
        Args:
            input_size: Size of input features
            hidden_size: Size of hidden layers
            encoding_size: Size of encoding layer
            dropout: Dropout rate
        """
        super(Autoencoder, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, encoding_size),
            nn.ReLU()
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(encoding_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, input_size),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the autoencoder.
        
        Args:
            x: Input tensor
            
        Returns:
            Reconstructed tensor
        """
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input to latent representation.
        
        Args:
            x: Input tensor
            
        Returns:
            Encoded tensor
        """
        return self.encoder(x)


class StatisticalAnomalyDetector:
    """Statistical methods for anomaly detection."""
    
    def __init__(self) -> None:
        """Initialize statistical anomaly detector."""
        self.threshold_multiplier = 3.0  # 3-sigma rule
        logger.info("Initialized StatisticalAnomalyDetector")
    
    def detect_anomalies(
        self,
        data: np.ndarray,
        method: str = "zscore"
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Detect anomalies using statistical methods.
        
        Args:
            data: Time series data of shape (n_series, length, features)
            method: Statistical method ('zscore', 'iqr', 'modified_zscore')
            
        Returns:
            Tuple of (anomaly_labels, statistics)
        """
        logger.info(f"Detecting anomalies using {method} method")
        
        anomaly_labels = []
        statistics = {"threshold": 0, "anomaly_count": 0, "anomaly_rate": 0}
        
        for i in range(data.shape[0]):
            series = data[i, :, 0]  # Assuming single feature
            
            if method == "zscore":
                anomalies, stats = self._zscore_detection(series)
            elif method == "iqr":
                anomalies, stats = self._iqr_detection(series)
            elif method == "modified_zscore":
                anomalies, stats = self._modified_zscore_detection(series)
            else:
                raise ValueError(f"Unknown statistical method: {method}")
            
            anomaly_labels.append(anomalies)
            
            # Update statistics
            statistics["threshold"] = stats.get("threshold", 0)
            statistics["anomaly_count"] += np.sum(anomalies)
        
        anomaly_labels = np.array(anomaly_labels)
        statistics["anomaly_rate"] = np.mean(anomaly_labels)
        
        logger.info(f"Detected {statistics['anomaly_count']} anomalies ({statistics['anomaly_rate']:.2%} rate)")
        
        return anomaly_labels, statistics
    
    def _zscore_detection(self, series: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """Detect anomalies using Z-score method."""
        mean = np.mean(series)
        std = np.std(series)
        threshold = self.threshold_multiplier
        
        z_scores = np.abs((series - mean) / std)
        anomalies = z_scores > threshold
        
        return anomalies, {"threshold": threshold, "mean": mean, "std": std}
    
    def _iqr_detection(self, series: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """Detect anomalies using Interquartile Range (IQR) method."""
        q1 = np.percentile(series, 25)
        q3 = np.percentile(series, 75)
        iqr = q3 - q1
        
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        anomalies = (series < lower_bound) | (series > upper_bound)
        
        return anomalies, {"threshold": 1.5, "q1": q1, "q3": q3, "iqr": iqr}
    
    def _modified_zscore_detection(self, series: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
        """Detect anomalies using modified Z-score method."""
        median = np.median(series)
        mad = np.median(np.abs(series - median))
        
        # Avoid division by zero
        if mad == 0:
            mad = np.std(series)
        
        modified_z_scores = 0.6745 * (series - median) / mad
        threshold = self.threshold_multiplier
        
        anomalies = np.abs(modified_z_scores) > threshold
        
        return anomalies, {"threshold": threshold, "median": median, "mad": mad}


class TimeSeriesAnomalyDetector:
    """Comprehensive anomaly detection for time series data."""
    
    def __init__(self, random_seed: Optional[int] = None) -> None:
        """Initialize anomaly detector.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed or config.get("data.random_seed", 42)
        self.models: Dict[str, any] = {}
        self.results: Dict[str, Dict] = {}
        
        # Set random seeds
        np.random.seed(self.random_seed)
        torch.manual_seed(self.random_seed)
        
        logger.info(f"Initialized TimeSeriesAnomalyDetector with seed: {self.random_seed}")
    
    def detect_anomalies(
        self,
        data: np.ndarray,
        methods: Optional[List[str]] = None,
        contamination: Optional[float] = None,
        true_labels: Optional[np.ndarray] = None
    ) -> Dict[str, Dict]:
        """Detect anomalies using multiple methods.
        
        Args:
            data: Time series data of shape (n_series, length, features)
            methods: List of anomaly detection methods to use
            contamination: Expected proportion of anomalies
            true_labels: True anomaly labels for evaluation
            
        Returns:
            Dictionary containing anomaly detection results for each method
        """
        methods = methods or config.get("anomaly_detection.methods", ["isolation_forest"])
        contamination = contamination or config.get("anomaly_detection.contamination", 0.1)
        
        logger.info(f"Detecting anomalies with methods: {methods}")
        
        results = {}
        
        for method in methods:
            logger.info(f"Running {method} anomaly detection")
            
            try:
                anomaly_labels, evaluation = self._run_anomaly_detection(
                    data, method, contamination, true_labels
                )
                
                results[method] = {
                    "anomaly_labels": anomaly_labels,
                    "evaluation": evaluation,
                    "model": self.models.get(method)
                }
                
                logger.info(f"{method} anomaly detection completed successfully")
                
            except Exception as e:
                logger.error(f"Error in {method} anomaly detection: {e}")
                results[method] = {"error": str(e)}
        
        self.results = results
        return results
    
    def _run_anomaly_detection(
        self,
        data: np.ndarray,
        method: str,
        contamination: float,
        true_labels: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Run specific anomaly detection method.
        
        Args:
            data: Time series data
            method: Anomaly detection method name
            contamination: Expected proportion of anomalies
            true_labels: True anomaly labels for evaluation
            
        Returns:
            Tuple of (anomaly_labels, evaluation_metrics)
        """
        if method == "isolation_forest":
            return self._isolation_forest_detection(data, contamination, true_labels)
        elif method == "autoencoder":
            return self._autoencoder_detection(data, contamination, true_labels)
        elif method == "statistical":
            return self._statistical_detection(data, true_labels)
        else:
            raise ValueError(f"Unknown anomaly detection method: {method}")
    
    def _isolation_forest_detection(
        self,
        data: np.ndarray,
        contamination: float,
        true_labels: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Perform anomaly detection using Isolation Forest."""
        logger.info("Running Isolation Forest anomaly detection")
        
        # Reshape data for Isolation Forest
        data_2d = data.reshape(data.shape[0], -1)
        
        # Fit Isolation Forest
        model = IsolationForest(
            contamination=contamination,
            random_state=self.random_seed
        )
        
        anomaly_labels = model.fit_predict(data_2d)
        anomaly_labels = (anomaly_labels == -1).astype(int)  # Convert to binary labels
        
        # Store model
        self.models["isolation_forest"] = model
        
        # Evaluate if true labels available
        evaluation = self._evaluate_anomaly_detection(anomaly_labels, true_labels)
        
        return anomaly_labels, evaluation
    
    def _autoencoder_detection(
        self,
        data: np.ndarray,
        contamination: float,
        true_labels: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Perform anomaly detection using Autoencoder."""
        logger.info("Running Autoencoder anomaly detection")
        
        # Reshape data for autoencoder
        data_2d = data.reshape(data.shape[0], -1)
        
        # Normalize data
        scaler = StandardScaler()
        data_normalized = scaler.fit_transform(data_2d)
        
        # Convert to tensors
        data_tensor = torch.FloatTensor(data_normalized)
        
        # Create autoencoder
        input_size = data_tensor.shape[1]
        autoencoder = Autoencoder(
            input_size=input_size,
            hidden_size=64,
            encoding_size=32
        )
        
        # Training
        criterion = nn.MSELoss()
        optimizer = optim.Adam(autoencoder.parameters(), lr=0.001)
        
        autoencoder.train()
        for epoch in range(100):
            optimizer.zero_grad()
            reconstructed = autoencoder(data_tensor)
            loss = criterion(reconstructed, data_tensor)
            loss.backward()
            optimizer.step()
        
        # Detect anomalies based on reconstruction error
        autoencoder.eval()
        with torch.no_grad():
            reconstructed = autoencoder(data_tensor)
            reconstruction_errors = torch.mean((data_tensor - reconstructed) ** 2, dim=1)
        
        # Determine threshold based on contamination
        threshold = np.percentile(reconstruction_errors.numpy(), (1 - contamination) * 100)
        anomaly_labels = (reconstruction_errors.numpy() > threshold).astype(int)
        
        # Store model and scaler
        self.models["autoencoder"] = {
            "model": autoencoder,
            "scaler": scaler,
            "threshold": threshold
        }
        
        # Evaluate if true labels available
        evaluation = self._evaluate_anomaly_detection(anomaly_labels, true_labels)
        evaluation["reconstruction_error_threshold"] = threshold
        
        return anomaly_labels, evaluation
    
    def _statistical_detection(
        self,
        data: np.ndarray,
        true_labels: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Perform anomaly detection using statistical methods."""
        logger.info("Running statistical anomaly detection")
        
        detector = StatisticalAnomalyDetector()
        
        # Use Z-score method
        anomaly_labels, statistics = detector.detect_anomalies(data, method="zscore")
        
        # Store detector
        self.models["statistical"] = detector
        
        # Evaluate if true labels available
        evaluation = self._evaluate_anomaly_detection(anomaly_labels, true_labels)
        evaluation.update(statistics)
        
        return anomaly_labels, evaluation
    
    def _evaluate_anomaly_detection(
        self,
        predicted_labels: np.ndarray,
        true_labels: Optional[np.ndarray]
    ) -> Dict[str, float]:
        """Evaluate anomaly detection performance.
        
        Args:
            predicted_labels: Predicted anomaly labels
            true_labels: True anomaly labels (if available)
            
        Returns:
            Dictionary of evaluation metrics
        """
        evaluation = {}
        
        # Basic statistics
        evaluation["anomaly_count"] = np.sum(predicted_labels)
        evaluation["anomaly_rate"] = np.mean(predicted_labels)
        
        # Performance metrics if true labels available
        if true_labels is not None:
            try:
                # Classification report
                report = classification_report(true_labels, predicted_labels, output_dict=True)
                evaluation["precision"] = report["1"]["precision"]
                evaluation["recall"] = report["1"]["recall"]
                evaluation["f1_score"] = report["1"]["f1-score"]
                
                # AUC score
                auc = roc_auc_score(true_labels, predicted_labels)
                evaluation["auc"] = auc
                
            except Exception as e:
                logger.warning(f"Could not compute evaluation metrics: {e}")
                evaluation["precision"] = 0.0
                evaluation["recall"] = 0.0
                evaluation["f1_score"] = 0.0
                evaluation["auc"] = 0.0
        
        return evaluation
    
    def get_best_anomaly_detector(self, metric: str = "f1_score") -> Optional[Dict]:
        """Get the best anomaly detection method based on specified metric.
        
        Args:
            metric: Metric to use for comparison
            
        Returns:
            Best anomaly detection result or None if no results available
        """
        if not self.results:
            logger.warning("No anomaly detection results available")
            return None
        
        best_score = -np.inf
        best_result = None
        
        for key, result in self.results.items():
            if "error" in result:
                continue
            
            evaluation = result.get("evaluation", {})
            score = evaluation.get(metric, 0.0)
            
            if score > best_score:
                best_score = score
                best_result = result
        
        if best_result:
            logger.info(f"Best anomaly detector: {metric}={best_score:.3f}")
        
        return best_result
    
    def compare_anomaly_detection_methods(self) -> Dict[str, Dict[str, float]]:
        """Compare different anomaly detection methods.
        
        Returns:
            Dictionary with comparison metrics for each method
        """
        if not self.results:
            logger.warning("No anomaly detection results available for comparison")
            return {}
        
        comparison = {}
        
        for key, result in self.results.items():
            if "error" in result:
                continue
            
            evaluation = result.get("evaluation", {})
            comparison[key] = {
                "anomaly_rate": evaluation.get("anomaly_rate", 0.0),
                "precision": evaluation.get("precision", 0.0),
                "recall": evaluation.get("recall", 0.0),
                "f1_score": evaluation.get("f1_score", 0.0),
                "auc": evaluation.get("auc", 0.0)
            }
        
        return comparison
