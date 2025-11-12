"""Data generation and preprocessing module for time series analysis."""

import logging
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from .config import config

logger = logging.getLogger(__name__)


class TimeSeriesGenerator:
    """Generate synthetic time series data for clustering and analysis."""
    
    def __init__(self, random_seed: Optional[int] = None) -> None:
        """Initialize time series generator.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed or config.get("data.random_seed", 42)
        np.random.seed(self.random_seed)
        logger.info(f"Initialized TimeSeriesGenerator with seed: {self.random_seed}")
    
    def generate_synthetic_data(
        self,
        n_series: Optional[int] = None,
        length: Optional[int] = None,
        n_clusters: Optional[int] = None,
        noise_level: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate synthetic time series data with distinct patterns.
        
        Args:
            n_series: Number of time series to generate
            length: Length of each time series
            n_clusters: Number of distinct patterns/clusters
            noise_level: Amount of noise to add
            
        Returns:
            Tuple of (data, true_labels) where data has shape (n_series, length, 1)
        """
        n_series = n_series or config.get("data.n_series", 60)
        length = length or config.get("data.length", 50)
        n_clusters = n_clusters or config.get("data.n_clusters", 3)
        noise_level = noise_level or config.get("data.noise_level", 0.1)
        
        logger.info(f"Generating {n_series} time series of length {length} with {n_clusters} clusters")
        
        series_per_cluster = n_series // n_clusters
        data_list = []
        labels_list = []
        
        # Generate different patterns for each cluster
        patterns = self._get_pattern_generators(n_clusters)
        
        for cluster_id in range(n_clusters):
            pattern_func = patterns[cluster_id]
            
            # Generate series for this cluster
            cluster_data = []
            for _ in range(series_per_cluster):
                series = pattern_func(length) + noise_level * np.random.randn(length)
                cluster_data.append(series)
            
            data_list.extend(cluster_data)
            labels_list.extend([cluster_id] * series_per_cluster)
        
        # Convert to numpy arrays
        data = np.array(data_list)
        true_labels = np.array(labels_list)
        
        # Reshape for tslearn compatibility
        data = data[:, :, np.newaxis]
        
        logger.info(f"Generated data shape: {data.shape}, labels shape: {true_labels.shape}")
        return data, true_labels
    
    def _get_pattern_generators(self, n_clusters: int) -> List[callable]:
        """Get pattern generation functions for different clusters.
        
        Args:
            n_clusters: Number of clusters
            
        Returns:
            List of pattern generation functions
        """
        patterns = []
        
        # Pattern 1: Sine wave
        patterns.append(lambda length: np.sin(np.linspace(0, 3*np.pi, length)))
        
        # Pattern 2: Cosine wave
        patterns.append(lambda length: np.cos(np.linspace(0, 3*np.pi, length)))
        
        # Pattern 3: Linear trend
        patterns.append(lambda length: np.linspace(0, 1, length))
        
        # Pattern 4: Exponential growth
        if n_clusters >= 4:
            patterns.append(lambda length: np.exp(np.linspace(0, 1, length)) - 1)
        
        # Pattern 5: Logarithmic growth
        if n_clusters >= 5:
            patterns.append(lambda length: np.log(np.linspace(1, 10, length)))
        
        # Pattern 6: Random walk
        if n_clusters >= 6:
            patterns.append(lambda length: np.cumsum(np.random.randn(length) * 0.1))
        
        return patterns[:n_clusters]
    
    def generate_realistic_data(
        self,
        n_series: int = 100,
        length: int = 200,
        n_clusters: int = 4,
        include_trend: bool = True,
        include_seasonality: bool = True,
        include_noise: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate more realistic time series data with trends and seasonality.
        
        Args:
            n_series: Number of time series to generate
            length: Length of each time series
            n_clusters: Number of distinct patterns
            include_trend: Whether to include trend components
            include_seasonality: Whether to include seasonal components
            include_noise: Whether to include noise
            
        Returns:
            Tuple of (data, true_labels)
        """
        logger.info(f"Generating realistic time series data")
        
        series_per_cluster = n_series // n_clusters
        data_list = []
        labels_list = []
        
        for cluster_id in range(n_clusters):
            for _ in range(series_per_cluster):
                series = self._generate_realistic_series(
                    length, cluster_id, include_trend, include_seasonality, include_noise
                )
                data_list.append(series)
                labels_list.append(cluster_id)
        
        data = np.array(data_list)
        true_labels = np.array(labels_list)
        data = data[:, :, np.newaxis]
        
        return data, true_labels
    
    def _generate_realistic_series(
        self,
        length: int,
        cluster_id: int,
        include_trend: bool,
        include_seasonality: bool,
        include_noise: bool
    ) -> np.ndarray:
        """Generate a single realistic time series."""
        t = np.arange(length)
        series = np.zeros(length)
        
        # Trend component
        if include_trend:
            trend_types = ['linear', 'exponential', 'logarithmic', 'quadratic']
            trend_type = trend_types[cluster_id % len(trend_types)]
            
            if trend_type == 'linear':
                series += 0.01 * t
            elif trend_type == 'exponential':
                series += np.exp(0.01 * t) - 1
            elif trend_type == 'logarithmic':
                series += np.log(t + 1)
            elif trend_type == 'quadratic':
                series += 0.0001 * t**2
        
        # Seasonal component
        if include_seasonality:
            seasonal_periods = [12, 24, 48, 96]  # Different seasonal patterns
            period = seasonal_periods[cluster_id % len(seasonal_periods)]
            amplitude = 0.5 + 0.5 * np.random.rand()
            phase = 2 * np.pi * np.random.rand()
            
            series += amplitude * np.sin(2 * np.pi * t / period + phase)
            series += 0.3 * amplitude * np.sin(4 * np.pi * t / period + phase)
        
        # Noise component
        if include_noise:
            noise_level = 0.1 + 0.1 * np.random.rand()
            series += noise_level * np.random.randn(length)
        
        return series


class TimeSeriesPreprocessor:
    """Preprocessing utilities for time series data."""
    
    def __init__(self) -> None:
        """Initialize preprocessor."""
        self.scaler: Optional[Union[StandardScaler, MinMaxScaler]] = None
        logger.info("Initialized TimeSeriesPreprocessor")
    
    def normalize(
        self,
        data: np.ndarray,
        method: str = "standard",
        fit: bool = True
    ) -> np.ndarray:
        """Normalize time series data.
        
        Args:
            data: Time series data of shape (n_series, length, features)
            method: Normalization method ('standard' or 'minmax')
            fit: Whether to fit the scaler or use existing one
            
        Returns:
            Normalized data
        """
        logger.info(f"Normalizing data using {method} method")
        
        if method == "standard":
            scaler = StandardScaler()
        elif method == "minmax":
            scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        if fit:
            self.scaler = scaler
        
        # Reshape for sklearn compatibility
        original_shape = data.shape
        data_2d = data.reshape(-1, data.shape[-1])
        
        if fit:
            normalized_2d = scaler.fit_transform(data_2d)
        else:
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Set fit=True or call fit first.")
            normalized_2d = self.scaler.transform(data_2d)
        
        # Reshape back to original shape
        normalized_data = normalized_2d.reshape(original_shape)
        
        logger.info(f"Data normalized. Shape: {normalized_data.shape}")
        return normalized_data
    
    def detrend(self, data: np.ndarray, method: str = "linear") -> np.ndarray:
        """Remove trend from time series data.
        
        Args:
            data: Time series data
            method: Detrending method ('linear' or 'polynomial')
            
        Returns:
            Detrended data
        """
        logger.info(f"Detrending data using {method} method")
        
        detrended_data = data.copy()
        
        for i in range(data.shape[0]):
            series = data[i, :, 0]  # Assuming single feature
            t = np.arange(len(series))
            
            if method == "linear":
                # Linear detrending
                coeffs = np.polyfit(t, series, 1)
                trend = np.polyval(coeffs, t)
                detrended_data[i, :, 0] = series - trend
            elif method == "polynomial":
                # Polynomial detrending
                coeffs = np.polyfit(t, series, 2)
                trend = np.polyval(coeffs, t)
                detrended_data[i, :, 0] = series - trend
        
        logger.info("Data detrended successfully")
        return detrended_data
    
    def smooth(self, data: np.ndarray, window_size: int = 5) -> np.ndarray:
        """Apply moving average smoothing to time series data.
        
        Args:
            data: Time series data
            window_size: Size of moving average window
            
        Returns:
            Smoothed data
        """
        logger.info(f"Smoothing data with window size: {window_size}")
        
        smoothed_data = data.copy()
        
        for i in range(data.shape[0]):
            series = data[i, :, 0]
            smoothed_series = np.convolve(series, np.ones(window_size)/window_size, mode='same')
            smoothed_data[i, :, 0] = smoothed_series
        
        logger.info("Data smoothed successfully")
        return smoothed_data
