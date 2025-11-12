"""Main application module for time series analysis."""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import config
from .data_generation import TimeSeriesGenerator, TimeSeriesPreprocessor
from .clustering import TimeSeriesClusterer
from .forecasting import TimeSeriesForecaster
from .anomaly_detection import TimeSeriesAnomalyDetector
from .visualization import TimeSeriesVisualizer

logger = logging.getLogger(__name__)


class TimeSeriesAnalysisApp:
    """Main application class for comprehensive time series analysis."""
    
    def __init__(self, random_seed: Optional[int] = None) -> None:
        """Initialize the time series analysis application.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed or config.get("data.random_seed", 42)
        
        # Initialize components
        self.generator = TimeSeriesGenerator(self.random_seed)
        self.preprocessor = TimeSeriesPreprocessor()
        self.clusterer = TimeSeriesClusterer(self.random_seed)
        self.forecaster = TimeSeriesForecaster(self.random_seed)
        self.anomaly_detector = TimeSeriesAnomalyDetector(self.random_seed)
        self.visualizer = TimeSeriesVisualizer()
        
        # Data storage
        self.data: Optional[np.ndarray] = None
        self.true_labels: Optional[np.ndarray] = None
        self.clustering_results: Optional[Dict] = None
        self.forecasting_results: Optional[Dict] = None
        self.anomaly_results: Optional[Dict] = None
        
        logger.info(f"Initialized TimeSeriesAnalysisApp with seed: {self.random_seed}")
    
    def generate_data(
        self,
        n_series: Optional[int] = None,
        length: Optional[int] = None,
        n_clusters: Optional[int] = None,
        noise_level: Optional[float] = None,
        realistic: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate synthetic time series data.
        
        Args:
            n_series: Number of time series to generate
            length: Length of each time series
            n_clusters: Number of distinct patterns/clusters
            noise_level: Amount of noise to add
            realistic: Whether to generate realistic data with trends/seasonality
            
        Returns:
            Tuple of (data, true_labels)
        """
        logger.info("Generating time series data")
        
        if realistic:
            self.data, self.true_labels = self.generator.generate_realistic_data(
                n_series=n_series,
                length=length,
                n_clusters=n_clusters
            )
        else:
            self.data, self.true_labels = self.generator.generate_synthetic_data(
                n_series=n_series,
                length=length,
                n_clusters=n_clusters,
                noise_level=noise_level
            )
        
        logger.info(f"Generated data shape: {self.data.shape}")
        return self.data, self.true_labels
    
    def preprocess_data(
        self,
        normalize: bool = True,
        detrend: bool = False,
        smooth: bool = False,
        normalization_method: str = "standard"
    ) -> np.ndarray:
        """Preprocess the time series data.
        
        Args:
            normalize: Whether to normalize the data
            detrend: Whether to remove trends
            smooth: Whether to apply smoothing
            normalization_method: Normalization method ('standard' or 'minmax')
            
        Returns:
            Preprocessed data
        """
        if self.data is None:
            raise ValueError("No data available. Generate data first.")
        
        logger.info("Preprocessing time series data")
        
        processed_data = self.data.copy()
        
        if normalize:
            processed_data = self.preprocessor.normalize(
                processed_data, method=normalization_method, fit=True
            )
        
        if detrend:
            processed_data = self.preprocessor.detrend(processed_data)
        
        if smooth:
            processed_data = self.preprocessor.smooth(processed_data)
        
        self.data = processed_data
        logger.info("Data preprocessing completed")
        
        return processed_data
    
    def run_clustering_analysis(
        self,
        algorithms: Optional[List[str]] = None,
        metrics: Optional[List[str]] = None,
        n_clusters: Optional[int] = None
    ) -> Dict:
        """Run comprehensive clustering analysis.
        
        Args:
            algorithms: List of clustering algorithms to use
            metrics: List of distance metrics to use
            n_clusters: Number of clusters
            
        Returns:
            Dictionary containing clustering results
        """
        if self.data is None:
            raise ValueError("No data available. Generate data first.")
        
        logger.info("Running clustering analysis")
        
        self.clustering_results = self.clusterer.cluster_time_series(
            data=self.data,
            algorithms=algorithms,
            metrics=metrics,
            n_clusters=n_clusters,
            true_labels=self.true_labels
        )
        
        logger.info("Clustering analysis completed")
        return self.clustering_results
    
    def run_forecasting_analysis(
        self,
        models: Optional[List[str]] = None,
        forecast_horizon: Optional[int] = None,
        validation_split: Optional[float] = None
    ) -> Dict:
        """Run comprehensive forecasting analysis.
        
        Args:
            models: List of forecasting models to use
            forecast_horizon: Number of steps to forecast ahead
            validation_split: Fraction of data to use for validation
            
        Returns:
            Dictionary containing forecasting results
        """
        if self.data is None:
            raise ValueError("No data available. Generate data first.")
        
        logger.info("Running forecasting analysis")
        
        self.forecasting_results = self.forecaster.forecast_time_series(
            data=self.data,
            models=models,
            forecast_horizon=forecast_horizon,
            validation_split=validation_split
        )
        
        logger.info("Forecasting analysis completed")
        return self.forecasting_results
    
    def run_anomaly_detection_analysis(
        self,
        methods: Optional[List[str]] = None,
        contamination: Optional[float] = None
    ) -> Dict:
        """Run comprehensive anomaly detection analysis.
        
        Args:
            methods: List of anomaly detection methods to use
            contamination: Expected proportion of anomalies
            
        Returns:
            Dictionary containing anomaly detection results
        """
        if self.data is None:
            raise ValueError("No data available. Generate data first.")
        
        logger.info("Running anomaly detection analysis")
        
        self.anomaly_results = self.anomaly_detector.detect_anomalies(
            data=self.data,
            methods=methods,
            contamination=contamination,
            true_labels=None  # We don't have true anomaly labels for synthetic data
        )
        
        logger.info("Anomaly detection analysis completed")
        return self.anomaly_results
    
    def visualize_results(
        self,
        save_plots: bool = False,
        interactive: bool = False,
        output_dir: str = "plots"
    ) -> None:
        """Visualize all analysis results.
        
        Args:
            save_plots: Whether to save plots to files
            interactive: Whether to create interactive plots
            output_dir: Directory to save plots
        """
        if self.data is None:
            raise ValueError("No data available. Generate data first.")
        
        logger.info("Creating visualizations")
        
        # Summary visualization
        if save_plots:
            self.visualizer.plot_time_series_summary(
                self.data,
                title="Time Series Data Summary",
                save_path=f"{output_dir}/summary.png"
            )
        
        # Clustering visualizations
        if self.clustering_results:
            best_clustering = self.clusterer.get_best_clustering()
            if best_clustering:
                self.visualizer.plot_time_series_clusters(
                    self.data,
                    best_clustering["labels"],
                    title=f"Best Clustering Results ({best_clustering['algorithm']}_{best_clustering['metric']})",
                    save_path=f"{output_dir}/clustering.png" if save_plots else None,
                    interactive=interactive
                )
        
        # Forecasting visualizations
        if self.forecasting_results:
            forecasts = {}
            for model_name, result in self.forecasting_results.items():
                if "error" not in result:
                    forecasts[model_name] = result["forecasts"]
            
            if forecasts:
                forecast_horizon = config.get("forecasting.forecast_horizon", 20)
                self.visualizer.plot_forecasting_results(
                    self.data,
                    forecasts,
                    forecast_horizon,
                    title="Forecasting Results Comparison",
                    save_path=f"{output_dir}/forecasting.png" if save_plots else None,
                    interactive=interactive
                )
        
        # Anomaly detection visualizations
        if self.anomaly_results:
            self.visualizer.plot_anomaly_detection_results(
                self.data,
                self.anomaly_results,
                title="Anomaly Detection Results",
                save_path=f"{output_dir}/anomalies.png" if save_plots else None,
                interactive=interactive
            )
        
        # Model comparison visualizations
        if self.clustering_results and self.forecasting_results and self.anomaly_results:
            comparison_data = {}
            
            # Add clustering comparison
            clustering_comparison = self.clusterer.compare_clustering_methods()
            for method, metrics in clustering_comparison.items():
                comparison_data[f"clustering_{method}"] = metrics
            
            # Add forecasting comparison
            for model_name, result in self.forecasting_results.items():
                if "error" not in result:
                    comparison_data[f"forecasting_{model_name}"] = result["evaluation"]
            
            # Add anomaly detection comparison
            anomaly_comparison = self.anomaly_detector.compare_anomaly_detection_methods()
            for method, metrics in anomaly_comparison.items():
                comparison_data[f"anomaly_{method}"] = metrics
            
            self.visualizer.plot_model_comparison(
                comparison_data,
                title="Model Performance Comparison",
                save_path=f"{output_dir}/comparison.png" if save_plots else None,
                interactive=interactive
            )
        
        logger.info("Visualizations completed")
    
    def get_analysis_summary(self) -> Dict:
        """Get comprehensive analysis summary.
        
        Returns:
            Dictionary containing analysis summary
        """
        summary = {
            "data_info": {
                "shape": self.data.shape if self.data is not None else None,
                "n_series": self.data.shape[0] if self.data is not None else 0,
                "length": self.data.shape[1] if self.data is not None else 0,
                "n_features": self.data.shape[2] if self.data is not None else 0
            },
            "clustering_results": None,
            "forecasting_results": None,
            "anomaly_results": None
        }
        
        if self.clustering_results:
            best_clustering = self.clusterer.get_best_clustering()
            summary["clustering_results"] = {
                "best_method": f"{best_clustering['algorithm']}_{best_clustering['metric']}" if best_clustering else None,
                "best_score": best_clustering["evaluation"]["silhouette_score"] if best_clustering else None,
                "n_methods_tested": len([r for r in self.clustering_results.values() if "error" not in r])
            }
        
        if self.forecasting_results:
            best_forecasting = self.forecaster.get_best_forecasting_model()
            summary["forecasting_results"] = {
                "best_method": best_forecasting["model"] if best_forecasting else None,
                "best_mae": best_forecasting["evaluation"]["mae"] if best_forecasting else None,
                "n_methods_tested": len([r for r in self.forecasting_results.values() if "error" not in r])
            }
        
        if self.anomaly_results:
            best_anomaly = self.anomaly_detector.get_best_anomaly_detector()
            summary["anomaly_results"] = {
                "best_method": best_anomaly["model"] if best_anomaly else None,
                "best_f1": best_anomaly["evaluation"]["f1_score"] if best_anomaly else None,
                "n_methods_tested": len([r for r in self.anomaly_results.values() if "error" not in r])
            }
        
        return summary
    
    def run_complete_analysis(
        self,
        n_series: int = 60,
        length: int = 50,
        n_clusters: int = 3,
        realistic: bool = False,
        save_plots: bool = False,
        interactive: bool = False
    ) -> Dict:
        """Run complete time series analysis pipeline.
        
        Args:
            n_series: Number of time series to generate
            length: Length of each time series
            n_clusters: Number of clusters
            realistic: Whether to generate realistic data
            save_plots: Whether to save plots
            interactive: Whether to create interactive plots
            
        Returns:
            Dictionary containing complete analysis results
        """
        logger.info("Starting complete time series analysis")
        
        # Generate data
        self.generate_data(n_series, length, n_clusters, realistic=realistic)
        
        # Preprocess data
        self.preprocess_data(normalize=True)
        
        # Run analyses
        clustering_results = self.run_clustering_analysis()
        forecasting_results = self.run_forecasting_analysis()
        anomaly_results = self.run_anomaly_detection_analysis()
        
        # Create visualizations
        self.visualize_results(save_plots=save_plots, interactive=interactive)
        
        # Get summary
        summary = self.get_analysis_summary()
        
        logger.info("Complete time series analysis finished")
        
        return {
            "summary": summary,
            "clustering_results": clustering_results,
            "forecasting_results": forecasting_results,
            "anomaly_results": anomaly_results
        }
