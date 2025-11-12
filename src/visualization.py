"""Comprehensive visualization module for time series analysis."""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from .config import config

logger = logging.getLogger(__name__)


class TimeSeriesVisualizer:
    """Comprehensive visualization tools for time series analysis."""
    
    def __init__(self) -> None:
        """Initialize time series visualizer."""
        self._setup_matplotlib_style()
        logger.info("Initialized TimeSeriesVisualizer")
    
    def _setup_matplotlib_style(self) -> None:
        """Setup matplotlib style and configuration."""
        style = config.get("visualization.style", "seaborn-v0_8")
        try:
            plt.style.use(style)
        except OSError:
            logger.warning(f"Style {style} not available, using default")
            plt.style.use("default")
        
        # Set color palette
        color_palette = config.get("visualization.color_palette", "Set2")
        try:
            sns.set_palette(color_palette)
        except Exception:
            logger.warning(f"Color palette {color_palette} not available")
    
    def plot_time_series_clusters(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        title: str = "Time Series Clustering Results",
        save_path: Optional[str] = None,
        interactive: bool = False
    ) -> None:
        """Plot time series clusters.
        
        Args:
            data: Time series data of shape (n_series, length, features)
            labels: Cluster labels
            title: Plot title
            save_path: Path to save the plot
            interactive: Whether to create interactive plot
        """
        logger.info("Creating time series cluster visualization")
        
        if interactive:
            self._plot_clusters_interactive(data, labels, title, save_path)
        else:
            self._plot_clusters_static(data, labels, title, save_path)
    
    def _plot_clusters_static(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        title: str,
        save_path: Optional[str]
    ) -> None:
        """Create static cluster visualization."""
        n_clusters = len(np.unique(labels))
        fig_size = config.get("visualization.figure_size", [12, 8])
        
        fig, axes = plt.subplots(1, n_clusters, figsize=fig_size)
        if n_clusters == 1:
            axes = [axes]
        
        for cluster_id in range(n_clusters):
            cluster_data = data[labels == cluster_id]
            
            for series in cluster_data:
                axes[cluster_id].plot(series.ravel(), alpha=0.6, linewidth=1)
            
            axes[cluster_id].set_title(f"Cluster {cluster_id + 1}")
            axes[cluster_id].set_xlabel("Time")
            axes[cluster_id].set_ylabel("Value")
            axes[cluster_id].grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
    
    def _plot_clusters_interactive(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        title: str,
        save_path: Optional[str]
    ) -> None:
        """Create interactive cluster visualization."""
        n_clusters = len(np.unique(labels))
        
        fig = make_subplots(
            rows=1, cols=n_clusters,
            subplot_titles=[f"Cluster {i+1}" for i in range(n_clusters)]
        )
        
        colors = px.colors.qualitative.Set2
        
        for cluster_id in range(n_clusters):
            cluster_data = data[labels == cluster_id]
            
            for i, series in enumerate(cluster_data):
                fig.add_trace(
                    go.Scatter(
                        y=series.ravel(),
                        mode='lines',
                        name=f'Series {i}',
                        line=dict(color=colors[cluster_id % len(colors)], width=1),
                        opacity=0.6,
                        showlegend=False
                    ),
                    row=1, col=cluster_id + 1
                )
        
        fig.update_layout(
            title=title,
            height=500,
            showlegend=False
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Interactive plot saved to {save_path}")
        
        fig.show()
    
    def plot_forecasting_results(
        self,
        data: np.ndarray,
        forecasts: Dict[str, np.ndarray],
        forecast_horizon: int,
        title: str = "Forecasting Results Comparison",
        save_path: Optional[str] = None,
        interactive: bool = False
    ) -> None:
        """Plot forecasting results comparison.
        
        Args:
            data: Original time series data
            forecasts: Dictionary of forecasts from different models
            forecast_horizon: Number of forecast steps
            title: Plot title
            save_path: Path to save the plot
            interactive: Whether to create interactive plot
        """
        logger.info("Creating forecasting results visualization")
        
        if interactive:
            self._plot_forecasts_interactive(data, forecasts, forecast_horizon, title, save_path)
        else:
            self._plot_forecasts_static(data, forecasts, forecast_horizon, title, save_path)
    
    def _plot_forecasts_static(
        self,
        data: np.ndarray,
        forecasts: Dict[str, np.ndarray],
        forecast_horizon: int,
        title: str,
        save_path: Optional[str]
    ) -> None:
        """Create static forecasting visualization."""
        n_series = min(4, data.shape[0])  # Show first 4 series
        n_models = len(forecasts)
        
        fig_size = config.get("visualization.figure_size", [12, 8])
        fig, axes = plt.subplots(2, 2, figsize=fig_size)
        axes = axes.ravel()
        
        for i in range(n_series):
            series = data[i, :, 0]
            time_original = np.arange(len(series))
            time_forecast = np.arange(len(series), len(series) + forecast_horizon)
            
            # Plot original series
            axes[i].plot(time_original, series, 'b-', label='Original', linewidth=2)
            
            # Plot forecasts
            colors = plt.cm.Set2(np.linspace(0, 1, n_models))
            for j, (model_name, forecast) in enumerate(forecasts.items()):
                if i < forecast.shape[0]:
                    axes[i].plot(time_forecast, forecast[i], '--', 
                               color=colors[j], label=f'{model_name}', linewidth=2)
            
            axes[i].set_title(f'Series {i+1}')
            axes[i].set_xlabel('Time')
            axes[i].set_ylabel('Value')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
    
    def _plot_forecasts_interactive(
        self,
        data: np.ndarray,
        forecasts: Dict[str, np.ndarray],
        forecast_horizon: int,
        title: str,
        save_path: Optional[str]
    ) -> None:
        """Create interactive forecasting visualization."""
        n_series = min(4, data.shape[0])
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[f"Series {i+1}" for i in range(n_series)]
        )
        
        colors = px.colors.qualitative.Set2
        
        for i in range(n_series):
            row = i // 2 + 1
            col = i % 2 + 1
            
            series = data[i, :, 0]
            time_original = np.arange(len(series))
            time_forecast = np.arange(len(series), len(series) + forecast_horizon)
            
            # Plot original series
            fig.add_trace(
                go.Scatter(
                    x=time_original,
                    y=series,
                    mode='lines',
                    name='Original',
                    line=dict(color='blue', width=2)
                ),
                row=row, col=col
            )
            
            # Plot forecasts
            for j, (model_name, forecast) in enumerate(forecasts.items()):
                if i < forecast.shape[0]:
                    fig.add_trace(
                        go.Scatter(
                            x=time_forecast,
                            y=forecast[i],
                            mode='lines',
                            name=f'{model_name}',
                            line=dict(color=colors[j % len(colors)], width=2, dash='dash')
                        ),
                        row=row, col=col
                    )
        
        fig.update_layout(
            title=title,
            height=600,
            showlegend=True
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Interactive plot saved to {save_path}")
        
        fig.show()
    
    def plot_anomaly_detection_results(
        self,
        data: np.ndarray,
        anomaly_results: Dict[str, Dict],
        title: str = "Anomaly Detection Results",
        save_path: Optional[str] = None,
        interactive: bool = False
    ) -> None:
        """Plot anomaly detection results.
        
        Args:
            data: Time series data
            anomaly_results: Dictionary of anomaly detection results
            title: Plot title
            save_path: Path to save the plot
            interactive: Whether to create interactive plot
        """
        logger.info("Creating anomaly detection visualization")
        
        if interactive:
            self._plot_anomalies_interactive(data, anomaly_results, title, save_path)
        else:
            self._plot_anomalies_static(data, anomaly_results, title, save_path)
    
    def _plot_anomalies_static(
        self,
        data: np.ndarray,
        anomaly_results: Dict[str, Dict],
        title: str,
        save_path: Optional[str]
    ) -> None:
        """Create static anomaly visualization."""
        n_methods = len(anomaly_results)
        n_series = min(4, data.shape[0])
        
        fig_size = config.get("visualization.figure_size", [12, 8])
        fig, axes = plt.subplots(n_methods, n_series, figsize=fig_size)
        
        if n_methods == 1:
            axes = axes.reshape(1, -1)
        if n_series == 1:
            axes = axes.reshape(-1, 1)
        
        for i, (method_name, result) in enumerate(anomaly_results.items()):
            if "error" in result:
                continue
            
            anomaly_labels = result["anomaly_labels"]
            
            for j in range(n_series):
                series = data[j, :, 0]
                anomalies = anomaly_labels[j] if len(anomaly_labels.shape) > 1 else anomaly_labels
                
                # Plot series
                axes[i, j].plot(series, 'b-', alpha=0.7, linewidth=1)
                
                # Highlight anomalies
                anomaly_indices = np.where(anomalies)[0]
                if len(anomaly_indices) > 0:
                    axes[i, j].scatter(anomaly_indices, series[anomaly_indices], 
                                    color='red', s=50, alpha=0.8, label='Anomalies')
                
                axes[i, j].set_title(f'{method_name} - Series {j+1}')
                axes[i, j].set_xlabel('Time')
                axes[i, j].set_ylabel('Value')
                axes[i, j].legend()
                axes[i, j].grid(True, alpha=0.3)
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
    
    def _plot_anomalies_interactive(
        self,
        data: np.ndarray,
        anomaly_results: Dict[str, Dict],
        title: str,
        save_path: Optional[str]
    ) -> None:
        """Create interactive anomaly visualization."""
        n_methods = len(anomaly_results)
        n_series = min(4, data.shape[0])
        
        fig = make_subplots(
            rows=n_methods, cols=n_series,
            subplot_titles=[f'{method} - Series {j+1}' 
                          for method in anomaly_results.keys() 
                          for j in range(n_series)]
        )
        
        row_idx = 1
        for method_name, result in anomaly_results.items():
            if "error" in result:
                continue
            
            anomaly_labels = result["anomaly_labels"]
            
            for j in range(n_series):
                series = data[j, :, 0]
                anomalies = anomaly_labels[j] if len(anomaly_labels.shape) > 1 else anomaly_labels
                
                # Plot series
                fig.add_trace(
                    go.Scatter(
                        y=series,
                        mode='lines',
                        name='Series',
                        line=dict(color='blue', width=1),
                        opacity=0.7
                    ),
                    row=row_idx, col=j+1
                )
                
                # Highlight anomalies
                anomaly_indices = np.where(anomalies)[0]
                if len(anomaly_indices) > 0:
                    fig.add_trace(
                        go.Scatter(
                            x=anomaly_indices,
                            y=series[anomaly_indices],
                            mode='markers',
                            name='Anomalies',
                            marker=dict(color='red', size=8),
                            opacity=0.8
                        ),
                        row=row_idx, col=j+1
                    )
            
            row_idx += 1
        
        fig.update_layout(
            title=title,
            height=400 * n_methods,
            showlegend=False
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Interactive plot saved to {save_path}")
        
        fig.show()
    
    def plot_model_comparison(
        self,
        comparison_data: Dict[str, Dict[str, float]],
        title: str = "Model Comparison",
        save_path: Optional[str] = None,
        interactive: bool = False
    ) -> None:
        """Plot model comparison results.
        
        Args:
            comparison_data: Dictionary containing comparison metrics
            title: Plot title
            save_path: Path to save the plot
            interactive: Whether to create interactive plot
        """
        logger.info("Creating model comparison visualization")
        
        if interactive:
            self._plot_comparison_interactive(comparison_data, title, save_path)
        else:
            self._plot_comparison_static(comparison_data, title, save_path)
    
    def _plot_comparison_static(
        self,
        comparison_data: Dict[str, Dict[str, float]],
        title: str,
        save_path: Optional[str]
    ) -> None:
        """Create static comparison visualization."""
        methods = list(comparison_data.keys())
        metrics = list(comparison_data[methods[0]].keys())
        
        fig_size = config.get("visualization.figure_size", [12, 8])
        fig, axes = plt.subplots(1, len(metrics), figsize=fig_size)
        
        if len(metrics) == 1:
            axes = [axes]
        
        for i, metric in enumerate(metrics):
            values = [comparison_data[method].get(metric, 0) for method in methods]
            
            bars = axes[i].bar(methods, values)
            axes[i].set_title(f'{metric.replace("_", " ").title()}')
            axes[i].set_ylabel('Score')
            axes[i].tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', va='bottom')
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
    
    def _plot_comparison_interactive(
        self,
        comparison_data: Dict[str, Dict[str, float]],
        title: str,
        save_path: Optional[str]
    ) -> None:
        """Create interactive comparison visualization."""
        methods = list(comparison_data.keys())
        metrics = list(comparison_data[methods[0]].keys())
        
        fig = go.Figure()
        
        for metric in metrics:
            values = [comparison_data[method].get(metric, 0) for method in methods]
            
            fig.add_trace(
                go.Bar(
                    name=metric.replace("_", " ").title(),
                    x=methods,
                    y=values,
                    text=[f'{v:.3f}' for v in values],
                    textposition='auto'
                )
            )
        
        fig.update_layout(
            title=title,
            xaxis_title="Methods",
            yaxis_title="Score",
            barmode='group',
            height=500
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"Interactive plot saved to {save_path}")
        
        fig.show()
    
    def plot_time_series_summary(
        self,
        data: np.ndarray,
        title: str = "Time Series Summary",
        save_path: Optional[str] = None
    ) -> None:
        """Plot comprehensive time series summary.
        
        Args:
            data: Time series data
            title: Plot title
            save_path: Path to save the plot
        """
        logger.info("Creating time series summary visualization")
        
        fig_size = config.get("visualization.figure_size", [12, 8])
        fig, axes = plt.subplots(2, 2, figsize=fig_size)
        
        # Plot 1: All time series
        for i in range(min(10, data.shape[0])):  # Show first 10 series
            axes[0, 0].plot(data[i, :, 0], alpha=0.7, linewidth=1)
        axes[0, 0].set_title("Sample Time Series")
        axes[0, 0].set_xlabel("Time")
        axes[0, 0].set_ylabel("Value")
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Distribution of values
        all_values = data.ravel()
        axes[0, 1].hist(all_values, bins=50, alpha=0.7, edgecolor='black')
        axes[0, 1].set_title("Value Distribution")
        axes[0, 1].set_xlabel("Value")
        axes[0, 1].set_ylabel("Frequency")
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Mean and std across series
        mean_values = np.mean(data, axis=0).ravel()
        std_values = np.std(data, axis=0).ravel()
        time_points = np.arange(len(mean_values))
        
        axes[1, 0].plot(time_points, mean_values, 'b-', label='Mean', linewidth=2)
        axes[1, 0].fill_between(time_points, mean_values - std_values, mean_values + std_values,
                               alpha=0.3, label='±1 Std')
        axes[1, 0].set_title("Mean and Standard Deviation")
        axes[1, 0].set_xlabel("Time")
        axes[1, 0].set_ylabel("Value")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Correlation heatmap (sample)
        sample_data = data[:min(10, data.shape[0]), :, 0]
        correlation_matrix = np.corrcoef(sample_data)
        
        im = axes[1, 1].imshow(correlation_matrix, cmap='coolwarm', aspect='auto')
        axes[1, 1].set_title("Correlation Matrix (Sample)")
        axes[1, 1].set_xlabel("Series Index")
        axes[1, 1].set_ylabel("Series Index")
        
        # Add colorbar
        plt.colorbar(im, ax=axes[1, 1])
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
