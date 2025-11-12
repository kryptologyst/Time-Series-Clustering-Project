"""Time Series Analysis Package."""

__version__ = "1.0.0"
__author__ = "Time Series Analysis Team"

from .main import TimeSeriesAnalysisApp
from .config import config
from .data_generation import TimeSeriesGenerator, TimeSeriesPreprocessor
from .clustering import TimeSeriesClusterer
from .forecasting import TimeSeriesForecaster
from .anomaly_detection import TimeSeriesAnomalyDetector
from .visualization import TimeSeriesVisualizer

__all__ = [
    "TimeSeriesAnalysisApp",
    "config",
    "TimeSeriesGenerator",
    "TimeSeriesPreprocessor",
    "TimeSeriesClusterer",
    "TimeSeriesForecaster",
    "TimeSeriesAnomalyDetector",
    "TimeSeriesVisualizer"
]
