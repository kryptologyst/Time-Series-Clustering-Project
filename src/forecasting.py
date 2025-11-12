"""Forecasting module with multiple models for time series prediction."""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    logging.warning("Prophet not available. Install with: pip install prophet")

try:
    from pmdarima import auto_arima
    PMDARIMA_AVAILABLE = True
except ImportError:
    PMDARIMA_AVAILABLE = False
    logging.warning("pmdarima not available. Install with: pip install pmdarima")

from .config import config

logger = logging.getLogger(__name__)


class LSTMModel(nn.Module):
    """LSTM neural network for time series forecasting."""
    
    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 50,
        num_layers: int = 2,
        output_size: int = 1,
        dropout: float = 0.2
    ) -> None:
        """Initialize LSTM model.
        
        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units
            num_layers: Number of LSTM layers
            output_size: Number of output features
            dropout: Dropout rate
        """
        super(LSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True
        )
        
        self.fc = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)
            
        Returns:
            Output tensor of shape (batch_size, output_size)
        """
        # Initialize hidden state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        
        # LSTM forward pass
        out, _ = self.lstm(x, (h0, c0))
        
        # Take the last output
        out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        
        return out


class GRUModel(nn.Module):
    """GRU neural network for time series forecasting."""
    
    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 50,
        num_layers: int = 2,
        output_size: int = 1,
        dropout: float = 0.2
    ) -> None:
        """Initialize GRU model.
        
        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units
            num_layers: Number of GRU layers
            output_size: Number of output features
            dropout: Dropout rate
        """
        super(GRUModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True
        )
        
        self.fc = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)
            
        Returns:
            Output tensor of shape (batch_size, output_size)
        """
        # Initialize hidden state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        
        # GRU forward pass
        out, _ = self.gru(x, h0)
        
        # Take the last output
        out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        
        return out


class TimeSeriesForecaster:
    """Comprehensive time series forecasting with multiple models."""
    
    def __init__(self, random_seed: Optional[int] = None) -> None:
        """Initialize time series forecaster.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed or config.get("data.random_seed", 42)
        self.models: Dict[str, any] = {}
        self.results: Dict[str, Dict] = {}
        
        # Set random seeds
        np.random.seed(self.random_seed)
        torch.manual_seed(self.random_seed)
        
        logger.info(f"Initialized TimeSeriesForecaster with seed: {self.random_seed}")
    
    def forecast_time_series(
        self,
        data: np.ndarray,
        models: Optional[List[str]] = None,
        forecast_horizon: Optional[int] = None,
        validation_split: Optional[float] = None
    ) -> Dict[str, Dict]:
        """Forecast time series using multiple models.
        
        Args:
            data: Time series data of shape (n_series, length, features)
            models: List of forecasting models to use
            forecast_horizon: Number of steps to forecast ahead
            validation_split: Fraction of data to use for validation
            
        Returns:
            Dictionary containing forecasting results for each model
        """
        models = models or config.get("forecasting.models", ["arima"])
        forecast_horizon = forecast_horizon or config.get("forecasting.forecast_horizon", 20)
        validation_split = validation_split or config.get("forecasting.validation_split", 0.2)
        
        logger.info(f"Forecasting time series with models: {models}")
        
        results = {}
        
        for model_name in models:
            logger.info(f"Running {model_name} forecasting")
            
            try:
                forecasts, evaluation = self._run_forecasting(
                    data, model_name, forecast_horizon, validation_split
                )
                
                results[model_name] = {
                    "forecasts": forecasts,
                    "evaluation": evaluation,
                    "model": self.models.get(model_name)
                }
                
                logger.info(f"{model_name} forecasting completed successfully")
                
            except Exception as e:
                logger.error(f"Error in {model_name} forecasting: {e}")
                results[model_name] = {"error": str(e)}
        
        self.results = results
        return results
    
    def _run_forecasting(
        self,
        data: np.ndarray,
        model_name: str,
        forecast_horizon: int,
        validation_split: float
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Run specific forecasting model.
        
        Args:
            data: Time series data
            model_name: Name of forecasting model
            forecast_horizon: Number of steps to forecast
            validation_split: Validation split ratio
            
        Returns:
            Tuple of (forecasts, evaluation_metrics)
        """
        if model_name == "arima":
            return self._arima_forecasting(data, forecast_horizon, validation_split)
        elif model_name == "prophet":
            return self._prophet_forecasting(data, forecast_horizon, validation_split)
        elif model_name == "lstm":
            return self._lstm_forecasting(data, forecast_horizon, validation_split)
        elif model_name == "gru":
            return self._gru_forecasting(data, forecast_horizon, validation_split)
        else:
            raise ValueError(f"Unknown forecasting model: {model_name}")
    
    def _arima_forecasting(
        self,
        data: np.ndarray,
        forecast_horizon: int,
        validation_split: float
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Perform ARIMA forecasting."""
        if not PMDARIMA_AVAILABLE:
            raise ImportError("pmdarima is required for ARIMA forecasting")
        
        forecasts = []
        evaluation_metrics = {"mae": [], "mse": [], "mape": []}
        
        for i in range(data.shape[0]):
            series = data[i, :, 0]  # Assuming single feature
            
            # Split data
            split_idx = int(len(series) * (1 - validation_split))
            train_data = series[:split_idx]
            test_data = series[split_idx:]
            
            try:
                # Fit ARIMA model
                model = auto_arima(
                    train_data,
                    seasonal=False,
                    stepwise=True,
                    suppress_warnings=True,
                    error_action="ignore"
                )
                
                # Forecast
                forecast = model.predict(n_periods=forecast_horizon)
                
                # Evaluate on test data if available
                if len(test_data) > 0:
                    test_forecast = model.predict(n_periods=len(test_data))
                    mae = mean_absolute_error(test_data, test_forecast)
                    mse = mean_squared_error(test_data, test_forecast)
                    mape = mean_absolute_percentage_error(test_data, test_forecast)
                    
                    evaluation_metrics["mae"].append(mae)
                    evaluation_metrics["mse"].append(mse)
                    evaluation_metrics["mape"].append(mape)
                
                forecasts.append(forecast)
                
            except Exception as e:
                logger.warning(f"ARIMA failed for series {i}: {e}")
                forecasts.append(np.zeros(forecast_horizon))
        
        # Average evaluation metrics
        avg_metrics = {}
        for metric, values in evaluation_metrics.items():
            if values:
                avg_metrics[metric] = np.mean(values)
            else:
                avg_metrics[metric] = np.nan
        
        return np.array(forecasts), avg_metrics
    
    def _prophet_forecasting(
        self,
        data: np.ndarray,
        forecast_horizon: int,
        validation_split: float
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Perform Prophet forecasting."""
        if not PROPHET_AVAILABLE:
            raise ImportError("Prophet is required for Prophet forecasting")
        
        forecasts = []
        evaluation_metrics = {"mae": [], "mse": [], "mape": []}
        
        for i in range(data.shape[0]):
            series = data[i, :, 0]
            
            # Create DataFrame for Prophet
            df = pd.DataFrame({
                'ds': pd.date_range(start='2020-01-01', periods=len(series), freq='D'),
                'y': series
            })
            
            # Split data
            split_idx = int(len(df) * (1 - validation_split))
            train_df = df[:split_idx]
            test_df = df[split_idx:]
            
            try:
                # Fit Prophet model
                model = Prophet()
                model.fit(train_df)
                
                # Create future dataframe
                future = model.make_future_dataframe(periods=forecast_horizon)
                forecast_df = model.predict(future)
                
                # Extract forecast values
                forecast_values = forecast_df['yhat'].iloc[-forecast_horizon:].values
                
                # Evaluate on test data if available
                if len(test_df) > 0:
                    test_forecast_df = model.predict(test_df[['ds']])
                    test_forecast = test_forecast_df['yhat'].values
                    
                    mae = mean_absolute_error(test_df['y'].values, test_forecast)
                    mse = mean_squared_error(test_df['y'].values, test_forecast)
                    mape = mean_absolute_percentage_error(test_df['y'].values, test_forecast)
                    
                    evaluation_metrics["mae"].append(mae)
                    evaluation_metrics["mse"].append(mse)
                    evaluation_metrics["mape"].append(mape)
                
                forecasts.append(forecast_values)
                
            except Exception as e:
                logger.warning(f"Prophet failed for series {i}: {e}")
                forecasts.append(np.zeros(forecast_horizon))
        
        # Average evaluation metrics
        avg_metrics = {}
        for metric, values in evaluation_metrics.items():
            if values:
                avg_metrics[metric] = np.mean(values)
            else:
                avg_metrics[metric] = np.nan
        
        return np.array(forecasts), avg_metrics
    
    def _lstm_forecasting(
        self,
        data: np.ndarray,
        forecast_horizon: int,
        validation_split: float
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Perform LSTM forecasting."""
        return self._neural_network_forecasting(
            data, forecast_horizon, validation_split, "lstm"
        )
    
    def _gru_forecasting(
        self,
        data: np.ndarray,
        forecast_horizon: int,
        validation_split: float
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Perform GRU forecasting."""
        return self._neural_network_forecasting(
            data, forecast_horizon, validation_split, "gru"
        )
    
    def _neural_network_forecasting(
        self,
        data: np.ndarray,
        forecast_horizon: int,
        validation_split: float,
        model_type: str
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Perform neural network forecasting (LSTM or GRU)."""
        forecasts = []
        evaluation_metrics = {"mae": [], "mse": [], "mape": []}
        
        sequence_length = 10  # Use last 10 points to predict next point
        
        for i in range(data.shape[0]):
            series = data[i, :, 0]
            
            # Prepare sequences
            X, y = self._create_sequences(series, sequence_length)
            
            if len(X) < 10:  # Need minimum data for training
                forecasts.append(np.zeros(forecast_horizon))
                continue
            
            # Split data
            split_idx = int(len(X) * (1 - validation_split))
            X_train, X_val = X[:split_idx], X[split_idx:]
            y_train, y_val = y[:split_idx], y[split_idx:]
            
            try:
                # Convert to tensors
                X_train_tensor = torch.FloatTensor(X_train).unsqueeze(-1)
                y_train_tensor = torch.FloatTensor(y_train)
                X_val_tensor = torch.FloatTensor(X_val).unsqueeze(-1)
                y_val_tensor = torch.FloatTensor(y_val)
                
                # Create model
                if model_type == "lstm":
                    model = LSTMModel(input_size=1, hidden_size=50, output_size=1)
                else:  # gru
                    model = GRUModel(input_size=1, hidden_size=50, output_size=1)
                
                # Training
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
                
                model.train()
                for epoch in range(50):  # Simple training loop
                    optimizer.zero_grad()
                    outputs = model(X_train_tensor)
                    loss = criterion(outputs.squeeze(), y_train_tensor)
                    loss.backward()
                    optimizer.step()
                
                # Forecasting
                model.eval()
                with torch.no_grad():
                    # Use last sequence to start forecasting
                    last_sequence = X[-1].reshape(1, sequence_length, 1)
                    last_sequence_tensor = torch.FloatTensor(last_sequence)
                    
                    forecast_values = []
                    current_sequence = last_sequence_tensor
                    
                    for _ in range(forecast_horizon):
                        pred = model(current_sequence)
                        forecast_values.append(pred.item())
                        
                        # Update sequence for next prediction
                        new_sequence = torch.cat([
                            current_sequence[:, 1:, :],
                            pred.unsqueeze(0).unsqueeze(-1)
                        ], dim=1)
                        current_sequence = new_sequence
                
                # Evaluate on validation data if available
                if len(X_val) > 0:
                    model.eval()
                    with torch.no_grad():
                        val_pred = model(X_val_tensor)
                        mae = mean_absolute_error(y_val_tensor.numpy(), val_pred.numpy())
                        mse = mean_squared_error(y_val_tensor.numpy(), val_pred.numpy())
                        mape = mean_absolute_percentage_error(y_val_tensor.numpy(), val_pred.numpy())
                        
                        evaluation_metrics["mae"].append(mae)
                        evaluation_metrics["mse"].append(mse)
                        evaluation_metrics["mape"].append(mape)
                
                forecasts.append(np.array(forecast_values))
                
            except Exception as e:
                logger.warning(f"{model_type.upper()} failed for series {i}: {e}")
                forecasts.append(np.zeros(forecast_horizon))
        
        # Average evaluation metrics
        avg_metrics = {}
        for metric, values in evaluation_metrics.items():
            if values:
                avg_metrics[metric] = np.mean(values)
            else:
                avg_metrics[metric] = np.nan
        
        return np.array(forecasts), avg_metrics
    
    def _create_sequences(self, data: np.ndarray, sequence_length: int) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for neural network training.
        
        Args:
            data: Time series data
            sequence_length: Length of input sequences
            
        Returns:
            Tuple of (X, y) where X are input sequences and y are target values
        """
        X, y = [], []
        
        for i in range(len(data) - sequence_length):
            X.append(data[i:i + sequence_length])
            y.append(data[i + sequence_length])
        
        return np.array(X), np.array(y)
    
    def get_best_forecasting_model(self, metric: str = "mae") -> Optional[Dict]:
        """Get the best forecasting model based on specified metric.
        
        Args:
            metric: Metric to use for comparison
            
        Returns:
            Best forecasting result or None if no results available
        """
        if not self.results:
            logger.warning("No forecasting results available")
            return None
        
        best_score = np.inf
        best_result = None
        
        for key, result in self.results.items():
            if "error" in result:
                continue
            
            evaluation = result.get("evaluation", {})
            score = evaluation.get(metric, np.inf)
            
            if score < best_score:
                best_score = score
                best_result = result
        
        if best_result:
            logger.info(f"Best forecasting model: {metric}={best_score:.3f}")
        
        return best_result
