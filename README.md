# Time Series Clustering Project

A comprehensive Python package for time series analysis featuring clustering, forecasting, and anomaly detection capabilities. This project demonstrates state-of-the-art methods for time series analysis with a clean, modular architecture and interactive web interface.

## Features

### Core Capabilities
- **Time Series Clustering**: Multiple algorithms (KMeans, Hierarchical, DBSCAN) with various distance metrics (DTW, Euclidean, SoftDTW)
- **Forecasting**: ARIMA, Prophet, LSTM, and GRU models for time series prediction
- **Anomaly Detection**: Isolation Forest, Autoencoder, and statistical methods
- **Data Generation**: Synthetic and realistic time series data generation
- **Preprocessing**: Normalization, detrending, and smoothing utilities

### Modern Architecture
- **Type Hints**: Full type annotation support for Python 3.10+
- **Configuration Management**: YAML-based configuration system
- **Logging**: Comprehensive logging throughout the application
- **Modular Design**: Clean separation of concerns with dedicated modules
- **Error Handling**: Robust error handling and validation

### User Interfaces
- **Streamlit Web App**: Interactive dashboard for exploration and analysis
- **Command Line Interface**: Full-featured CLI for batch processing
- **Python API**: Clean, intuitive API for programmatic usage

### Visualization
- **Static Plots**: Matplotlib and Seaborn for publication-ready figures
- **Interactive Plots**: Plotly for dynamic, interactive visualizations
- **Comprehensive Charts**: Clustering results, forecasting comparisons, anomaly detection, and model performance

## Installation

### Prerequisites
- Python 3.10 or higher
- pip package manager

### Quick Start
```bash
# Clone the repository
git clone https://github.com/kryptologyst/Time-Series-Clustering-Project.git
cd Time-Series-Clustering-Project

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app.py
```

### Development Setup
```bash
# Install development dependencies
pip install -r requirements.txt
pip install pytest pytest-cov black flake8 mypy

# Run tests
pytest tests/ -v

# Format code
black src/ tests/

# Lint code
flake8 src/ tests/

# Type checking
mypy src/
```

## Usage

### Streamlit Web Interface

Launch the interactive web dashboard:

```bash
streamlit run app.py
```

The web interface provides:
- Interactive parameter configuration
- Real-time analysis execution
- Dynamic visualizations
- Results comparison and export

### Command Line Interface

Run complete analysis pipeline:

```bash
python cli.py --n-series 100 --length 200 --clusters 4 --save-plots
```

Run specific analysis types:

```bash
# Clustering only
python cli.py --clustering-only --algorithms kmeans hierarchical --metrics dtw euclidean

# Forecasting only
python cli.py --forecasting-only --models arima lstm --forecast-horizon 30

# Anomaly detection only
python cli.py --anomaly-only --anomaly-methods isolation_forest autoencoder
```

### Python API

Programmatic usage:

```python
from src.main import TimeSeriesAnalysisApp

# Initialize the application
app = TimeSeriesAnalysisApp(random_seed=42)

# Generate synthetic data
data, labels = app.generate_data(n_series=60, length=50, n_clusters=3)

# Run complete analysis
results = app.run_complete_analysis(
    n_series=60,
    length=50,
    n_clusters=3,
    realistic=False,
    save_plots=True,
    interactive=True
)

# Access results
summary = results["summary"]
clustering_results = results["clustering_results"]
forecasting_results = results["forecasting_results"]
anomaly_results = results["anomaly_results"]
```

### Individual Components

```python
from src.data_generation import TimeSeriesGenerator, TimeSeriesPreprocessor
from src.clustering import TimeSeriesClusterer
from src.forecasting import TimeSeriesForecaster
from src.anomaly_detection import TimeSeriesAnomalyDetector
from src.visualization import TimeSeriesVisualizer

# Data generation
generator = TimeSeriesGenerator()
data, labels = generator.generate_synthetic_data(n_series=100, length=200)

# Preprocessing
preprocessor = TimeSeriesPreprocessor()
normalized_data = preprocessor.normalize(data, method="standard")

# Clustering
clusterer = TimeSeriesClusterer()
clustering_results = clusterer.cluster_time_series(data, algorithms=["kmeans"])

# Forecasting
forecaster = TimeSeriesForecaster()
forecasting_results = forecaster.forecast_time_series(data, models=["lstm"])

# Anomaly detection
detector = TimeSeriesAnomalyDetector()
anomaly_results = detector.detect_anomalies(data, methods=["isolation_forest"])

# Visualization
visualizer = TimeSeriesVisualizer()
visualizer.plot_time_series_clusters(data, clustering_results["kmeans_dtw"]["labels"])
```

## Project Structure

```
time-series-analysis/
├── src/                          # Source code
│   ├── __init__.py              # Package initialization
│   ├── main.py                  # Main application class
│   ├── config.py                # Configuration management
│   ├── data_generation.py       # Data generation and preprocessing
│   ├── clustering.py            # Clustering algorithms
│   ├── forecasting.py           # Forecasting models
│   ├── anomaly_detection.py     # Anomaly detection methods
│   └── visualization.py         # Visualization utilities
├── tests/                       # Unit tests
│   └── test_time_series_analysis.py
├── config/                      # Configuration files
│   └── config.yaml             # Main configuration
├── data/                        # Data storage
├── models/                      # Model storage
├── notebooks/                   # Jupyter notebooks
├── plots/                       # Generated plots
├── logs/                        # Log files
├── app.py                       # Streamlit web application
├── cli.py                       # Command line interface
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore rules
└── README.md                    # This file
```

## Configuration

The application uses YAML configuration files for flexible parameter management. Key configuration sections:

### Data Generation
```yaml
data:
  n_series: 60
  length: 50
  n_clusters: 3
  noise_level: 0.1
  random_seed: 42
```

### Clustering
```yaml
clustering:
  algorithms: ["kmeans", "hierarchical", "dbscan"]
  metrics: ["dtw", "euclidean", "softdtw"]
  max_iter: 10
```

### Forecasting
```yaml
forecasting:
  models: ["arima", "prophet", "lstm", "gru"]
  forecast_horizon: 20
  validation_split: 0.2
```

### Anomaly Detection
```yaml
anomaly_detection:
  methods: ["isolation_forest", "autoencoder", "statistical"]
  contamination: 0.1
```

## Algorithms and Methods

### Clustering Algorithms
- **KMeans**: Classic centroid-based clustering with DTW distance
- **Hierarchical**: Agglomerative clustering with various linkage methods
- **DBSCAN**: Density-based clustering for irregular cluster shapes

### Distance Metrics
- **DTW (Dynamic Time Warping)**: Handles temporal misalignment
- **Euclidean**: Standard L2 distance for aligned time series
- **SoftDTW**: Differentiable approximation of DTW

### Forecasting Models
- **ARIMA**: Auto-regressive integrated moving average
- **Prophet**: Facebook's forecasting tool with trend and seasonality
- **LSTM**: Long Short-Term Memory neural networks
- **GRU**: Gated Recurrent Unit neural networks

### Anomaly Detection Methods
- **Isolation Forest**: Unsupervised anomaly detection using isolation
- **Autoencoder**: Neural network-based reconstruction error detection
- **Statistical**: Z-score and IQR-based statistical methods

## Performance and Scalability

### Optimization Features
- **Vectorized Operations**: NumPy-based efficient computations
- **Parallel Processing**: Support for multi-core processing where applicable
- **Memory Management**: Efficient memory usage for large datasets
- **Caching**: Model and result caching for repeated operations

### Scalability Considerations
- **Batch Processing**: CLI support for large-scale batch operations
- **Configuration Management**: Flexible parameter tuning for different scales
- **Modular Architecture**: Easy extension and customization

## Testing

The project includes comprehensive unit tests covering:

- Data generation and preprocessing
- Clustering algorithms and evaluation
- Forecasting models and metrics
- Anomaly detection methods
- Integration tests for complete pipelines
- Configuration management

Run tests:
```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_time_series_analysis.py -v
```

## Contributing

### Development Guidelines
1. Follow PEP 8 style guidelines
2. Add type hints to all functions
3. Include comprehensive docstrings
4. Write unit tests for new functionality
5. Update documentation for new features

### Code Quality
- **Formatting**: Use Black for code formatting
- **Linting**: Use Flake8 for code linting
- **Type Checking**: Use MyPy for static type checking
- **Testing**: Maintain high test coverage

## Examples

### Basic Clustering Example
```python
from src.main import TimeSeriesAnalysisApp

app = TimeSeriesAnalysisApp()
data, labels = app.generate_data(n_series=50, length=100, n_clusters=3)
clustering_results = app.run_clustering_analysis()
best_clustering = app.clusterer.get_best_clustering()
print(f"Best method: {best_clustering['algorithm']}_{best_clustering['metric']}")
```

### Forecasting Example
```python
forecasting_results = app.run_forecasting_analysis(models=["lstm", "arima"])
best_forecasting = app.forecaster.get_best_forecasting_model()
print(f"Best MAE: {best_forecasting['evaluation']['mae']:.3f}")
```

### Anomaly Detection Example
```python
anomaly_results = app.run_anomaly_detection_analysis(methods=["isolation_forest"])
best_anomaly = app.anomaly_detector.get_best_anomaly_detector()
print(f"Anomaly rate: {best_anomaly['evaluation']['anomaly_rate']:.2%}")
```

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed
   ```bash
   pip install -r requirements.txt
   ```

2. **Memory Issues**: Reduce dataset size or use data preprocessing
   ```python
   app.generate_data(n_series=20, length=50)  # Smaller dataset
   ```

3. **Model Training Failures**: Check data quality and parameters
   ```python
   app.preprocess_data(normalize=True, detrend=True)  # Better preprocessing
   ```

### Performance Tips

1. **Use Appropriate Algorithms**: Choose algorithms based on data characteristics
2. **Preprocess Data**: Normalize and clean data before analysis
3. **Tune Parameters**: Adjust configuration parameters for your use case
4. **Monitor Resources**: Use logging to monitor memory and CPU usage

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- **tslearn**: Time series machine learning library
- **scikit-learn**: Machine learning algorithms
- **Prophet**: Facebook's forecasting tool
- **PyTorch**: Deep learning framework
- **Streamlit**: Web application framework
- **Plotly**: Interactive visualization library

## Future Enhancements

- **Real-time Analysis**: Support for streaming time series data
- **More Algorithms**: Additional clustering, forecasting, and anomaly detection methods
- **Cloud Integration**: Support for cloud-based processing and storage
- **Advanced Visualization**: More sophisticated visualization options
- **Model Persistence**: Save and load trained models
- **Hyperparameter Optimization**: Automated parameter tuning
- **Ensemble Methods**: Combine multiple models for better performance

## Support

For questions, issues, or contributions:
- Create an issue in the repository
- Check the documentation and examples
- Review the test cases for usage patterns

---

**Note**: This project is designed for educational and research purposes. For production use, consider additional validation, monitoring, and security measures.
# Time-Series-Clustering-Project
