#!/usr/bin/env python3
"""
Demo script for Time Series Analysis Project

This script demonstrates the basic functionality of the time series analysis package.
Run this script to see a quick demonstration of all features.
"""

import sys
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.main import TimeSeriesAnalysisApp

def main():
    """Run the demo."""
    print("🚀 Time Series Analysis Demo")
    print("=" * 50)
    
    # Setup logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    
    try:
        # Initialize the application
        print("\n📊 Initializing Time Series Analysis App...")
        app = TimeSeriesAnalysisApp(random_seed=42)
        
        # Generate data
        print("\n🔧 Generating synthetic time series data...")
        data, true_labels = app.generate_data(
            n_series=30,
            length=40,
            n_clusters=3,
            realistic=False
        )
        print(f"   Generated {data.shape[0]} time series of length {data.shape[1]}")
        
        # Preprocess data
        print("\n⚙️  Preprocessing data...")
        processed_data = app.preprocess_data(normalize=True)
        print("   Data normalized successfully")
        
        # Run clustering analysis
        print("\n🔍 Running clustering analysis...")
        clustering_results = app.run_clustering_analysis(
            algorithms=["kmeans"],
            metrics=["dtw"],
            n_clusters=3
        )
        
        best_clustering = app.clusterer.get_best_clustering()
        if best_clustering:
            print(f"   Best clustering: {best_clustering['algorithm']}_{best_clustering['metric']}")
            print(f"   Silhouette score: {best_clustering['evaluation']['silhouette_score']:.3f}")
        
        # Run forecasting analysis
        print("\n🔮 Running forecasting analysis...")
        forecasting_results = app.run_forecasting_analysis(
            models=["lstm"],  # Using LSTM for faster execution
            forecast_horizon=15
        )
        
        best_forecasting = app.forecaster.get_best_forecasting_model()
        if best_forecasting:
            print(f"   Best forecasting model: LSTM")
            print(f"   MAE: {best_forecasting['evaluation']['mae']:.3f}")
        
        # Run anomaly detection analysis
        print("\n🚨 Running anomaly detection analysis...")
        anomaly_results = app.run_anomaly_detection_analysis(
            methods=["isolation_forest"],
            contamination=0.1
        )
        
        best_anomaly = app.anomaly_detector.get_best_anomaly_detector()
        if best_anomaly:
            print(f"   Best anomaly detection: Isolation Forest")
            print(f"   Anomaly rate: {best_anomaly['evaluation']['anomaly_rate']:.2%}")
        
        # Get summary
        print("\n📋 Analysis Summary:")
        summary = app.get_analysis_summary()
        
        data_info = summary["data_info"]
        print(f"   Data shape: {data_info['shape']}")
        print(f"   Number of series: {data_info['n_series']}")
        print(f"   Series length: {data_info['length']}")
        
        if summary["clustering_results"]:
            clustering_info = summary["clustering_results"]
            print(f"   Clustering: {clustering_info['n_methods_tested']} methods tested")
            print(f"   Best method: {clustering_info['best_method']}")
        
        if summary["forecasting_results"]:
            forecasting_info = summary["forecasting_results"]
            print(f"   Forecasting: {forecasting_info['n_methods_tested']} methods tested")
            print(f"   Best MAE: {forecasting_info['best_mae']:.3f}")
        
        if summary["anomaly_results"]:
            anomaly_info = summary["anomaly_results"]
            print(f"   Anomaly Detection: {anomaly_info['n_methods_tested']} methods tested")
            print(f"   Best F1: {anomaly_info['best_f1']:.3f}")
        
        print("\n✅ Demo completed successfully!")
        print("\n🎯 Next Steps:")
        print("   1. Run 'streamlit run app.py' for interactive web interface")
        print("   2. Run 'python cli.py --help' for command-line options")
        print("   3. Check 'notebooks/quick_start.ipynb' for detailed examples")
        print("   4. Read 'README.md' for comprehensive documentation")
        
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        logging.error(f"Demo failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
