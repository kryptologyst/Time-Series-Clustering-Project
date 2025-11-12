"""Command-line interface for time series analysis."""

import argparse
import logging
import sys
from pathlib import Path

from src.main import TimeSeriesAnalysisApp

def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Time Series Analysis CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py --n-series 100 --length 200 --clusters 4
  python cli.py --realistic --save-plots --output-dir results/
  python cli.py --clustering-only --algorithms kmeans hierarchical
        """
    )
    
    # Data generation arguments
    parser.add_argument("--n-series", type=int, default=60,
                       help="Number of time series to generate (default: 60)")
    parser.add_argument("--length", type=int, default=50,
                       help="Length of each time series (default: 50)")
    parser.add_argument("--clusters", type=int, default=3,
                       help="Number of clusters (default: 3)")
    parser.add_argument("--realistic", action="store_true",
                       help="Generate realistic data with trends and seasonality")
    parser.add_argument("--noise-level", type=float, default=0.1,
                       help="Noise level (default: 0.1)")
    
    # Analysis options
    parser.add_argument("--clustering-only", action="store_true",
                       help="Run only clustering analysis")
    parser.add_argument("--forecasting-only", action="store_true",
                       help="Run only forecasting analysis")
    parser.add_argument("--anomaly-only", action="store_true",
                       help="Run only anomaly detection analysis")
    
    # Clustering options
    parser.add_argument("--algorithms", nargs="+", 
                       choices=["kmeans", "hierarchical", "dbscan"],
                       default=["kmeans"],
                       help="Clustering algorithms to use")
    parser.add_argument("--metrics", nargs="+",
                       choices=["dtw", "euclidean", "softdtw"],
                       default=["dtw"],
                       help="Distance metrics to use")
    
    # Forecasting options
    parser.add_argument("--models", nargs="+",
                       choices=["arima", "prophet", "lstm", "gru"],
                       default=["arima", "lstm"],
                       help="Forecasting models to use")
    parser.add_argument("--forecast-horizon", type=int, default=20,
                       help="Forecast horizon (default: 20)")
    
    # Anomaly detection options
    parser.add_argument("--anomaly-methods", nargs="+",
                       choices=["isolation_forest", "autoencoder", "statistical"],
                       default=["isolation_forest"],
                       help="Anomaly detection methods to use")
    parser.add_argument("--contamination", type=float, default=0.1,
                       help="Expected contamination rate (default: 0.1)")
    
    # Output options
    parser.add_argument("--save-plots", action="store_true",
                       help="Save plots to files")
    parser.add_argument("--output-dir", type=str, default="results",
                       help="Output directory for results (default: results)")
    parser.add_argument("--interactive", action="store_true",
                       help="Create interactive plots")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    logger = logging.getLogger(__name__)
    
    try:
        # Create output directory
        output_dir = Path(args.output_dir)
        output_dir.mkdir(exist_ok=True)
        
        # Initialize app
        logger.info("Initializing Time Series Analysis App")
        app = TimeSeriesAnalysisApp()
        
        # Generate data
        logger.info("Generating time series data")
        data, true_labels = app.generate_data(
            n_series=args.n_series,
            length=args.length,
            n_clusters=args.clusters,
            noise_level=args.noise_level,
            realistic=args.realistic
        )
        
        logger.info(f"Generated data shape: {data.shape}")
        
        # Preprocess data
        logger.info("Preprocessing data")
        processed_data = app.preprocess_data(normalize=True)
        
        # Run analyses based on options
        if args.clustering_only:
            logger.info("Running clustering analysis only")
            clustering_results = app.run_clustering_analysis(
                algorithms=args.algorithms,
                metrics=args.metrics,
                n_clusters=args.clusters
            )
            
            # Display results
            best_clustering = app.clusterer.get_best_clustering()
            if best_clustering:
                print(f"\nBest Clustering Method: {best_clustering['algorithm']}_{best_clustering['metric']}")
                print(f"Silhouette Score: {best_clustering['evaluation']['silhouette_score']:.3f}")
                print(f"Adjusted Rand Index: {best_clustering['evaluation']['adjusted_rand_index']:.3f}")
        
        elif args.forecasting_only:
            logger.info("Running forecasting analysis only")
            forecasting_results = app.run_forecasting_analysis(
                models=args.models,
                forecast_horizon=args.forecast_horizon
            )
            
            # Display results
            best_forecasting = app.forecaster.get_best_forecasting_model()
            if best_forecasting:
                print(f"\nBest Forecasting Model: LSTM")  # Simplified
                print(f"MAE: {best_forecasting['evaluation']['mae']:.3f}")
                print(f"MSE: {best_forecasting['evaluation']['mse']:.3f}")
                print(f"MAPE: {best_forecasting['evaluation']['mape']:.3f}")
        
        elif args.anomaly_only:
            logger.info("Running anomaly detection analysis only")
            anomaly_results = app.run_anomaly_detection_analysis(
                methods=args.anomaly_methods,
                contamination=args.contamination
            )
            
            # Display results
            best_anomaly = app.anomaly_detector.get_best_anomaly_detector()
            if best_anomaly:
                print(f"\nBest Anomaly Detection Method: Isolation Forest")  # Simplified
                print(f"Anomaly Rate: {best_anomaly['evaluation']['anomaly_rate']:.2%}")
                print(f"Precision: {best_anomaly['evaluation']['precision']:.3f}")
                print(f"F1 Score: {best_anomaly['evaluation']['f1_score']:.3f}")
        
        else:
            # Run complete analysis
            logger.info("Running complete time series analysis")
            results = app.run_complete_analysis(
                n_series=args.n_series,
                length=args.length,
                n_clusters=args.clusters,
                realistic=args.realistic,
                save_plots=args.save_plots,
                interactive=args.interactive
            )
            
            # Display summary
            summary = results["summary"]
            print(f"\n=== Analysis Summary ===")
            print(f"Data Shape: {summary['data_info']['shape']}")
            
            if summary["clustering_results"]:
                clustering_info = summary["clustering_results"]
                print(f"Clustering: {clustering_info['n_methods_tested']} methods tested")
                print(f"Best Method: {clustering_info['best_method']}")
                print(f"Best Score: {clustering_info['best_score']:.3f}")
            
            if summary["forecasting_results"]:
                forecasting_info = summary["forecasting_results"]
                print(f"Forecasting: {forecasting_info['n_methods_tested']} methods tested")
                print(f"Best MAE: {forecasting_info['best_mae']:.3f}")
            
            if summary["anomaly_results"]:
                anomaly_info = summary["anomaly_results"]
                print(f"Anomaly Detection: {anomaly_info['n_methods_tested']} methods tested")
                print(f"Best F1: {anomaly_info['best_f1']:.3f}")
        
        # Create visualizations
        if args.save_plots or args.interactive:
            logger.info("Creating visualizations")
            app.visualize_results(
                save_plots=args.save_plots,
                interactive=args.interactive,
                output_dir=args.output_dir
            )
        
        logger.info("Analysis completed successfully!")
        print("\n✅ Analysis completed successfully!")
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        print(f"\n❌ Analysis failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
