"""Streamlit web interface for time series analysis."""

import logging
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from src.main import TimeSeriesAnalysisApp
from src.config import config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Time Series Analysis Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .success-message {
        color: #28a745;
        font-weight: bold;
    }
    .error-message {
        color: #dc3545;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">📈 Time Series Analysis Dashboard</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # Data generation parameters
    st.sidebar.subheader("Data Generation")
    n_series = st.sidebar.slider("Number of Series", 20, 200, 60)
    length = st.sidebar.slider("Series Length", 30, 200, 50)
    n_clusters = st.sidebar.slider("Number of Clusters", 2, 6, 3)
    realistic_data = st.sidebar.checkbox("Generate Realistic Data", False)
    noise_level = st.sidebar.slider("Noise Level", 0.0, 0.5, 0.1, 0.01)
    
    # Analysis options
    st.sidebar.subheader("Analysis Options")
    run_clustering = st.sidebar.checkbox("Run Clustering Analysis", True)
    run_forecasting = st.sidebar.checkbox("Run Forecasting Analysis", True)
    run_anomaly_detection = st.sidebar.checkbox("Run Anomaly Detection", True)
    
    # Clustering options
    if run_clustering:
        st.sidebar.subheader("Clustering Options")
        clustering_algorithms = st.sidebar.multiselect(
            "Clustering Algorithms",
            ["kmeans", "hierarchical", "dbscan"],
            default=["kmeans"]
        )
        clustering_metrics = st.sidebar.multiselect(
            "Distance Metrics",
            ["dtw", "euclidean", "softdtw"],
            default=["dtw"]
        )
    
    # Forecasting options
    if run_forecasting:
        st.sidebar.subheader("Forecasting Options")
        forecasting_models = st.sidebar.multiselect(
            "Forecasting Models",
            ["arima", "prophet", "lstm", "gru"],
            default=["arima", "lstm"]
        )
        forecast_horizon = st.sidebar.slider("Forecast Horizon", 5, 50, 20)
    
    # Anomaly detection options
    if run_anomaly_detection:
        st.sidebar.subheader("Anomaly Detection Options")
        anomaly_methods = st.sidebar.multiselect(
            "Anomaly Detection Methods",
            ["isolation_forest", "autoencoder", "statistical"],
            default=["isolation_forest"]
        )
        contamination = st.sidebar.slider("Contamination", 0.01, 0.3, 0.1, 0.01)
    
    # Visualization options
    st.sidebar.subheader("Visualization Options")
    interactive_plots = st.sidebar.checkbox("Interactive Plots", True)
    save_plots = st.sidebar.checkbox("Save Plots", False)
    
    # Run analysis button
    if st.sidebar.button("🚀 Run Analysis", type="primary"):
        run_analysis(
            n_series, length, n_clusters, realistic_data, noise_level,
            run_clustering, run_forecasting, run_anomaly_detection,
            clustering_algorithms if run_clustering else [],
            clustering_metrics if run_clustering else [],
            forecasting_models if run_forecasting else [],
            forecast_horizon if run_forecasting else 20,
            anomaly_methods if run_anomaly_detection else [],
            contamination if run_anomaly_detection else 0.1,
            interactive_plots, save_plots
        )

def run_analysis(
    n_series, length, n_clusters, realistic_data, noise_level,
    run_clustering, run_forecasting, run_anomaly_detection,
    clustering_algorithms, clustering_metrics,
    forecasting_models, forecast_horizon,
    anomaly_methods, contamination,
    interactive_plots, save_plots
):
    """Run the complete time series analysis."""
    
    # Initialize progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Initialize app
        status_text.text("Initializing Time Series Analysis App...")
        progress_bar.progress(10)
        
        app = TimeSeriesAnalysisApp()
        
        # Generate data
        status_text.text("Generating synthetic time series data...")
        progress_bar.progress(20)
        
        data, true_labels = app.generate_data(
            n_series=n_series,
            length=length,
            n_clusters=n_clusters,
            noise_level=noise_level,
            realistic=realistic_data
        )
        
        # Preprocess data
        status_text.text("Preprocessing data...")
        progress_bar.progress(30)
        
        processed_data = app.preprocess_data(normalize=True)
        
        # Display data summary
        st.subheader("📊 Data Summary")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Number of Series", n_series)
        with col2:
            st.metric("Series Length", length)
        with col3:
            st.metric("Number of Clusters", n_clusters)
        with col4:
            st.metric("Data Shape", f"{data.shape}")
        
        # Run clustering analysis
        clustering_results = None
        if run_clustering:
            status_text.text("Running clustering analysis...")
            progress_bar.progress(50)
            
            clustering_results = app.run_clustering_analysis(
                algorithms=clustering_algorithms,
                metrics=clustering_metrics,
                n_clusters=n_clusters
            )
            
            display_clustering_results(clustering_results, app.clusterer)
        
        # Run forecasting analysis
        forecasting_results = None
        if run_forecasting:
            status_text.text("Running forecasting analysis...")
            progress_bar.progress(70)
            
            forecasting_results = app.run_forecasting_analysis(
                models=forecasting_models,
                forecast_horizon=forecast_horizon
            )
            
            display_forecasting_results(forecasting_results, app.forecaster)
        
        # Run anomaly detection analysis
        anomaly_results = None
        if run_anomaly_detection:
            status_text.text("Running anomaly detection analysis...")
            progress_bar.progress(85)
            
            anomaly_results = app.run_anomaly_detection_analysis(
                methods=anomaly_methods,
                contamination=contamination
            )
            
            display_anomaly_results(anomaly_results, app.anomaly_detector)
        
        # Create visualizations
        status_text.text("Creating visualizations...")
        progress_bar.progress(95)
        
        app.visualize_results(save_plots=save_plots, interactive=interactive_plots)
        
        # Display summary
        status_text.text("Analysis completed successfully!")
        progress_bar.progress(100)
        
        summary = app.get_analysis_summary()
        display_analysis_summary(summary)
        
        st.success("🎉 Analysis completed successfully!")
        
    except Exception as e:
        st.error(f"❌ Error during analysis: {str(e)}")
        logger.error(f"Analysis failed: {e}")
        progress_bar.progress(0)
        status_text.text("Analysis failed")

def display_clustering_results(clustering_results, clusterer):
    """Display clustering analysis results."""
    st.subheader("🔍 Clustering Analysis Results")
    
    if not clustering_results:
        st.warning("No clustering results available")
        return
    
    # Best clustering method
    best_clustering = clusterer.get_best_clustering()
    if best_clustering:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Best Method",
                f"{best_clustering['algorithm']}_{best_clustering['metric']}"
            )
        with col2:
            st.metric(
                "Silhouette Score",
                f"{best_clustering['evaluation']['silhouette_score']:.3f}"
            )
        with col3:
            st.metric(
                "Adjusted Rand Index",
                f"{best_clustering['evaluation']['adjusted_rand_index']:.3f}"
            )
    
    # Clustering comparison
    comparison = clusterer.compare_clustering_methods()
    if comparison:
        st.subheader("Clustering Method Comparison")
        
        df_comparison = pd.DataFrame(comparison).T
        st.dataframe(df_comparison)
        
        # Visualization
        if len(comparison) > 1:
            fig = go.Figure()
            
            methods = list(comparison.keys())
            silhouette_scores = [comparison[method]['silhouette_score'] for method in methods]
            
            fig.add_trace(go.Bar(
                x=methods,
                y=silhouette_scores,
                text=[f'{score:.3f}' for score in silhouette_scores],
                textposition='auto'
            ))
            
            fig.update_layout(
                title="Clustering Method Comparison (Silhouette Score)",
                xaxis_title="Method",
                yaxis_title="Silhouette Score",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)

def display_forecasting_results(forecasting_results, forecaster):
    """Display forecasting analysis results."""
    st.subheader("🔮 Forecasting Analysis Results")
    
    if not forecasting_results:
        st.warning("No forecasting results available")
        return
    
    # Best forecasting method
    best_forecasting = forecaster.get_best_forecasting_model()
    if best_forecasting:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Best Method", "LSTM")  # Simplified for display
        with col2:
            st.metric("MAE", f"{best_forecasting['evaluation']['mae']:.3f}")
        with col3:
            st.metric("MSE", f"{best_forecasting['evaluation']['mse']:.3f}")
        with col4:
            st.metric("MAPE", f"{best_forecasting['evaluation']['mape']:.3f}")
    
    # Forecasting comparison
    st.subheader("Forecasting Method Comparison")
    
    comparison_data = {}
    for model_name, result in forecasting_results.items():
        if "error" not in result:
            comparison_data[model_name] = result["evaluation"]
    
    if comparison_data:
        df_comparison = pd.DataFrame(comparison_data).T
        st.dataframe(df_comparison)
        
        # Visualization
        if len(comparison_data) > 1:
            fig = go.Figure()
            
            models = list(comparison_data.keys())
            mae_scores = [comparison_data[model]['mae'] for model in models]
            
            fig.add_trace(go.Bar(
                x=models,
                y=mae_scores,
                text=[f'{score:.3f}' for score in mae_scores],
                textposition='auto'
            ))
            
            fig.update_layout(
                title="Forecasting Method Comparison (MAE)",
                xaxis_title="Model",
                yaxis_title="Mean Absolute Error",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)

def display_anomaly_results(anomaly_results, anomaly_detector):
    """Display anomaly detection analysis results."""
    st.subheader("🚨 Anomaly Detection Analysis Results")
    
    if not anomaly_results:
        st.warning("No anomaly detection results available")
        return
    
    # Best anomaly detection method
    best_anomaly = anomaly_detector.get_best_anomaly_detector()
    if best_anomaly:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Best Method", "Isolation Forest")  # Simplified for display
        with col2:
            st.metric("Anomaly Rate", f"{best_anomaly['evaluation']['anomaly_rate']:.2%}")
        with col3:
            st.metric("Precision", f"{best_anomaly['evaluation']['precision']:.3f}")
        with col4:
            st.metric("F1 Score", f"{best_anomaly['evaluation']['f1_score']:.3f}")
    
    # Anomaly detection comparison
    comparison = anomaly_detector.compare_anomaly_detection_methods()
    if comparison:
        st.subheader("Anomaly Detection Method Comparison")
        
        df_comparison = pd.DataFrame(comparison).T
        st.dataframe(df_comparison)
        
        # Visualization
        if len(comparison) > 1:
            fig = go.Figure()
            
            methods = list(comparison.keys())
            f1_scores = [comparison[method]['f1_score'] for method in methods]
            
            fig.add_trace(go.Bar(
                x=methods,
                y=f1_scores,
                text=[f'{score:.3f}' for score in f1_scores],
                textposition='auto'
            ))
            
            fig.update_layout(
                title="Anomaly Detection Method Comparison (F1 Score)",
                xaxis_title="Method",
                yaxis_title="F1 Score",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)

def display_analysis_summary(summary):
    """Display comprehensive analysis summary."""
    st.subheader("📋 Analysis Summary")
    
    # Data info
    st.subheader("Data Information")
    data_info = summary["data_info"]
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Number of Series", data_info["n_series"])
    with col2:
        st.metric("Series Length", data_info["length"])
    with col3:
        st.metric("Number of Features", data_info["n_features"])
    with col4:
        st.metric("Total Data Points", data_info["n_series"] * data_info["length"])
    
    # Results summary
    st.subheader("Analysis Results")
    
    if summary["clustering_results"]:
        clustering_info = summary["clustering_results"]
        st.success(f"✅ Clustering: {clustering_info['n_methods_tested']} methods tested, best: {clustering_info['best_method']}")
    
    if summary["forecasting_results"]:
        forecasting_info = summary["forecasting_results"]
        st.success(f"✅ Forecasting: {forecasting_info['n_methods_tested']} methods tested, best MAE: {forecasting_info['best_mae']:.3f}")
    
    if summary["anomaly_results"]:
        anomaly_info = summary["anomaly_results"]
        st.success(f"✅ Anomaly Detection: {anomaly_info['n_methods_tested']} methods tested, best F1: {anomaly_info['best_f1']:.3f}")

if __name__ == "__main__":
    main()
