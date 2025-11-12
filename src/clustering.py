"""Enhanced clustering module for time series analysis."""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score
from tslearn.clustering import TimeSeriesKMeans
from tslearn.metrics import cdist_dtw, cdist_soft_dtw
from tslearn.utils import to_time_series_dataset

from .config import config

logger = logging.getLogger(__name__)


class TimeSeriesClusterer:
    """Enhanced time series clustering with multiple algorithms and metrics."""
    
    def __init__(self, random_seed: Optional[int] = None) -> None:
        """Initialize time series clusterer.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed or config.get("data.random_seed", 42)
        self.models: Dict[str, any] = {}
        self.results: Dict[str, Dict] = {}
        logger.info(f"Initialized TimeSeriesClusterer with seed: {self.random_seed}")
    
    def cluster_time_series(
        self,
        data: np.ndarray,
        algorithms: Optional[List[str]] = None,
        metrics: Optional[List[str]] = None,
        n_clusters: Optional[int] = None,
        true_labels: Optional[np.ndarray] = None
    ) -> Dict[str, Dict]:
        """Cluster time series using multiple algorithms and metrics.
        
        Args:
            data: Time series data of shape (n_series, length, features)
            algorithms: List of clustering algorithms to use
            metrics: List of distance metrics to use
            n_clusters: Number of clusters
            true_labels: True cluster labels for evaluation
            
        Returns:
            Dictionary containing clustering results for each algorithm/metric combination
        """
        algorithms = algorithms or config.get("clustering.algorithms", ["kmeans"])
        metrics = metrics or config.get("clustering.metrics", ["dtw"])
        n_clusters = n_clusters or config.get("data.n_clusters", 3)
        
        logger.info(f"Clustering time series with algorithms: {algorithms}, metrics: {metrics}")
        
        results = {}
        
        for algorithm in algorithms:
            for metric in metrics:
                key = f"{algorithm}_{metric}"
                logger.info(f"Running {key} clustering")
                
                try:
                    labels, model = self._run_clustering(
                        data, algorithm, metric, n_clusters
                    )
                    
                    # Evaluate clustering
                    evaluation = self._evaluate_clustering(
                        data, labels, true_labels, metric
                    )
                    
                    results[key] = {
                        "labels": labels,
                        "model": model,
                        "algorithm": algorithm,
                        "metric": metric,
                        "evaluation": evaluation
                    }
                    
                    logger.info(f"{key} completed successfully")
                    
                except Exception as e:
                    logger.error(f"Error in {key} clustering: {e}")
                    results[key] = {"error": str(e)}
        
        self.results = results
        return results
    
    def _run_clustering(
        self,
        data: np.ndarray,
        algorithm: str,
        metric: str,
        n_clusters: int
    ) -> Tuple[np.ndarray, any]:
        """Run specific clustering algorithm with given metric.
        
        Args:
            data: Time series data
            algorithm: Clustering algorithm name
            metric: Distance metric name
            n_clusters: Number of clusters
            
        Returns:
            Tuple of (cluster_labels, fitted_model)
        """
        if algorithm == "kmeans":
            return self._kmeans_clustering(data, metric, n_clusters)
        elif algorithm == "hierarchical":
            return self._hierarchical_clustering(data, metric, n_clusters)
        elif algorithm == "dbscan":
            return self._dbscan_clustering(data, metric)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
    
    def _kmeans_clustering(
        self,
        data: np.ndarray,
        metric: str,
        n_clusters: int
    ) -> Tuple[np.ndarray, any]:
        """Perform KMeans clustering with specified metric."""
        max_iter = config.get("clustering.max_iter", 10)
        
        if metric == "dtw":
            model = TimeSeriesKMeans(
                n_clusters=n_clusters,
                metric="dtw",
                max_iter=max_iter,
                random_state=self.random_seed
            )
        elif metric == "softdtw":
            model = TimeSeriesKMeans(
                n_clusters=n_clusters,
                metric="softdtw",
                max_iter=max_iter,
                random_state=self.random_seed
            )
        elif metric == "euclidean":
            model = TimeSeriesKMeans(
                n_clusters=n_clusters,
                metric="euclidean",
                max_iter=max_iter,
                random_state=self.random_seed
            )
        else:
            raise ValueError(f"Unknown metric for KMeans: {metric}")
        
        labels = model.fit_predict(data)
        return labels, model
    
    def _hierarchical_clustering(
        self,
        data: np.ndarray,
        metric: str,
        n_clusters: int
    ) -> Tuple[np.ndarray, any]:
        """Perform hierarchical clustering with specified metric."""
        # Compute distance matrix
        if metric == "dtw":
            distance_matrix = cdist_dtw(data)
        elif metric == "softdtw":
            distance_matrix = cdist_soft_dtw(data)
        elif metric == "euclidean":
            # Reshape data for euclidean distance
            data_2d = data.reshape(data.shape[0], -1)
            from sklearn.metrics.pairwise import euclidean_distances
            distance_matrix = euclidean_distances(data_2d)
        else:
            raise ValueError(f"Unknown metric for hierarchical: {metric}")
        
        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage="ward",
            metric="precomputed"
        )
        
        labels = model.fit_predict(distance_matrix)
        return labels, model
    
    def _dbscan_clustering(
        self,
        data: np.ndarray,
        metric: str
    ) -> Tuple[np.ndarray, any]:
        """Perform DBSCAN clustering with specified metric."""
        # Compute distance matrix
        if metric == "dtw":
            distance_matrix = cdist_dtw(data)
        elif metric == "softdtw":
            distance_matrix = cdist_soft_dtw(data)
        elif metric == "euclidean":
            data_2d = data.reshape(data.shape[0], -1)
            from sklearn.metrics.pairwise import euclidean_distances
            distance_matrix = euclidean_distances(data_2d)
        else:
            raise ValueError(f"Unknown metric for DBSCAN: {metric}")
        
        model = DBSCAN(
            eps=0.5,
            min_samples=3,
            metric="precomputed"
        )
        
        labels = model.fit_predict(distance_matrix)
        return labels, model
    
    def _evaluate_clustering(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        true_labels: Optional[np.ndarray],
        metric: str
    ) -> Dict[str, float]:
        """Evaluate clustering quality.
        
        Args:
            data: Time series data
            labels: Predicted cluster labels
            true_labels: True cluster labels (if available)
            metric: Distance metric used
            
        Returns:
            Dictionary of evaluation metrics
        """
        evaluation = {}
        
        # Silhouette score
        try:
            if metric == "euclidean":
                data_2d = data.reshape(data.shape[0], -1)
                silhouette = silhouette_score(data_2d, labels)
            else:
                # For DTW-based metrics, use a subset for silhouette calculation
                # due to computational complexity
                subset_size = min(100, data.shape[0])
                indices = np.random.choice(data.shape[0], subset_size, replace=False)
                subset_data = data[indices]
                subset_labels = labels[indices]
                
                if metric == "dtw":
                    distance_matrix = cdist_dtw(subset_data)
                elif metric == "softdtw":
                    distance_matrix = cdist_soft_dtw(subset_data)
                else:
                    distance_matrix = None
                
                if distance_matrix is not None:
                    # Convert distance matrix to similarity matrix for silhouette
                    similarity_matrix = 1 / (1 + distance_matrix)
                    silhouette = silhouette_score(similarity_matrix, subset_labels, metric="precomputed")
                else:
                    silhouette = 0.0
            
            evaluation["silhouette_score"] = silhouette
        except Exception as e:
            logger.warning(f"Could not compute silhouette score: {e}")
            evaluation["silhouette_score"] = 0.0
        
        # Adjusted Rand Index (if true labels available)
        if true_labels is not None:
            try:
                ari = adjusted_rand_score(true_labels, labels)
                evaluation["adjusted_rand_index"] = ari
            except Exception as e:
                logger.warning(f"Could not compute ARI: {e}")
                evaluation["adjusted_rand_index"] = 0.0
        
        # Number of clusters found
        n_clusters_found = len(np.unique(labels))
        evaluation["n_clusters"] = n_clusters_found
        
        # Cluster sizes
        unique_labels, counts = np.unique(labels, return_counts=True)
        evaluation["cluster_sizes"] = dict(zip(unique_labels, counts))
        
        return evaluation
    
    def get_best_clustering(self, metric: str = "silhouette_score") -> Optional[Dict]:
        """Get the best clustering result based on specified metric.
        
        Args:
            metric: Metric to use for comparison
            
        Returns:
            Best clustering result or None if no results available
        """
        if not self.results:
            logger.warning("No clustering results available")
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
            logger.info(f"Best clustering: {metric}={best_score:.3f}")
        
        return best_result
    
    def compare_clustering_methods(self) -> Dict[str, Dict[str, float]]:
        """Compare different clustering methods.
        
        Returns:
            Dictionary with comparison metrics for each method
        """
        if not self.results:
            logger.warning("No clustering results available for comparison")
            return {}
        
        comparison = {}
        
        for key, result in self.results.items():
            if "error" in result:
                continue
            
            evaluation = result.get("evaluation", {})
            comparison[key] = {
                "silhouette_score": evaluation.get("silhouette_score", 0.0),
                "adjusted_rand_index": evaluation.get("adjusted_rand_index", 0.0),
                "n_clusters": evaluation.get("n_clusters", 0)
            }
        
        return comparison
