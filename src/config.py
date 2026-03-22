"""
Configuration settings for the Hybrid Educational Recommendation System
"""
import os

# Project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data files
DATA_DIR = os.path.join(BASE_DIR, "data")
DATA_FILE_PATH = os.path.join(DATA_DIR, "educational_recommendation_dataset.xlsx")

# Output directories
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
RECOMMENDATIONS_OUTPUT = os.path.join(OUTPUTS_DIR, "recommendations", "top_recommendations.csv")
METRICS_OUTPUT = os.path.join(OUTPUTS_DIR, "metrics", "evaluation_metrics.csv")
FIGURES_DIR = os.path.join(OUTPUTS_DIR, "figures")

# Recommendation hyperparameters
SVD_COMPONENTS = 5
TFIDF_MAX_FEATURES = 100
RANDOM_STATE = 42

# Hybrid model weight (alpha controls CF weight, 1-alpha controls Content weight)
HYBRID_ALPHA = 0.7

# Evaluation
# K for Precision and Recall at K
TOP_K = 3
TEST_SIZE = 0.2
