import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD

def train_collaborative_model(user_item_matrix, n_components=5, random_state=42):
    """
    Trains a collaborative filtering model using TruncatedSVD and computes the reconstructed matrix.
    
    Args:
        user_item_matrix (pd.DataFrame): User-item interaction matrix with zeros for missing values
        n_components (int): Number of latent factors for SVD
        random_state (int): Random seed
        
    Returns:
        pd.DataFrame: A DataFrame of predicted scores for all user-item pairs
    """
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    latent_matrix = svd.fit_transform(user_item_matrix)
    reconstructed_matrix = np.dot(latent_matrix, svd.components_)
    
    cf_predictions = pd.DataFrame(
        reconstructed_matrix,
        index=user_item_matrix.index,
        columns=user_item_matrix.columns
    )
    
    return cf_predictions
