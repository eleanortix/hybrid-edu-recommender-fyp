import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def generate_hybrid_scores(user_id, cf_predictions, content_similarity_df, user_history, alpha=0.7):
    """
    Generates hybrid recommendation scores for a user by combining CF and Content-Based scores.
    
    Args:
        user_id: The ID of the user
        cf_predictions (pd.DataFrame): Collaborative filtering predictions matrix
        content_similarity_df (pd.DataFrame): Item-item content similarity matrix
        user_history (list): List of item content_ids the user has already interacted with
        alpha (float): The weighting factor (alpha for CF, 1 - alpha for CB)
        
    Returns:
        pd.Series: A Series of combined scores indexed by content_id (descending order).
                   Returns empty Series if user not found.
    """
    if user_id not in cf_predictions.index:
        return pd.Series(dtype=float)
        
    # 1. Collaborative filtering scores for the user
    cf_scores = cf_predictions.loc[user_id]
    
    # 2. Content-based scores (average similarity to interacted items)
    if len(user_history) == 0:
        content_scores = pd.Series(0, index=cf_scores.index)
    else:
        # Get similarities for items in history against all items
        similarity_scores = content_similarity_df[user_history].mean(axis=1)
        # Reindex to ensure alignment with CF scores
        content_scores = similarity_scores.reindex(cf_scores.index).fillna(0)
        
    # 3. Normalise both sets of scores to [0, 1] for fair weighting
    scaler = MinMaxScaler()
    
    # Ensure reshaping works appropriately
    cf_scaled_array = scaler.fit_transform(cf_scores.values.reshape(-1, 1)).flatten()
    content_scaled_array = scaler.fit_transform(content_scores.values.reshape(-1, 1)).flatten()
    
    cf_scaled = pd.Series(cf_scaled_array, index=cf_scores.index)
    content_scaled = pd.Series(content_scaled_array, index=content_scores.index)
    
    # 4. Compute Hybrid Score
    hybrid_scores = (alpha * cf_scaled) + ((1 - alpha) * content_scaled)
    
    # 5. Remove items already seen by the user
    hybrid_scores = hybrid_scores.drop(user_history, errors="ignore")
    
    return hybrid_scores.sort_values(ascending=False)
