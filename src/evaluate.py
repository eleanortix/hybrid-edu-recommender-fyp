import numpy as np
from sklearn.model_selection import train_test_split

def create_train_test_split(interactions_df, test_size=0.2, random_state=42):
    """
    Splits interactions into train and test sets.
    """
    train_df, test_df = train_test_split(
        interactions_df,
        test_size=test_size,
        random_state=random_state
    )
    return train_df, test_df

def precision_recall_at_k(test_df, train_df, recommend_func, k=5):
    """
    Evaluates Precision@K and Recall@K for a given recommendation function.
    
    Args:
        test_df (pd.DataFrame): Test interactions
        train_df (pd.DataFrame): Train interactions (used to filter out history)
        recommend_func (callable): Function taking (user_id, user_history, k) and returning list of content_ids
        k (int): Number of top recommendations to evaluate
        
    Returns:
        tuple: (mean_precision, mean_recall)
    """
    precisions = []
    recalls = []

    test_users = test_df["user_id"].unique()
    
    for user_id in test_users:
        true_items = test_df[test_df["user_id"] == user_id]["content_id"].tolist()
        
        # User history from train data to exclude from recommendations
        user_history = train_df[train_df["user_id"] == user_id]["content_id"].tolist()

        # Getting recommended items
        recommended_items = recommend_func(user_id, user_history, top_k=k)

        if not recommended_items:
            continue

        true_positives = len(set(true_items) & set(recommended_items))

        precision = true_positives / k
        recall = true_positives / len(true_items) if len(true_items) > 0 else 0

        precisions.append(precision)
        recalls.append(recall)

    if not precisions:
        return 0.0, 0.0

    return np.mean(precisions), np.mean(recalls)
