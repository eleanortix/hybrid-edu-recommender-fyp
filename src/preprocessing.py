import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def preprocess_interactions(interactions_df):
    """
    Normalises rating and completion_percentage into a combined interaction_strength.
    
    Args:
        interactions_df (pd.DataFrame): Interactions DataFrame
        
    Returns:
        pd.DataFrame: Interactions DataFrame with normalized interaction strength
    """
    df = interactions_df.copy()
    scaler = MinMaxScaler()
    
    if "rating" in df.columns:
        df["rating_scaled"] = scaler.fit_transform(df[["rating"]])
    else:
        df["rating_scaled"] = 0
        
    if "completion_percentage" in df.columns:
        df["completion_scaled"] = scaler.fit_transform(df[["completion_percentage"]])
    else:
        df["completion_scaled"] = 0
        
    # As per prototype logic (0.6 * rating + 0.4 * completion)
    df["interaction_strength"] = (0.6 * df["rating_scaled"] + 0.4 * df["completion_scaled"])
    return df

def preprocess_content(content_df):
    """
    Prepares text features for the content DataFrame by combining title and description.
    
    Args:
        content_df (pd.DataFrame): Content DataFrame
        
    Returns:
        pd.DataFrame: Content DataFrame with a 'text_features' column
    """
    df = content_df.copy()
    # Handle NaNs just in case
    df["title"] = df["title"].fillna("")
    df["description"] = df["description"].fillna("")
    
    df["text_features"] = df["title"] + " " + df["description"]
    return df

def build_user_item_matrix(interactions_df, value_col="rating"):
    """
    Builds the user-item interaction matrix from interactions data.
    
    Args:
        interactions_df (pd.DataFrame): Interactions DataFrame
        value_col (str): The column to use as values in the matrix ('rating' or 'interaction_strength')
        
    Returns:
        pd.DataFrame: User-Item matrix with zeros for missing interactions
    """
    matrix = interactions_df.pivot_table(
        index="user_id",
        columns="content_id",
        values=value_col
    ).fillna(0)
    
    return matrix
