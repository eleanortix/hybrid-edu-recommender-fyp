import pandas as pd
import os
from .config import DATA_FILE_PATH

def load_dataset(file_path=DATA_FILE_PATH):
    """
    Loads the Users, Content, and Interactions sheets from the Excel dataset.
    
    Args:
        file_path (str): Path to the Excel file.
        
    Returns:
        tuple: (users_df, content_df, interactions_df) - pandas DataFrames
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at: {file_path}")
        
    try:
        users_df = pd.read_excel(file_path, sheet_name="Users")
        content_df = pd.read_excel(file_path, sheet_name="Content")
        interactions_df = pd.read_excel(file_path, sheet_name="Interactions")
        
        # Basic validation
        assert "user_id" in users_df.columns, "Missing 'user_id' in Users sheet"
        assert "content_id" in content_df.columns, "Missing 'content_id' in Content sheet"
        assert "user_id" in interactions_df.columns, "Missing 'user_id' in Interactions sheet"
        assert "content_id" in interactions_df.columns, "Missing 'content_id' in Interactions sheet"
        
        return users_df, content_df, interactions_df
    except Exception as e:
        print(f"Error loading dataset: {e}")
        raise
