import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

def build_content_similarity(content_df, max_features=100):
    """
    Builds a content similarity matrix using TF-IDF on text features and cosine similarity.
    
    Args:
        content_df (pd.DataFrame): Content DataFrame containing textual data in 'text_features'
        max_features (int): Maximum number of features for TF-IDF Vectorizer
        
    Returns:
        pd.DataFrame: A square item-item similarity DataFrame indexed by 'content_id'
    """
    tfidf = TfidfVectorizer(stop_words="english", max_features=max_features)
    
    tfidf_matrix = tfidf.fit_transform(content_df["text_features"])
    similarity_matrix = cosine_similarity(tfidf_matrix)
    
    content_similarity_df = pd.DataFrame(
        similarity_matrix,
        index=content_df["content_id"],
        columns=content_df["content_id"]
    )
    
    return content_similarity_df
