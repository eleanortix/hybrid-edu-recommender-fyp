import pandas as pd
from .hybrid_model import generate_hybrid_scores
from .config import RECOMMENDATIONS_OUTPUT, HYBRID_ALPHA
from .utils import save_to_csv

def generate_all_recommendations(user_ids, cf_predictions, content_similarity_df, interactions_df, top_n=5, alpha=HYBRID_ALPHA):
    """
    Generates recommendations for a list of users and formats them into a DataFrame.
    """
    recommendations_list = []
    
    for uid in user_ids:
        user_history = interactions_df[interactions_df["user_id"] == uid]["content_id"].tolist()
        
        hybrid_scores = generate_hybrid_scores(
            user_id=uid,
            cf_predictions=cf_predictions,
            content_similarity_df=content_similarity_df,
            user_history=user_history,
            alpha=alpha
        )
        
        top_items = hybrid_scores.head(top_n).index.tolist()
        top_scores = hybrid_scores.head(top_n).values.tolist()
        
        for rank, (item_id, score) in enumerate(zip(top_items, top_scores), start=1):
            recommendations_list.append({
                "user_id": uid,
                "content_id": item_id,
                "rank": rank,
                "hybrid_score": score
            })
            
    recommendations_df = pd.DataFrame(recommendations_list)
    return recommendations_df

def save_recommendations(recommendations_df, file_path=RECOMMENDATIONS_OUTPUT):
    """
    Saves recommendations to CSV.
    """
    save_to_csv(recommendations_df, file_path, index=False)
