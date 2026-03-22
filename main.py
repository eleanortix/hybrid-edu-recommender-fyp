import pandas as pd
from src.config import *
from src.data_loader import load_dataset
from src.preprocessing import preprocess_interactions, preprocess_content, build_user_item_matrix
from src.evaluate import create_train_test_split, precision_recall_at_k
from src.collaborative_model import train_collaborative_model
from src.content_model import build_content_similarity
from src.hybrid_model import generate_hybrid_scores
from src.recommend import generate_all_recommendations, save_recommendations
from src.utils import save_to_csv

def main():
    print("1. Loading dataset...")
    try:
        users_df, content_df, interactions_df = load_dataset()
    except Exception as e:
        print("Failed to load data. Please make sure the dataset exists in data/.")
        return
        
    print("2. Preprocessing data...")
    interactions_df = preprocess_interactions(interactions_df)
    content_df = preprocess_content(content_df)
    
    print("3. Splitting data for evaluation...")
    train_df, test_df = create_train_test_split(interactions_df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    
    print("4. Building model features (Train)...")
    train_matrix = build_user_item_matrix(train_df, value_col="rating")
    cf_predictions_train = train_collaborative_model(train_matrix, n_components=SVD_COMPONENTS, random_state=RANDOM_STATE)
    content_similarity_df = build_content_similarity(content_df, max_features=TFIDF_MAX_FEATURES)
    
    print("5. Evaluating Models...")
    
    def get_recommendation_wrapper(alpha_val):
        def wrapper(user_id, user_history, top_k):
            scores = generate_hybrid_scores(
                user_id, cf_predictions_train, content_similarity_df, user_history, alpha=alpha_val
            )
            return scores.head(top_k).index.tolist()
        return wrapper
        
    cf_precision, cf_recall = precision_recall_at_k(test_df, train_df, get_recommendation_wrapper(1.0), k=TOP_K)
    print(f"CF-Only Baseline -> Precision@{TOP_K}: {cf_precision:.3f}, Recall@{TOP_K}: {cf_recall:.3f}")
    
    cb_precision, cb_recall = precision_recall_at_k(test_df, train_df, get_recommendation_wrapper(0.0), k=TOP_K)
    print(f"CB-Only Baseline -> Precision@{TOP_K}: {cb_precision:.3f}, Recall@{TOP_K}: {cb_recall:.3f}")
    
    hybrid_precision, hybrid_recall = precision_recall_at_k(test_df, train_df, get_recommendation_wrapper(HYBRID_ALPHA), k=TOP_K)
    print(f"Hybrid Model -> Precision@{TOP_K}: {hybrid_precision:.3f}, Recall@{TOP_K}: {hybrid_recall:.3f}")
    
    # Save metrics
    metrics_data = [
        {"Model": "Collaborative Filtering", f"Precision@{TOP_K}": cf_precision, f"Recall@{TOP_K}": cf_recall},
        {"Model": "Content-Based Filtering", f"Precision@{TOP_K}": cb_precision, f"Recall@{TOP_K}": cb_recall},
        {"Model": f"Hybrid (alpha={HYBRID_ALPHA})", f"Precision@{TOP_K}": hybrid_precision, f"Recall@{TOP_K}": hybrid_recall}
    ]
    metrics_df = pd.DataFrame(metrics_data)
    save_to_csv(metrics_df, METRICS_OUTPUT)
    
    print("\n6. Training Final Models on Full Data...")
    full_matrix = build_user_item_matrix(interactions_df, value_col="rating")
    cf_predictions_full = train_collaborative_model(full_matrix, n_components=SVD_COMPONENTS, random_state=RANDOM_STATE)
    
    print("7. Generating Top-5 Recommendations for All Users...")
    user_ids = interactions_df["user_id"].unique()
    recommendations_df = generate_all_recommendations(
        user_ids=user_ids,
        cf_predictions=cf_predictions_full,
        content_similarity_df=content_similarity_df,
        interactions_df=interactions_df,
        top_n=5,
        alpha=HYBRID_ALPHA
    )
    
    save_recommendations(recommendations_df, RECOMMENDATIONS_OUTPUT)
    print("\nPipeline execution complete!")

if __name__ == "__main__":
    main()
