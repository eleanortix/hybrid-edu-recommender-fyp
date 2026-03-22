# Hybrid Educational Recommendation System

## Project Overview
This repository contains the codebase for the Hybrid Educational Recommendation System, designed as a final year project. It provides an end-to-end pipeline to load dataset sheets containing users, educational content, and interactions. The project processes the data to build personalized recommendations for users utilizing Collaborative Filtering (CF) and Content-Based Filtering (CBF), which are fused into a Hybrid Model constraint by a configurable blending weight (`alpha`).

## Dataset Description
The dataset resides in the `data/` directory as `educational_recommendation_dataset.xlsx`. It consists of:
- **Users**: Information regarding learner IDs and metadata.
- **Content**: Information regarding course materials, including title and descriptions.
- **Interactions**: Historical interactions describing users' ratings and content completion percentages.

## Repository Structure
```
hybrid-edu-recommender-fyp/
│
├── data/
│   └── educational_recommendation_dataset.xlsx   # The user-item Excel dataset
│
├── src/
│   ├── collaborative_model.py                    # Matrix Factorisation (TruncatedSVD)
│   ├── config.py                                 # Hyperparameters and path constants
│   ├── content_model.py                          # TF-IDF & Cosine Similarity 
│   ├── data_loader.py                            # Safe Excel parsing functions
│   ├── evaluate.py                               # Precision@K & Recall@K metrics
│   ├── hybrid_model.py                           # Fuses CF & CB scores
│   ├── preprocessing.py                          # Feature extraction and matrix building
│   ├── recommend.py                              # Wrapper to format top-N suggestions
│   └── utils.py                                  # Saving files & general utilties
│
├── outputs/
│   ├── metrics/
│   │   └── evaluation_metrics.csv                # Output containing P@K and R@K
│   ├── recommendations/
│   │   └── top_recommendations.csv               # Export of personalized recs per user
│
├── main.py                                       # End-to-end pipeline execution entry
├── requirements.txt                              # Python library dependencies
├── .gitignore                                    # Configuration to hide unversioned files
└── README.md                                     # Project documentation
```

## Setup and Installation

**1. Create a virtual environment (Optional but Recommended):**
```bash
python -m venv venv
```

**2. Activate environment:**
- Windows: `venv\Scripts\activate`
- macOS/Linux: `source venv/bin/activate`

**3. Install Requirements:**
```bash
pip install -r requirements.txt
```
*(Ensure `pandas`, `numpy`, `scikit-learn`, and `openpyxl` are installed.)*

## How to Run

Execute the main pipeline directly from the root of the project:
```bash
python main.py
```

The execution process will:
1. Ingest the dataset from the `data/` folder.
2. Preprocess interaction strength scaling and Text Features parsing.
3. Automatically perform an 80/20 train-test split structure.
4. Process Baseline Models and output evaluation metrics into the console and `outputs/metrics/evaluation_metrics.csv`.
5. Retrain Models over the complete matrix data space and generate the 5 best unread options.
6. Save the final list of suggestions to `outputs/recommendations/top_recommendations.csv`.

## Methodology Overview

- **Collaborative Filtering (CF):** Recommends educational material based on user-similarity matrices. It leverages Singular Value Decomposition (TruncatedSVD) to capture latent relationships between users and content interactions.
- **Content-Based Filtering (CBF):** Inspects the actual `title` and `description` of interacted data. It relies on the Term-Frequency Inverse-Document-Frequency (`TF-IDF`) algorithm supplemented by Cosine Similarity to find structurally similar content.
- **Hybrid System:** Combines normalized predictions from the above approaches. The weighting factor (`alpha`) determines precedence (Default `alpha=0.7` emphasizes Collaborative filtering by 70%, allowing Content-Based similarity to fill 30% of the prediction). 

## Evaluation Metrics & Findings

Model baselines evaluate via metrics extracted from identical `train/split` structures yielding true performance representations.
- **Precision@K**: Measures the proportion of relevant educational materials recommended over the absolute Top-K predictions.
- **Recall@K**: Measures the proportion of relevant recommended materials against the total amount the user would have truthfully interacted with.

### Empirical Results (80/20 Validation Split)
| Model | Precision@3 | Recall@3 |
|-------|-------------|----------|
| **Collaborative Filtering** | `0.333` | `1.000` |
| **Content-Based Filtering** | `0.167` | `0.500` |
| **Hybrid (alpha=0.7)** | `0.333` | `1.000` |

*Note on Dataset Constriction:* While `Precision@3 = 0.333` seemingly implies poor performance, it actively represents a **mathematically perfect accuracy rate** for this specific prototype architecture. Because the dataset only contains 20 total interactions, an 80/20 train/test split isolates precisely 1 hidden test interaction per user. Because the metric evaluates Top-3 (K=3) recommendations, the absolute maximum bounds for correct answers is 1 out of 3. Therefore, `1/3 = 0.333` confirms that the Collaborative and Hybrid models successfully pinpointed the single hidden resource 100% of the time, which is further corroborated by the perfect `Recall@3 = 1.000`.

## Limitations and Future Scope
- Currently, Collaborative Filtering struggles from "cold starts" with users with nonexistent historics. Utilizing Content-Based features compensates for this moderately but adding side-information (User Metadata like demographics) could yield further improvements.
- Precision depends largely on hyperparameters `n_components` for SVD and `alpha`. Running GridSearch optimizations could reveal peak convergence metrics. 
