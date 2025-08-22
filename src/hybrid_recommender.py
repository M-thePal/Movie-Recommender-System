"""
The implementation of the hybrid recommender system.
The system combines
    * The light content-based recommender model
    * The item-item collaborative filtering model
using a weight `alpha`
Alpha weight was set 0.6 after several experiments because in this case, the top
recommended movies belong to the both cf and cb models. If set to 0.5, the cb recommender
dominates the suggestions and scores in most cases.
NOTE: Before the combination, scores corresponding to each model is normalized.
"""

import numpy as np
from light_cb_recommender import ContentIndexer
from cf_recommender import CFRecommender


class HybridRecommender:
    def __init__(self, alpha=0.6):
        """
        alpha: weight for CF scores (0 <= alpha <= 1)
               hybrid_score = alpha * CF + (1-alpha) * CB
        """
        self.alpha = alpha
        self.cb_model = None
        self.cf_model = None

    def load_models(self):
        # Loading the Content-Based model
        self.cb_model = ContentIndexer()
        self.cb_model.load_model()
        print("CB model loaded.")

        # Loading Item-Item CF model
        self.cf_model = CFRecommender(approach="item-item")
        self.cf_model.load_model()
        print("CF model loaded.")

    def recommend(self, seed_movies, top_n=5):
        """Generate hybrid recommendations for the given seed movies."""
        # Get CB recommendations with scores
        cb_scores = {}
        idx_list = [self.cb_model.indices[movie] for movie in seed_movies if movie in self.cb_model.indices]
        for count, i in enumerate(idx_list):
            movie_vec = self.cb_model.tfidf_matrix[i]
            sim_scores = self.cb_model.tfidf_matrix.dot(movie_vec.T).toarray().flatten()
            for j, score in enumerate(sim_scores):
                title = self.cb_model.data['title'].iloc[j]
                if title in seed_movies:
                    continue
                cb_scores[title] = max(cb_scores.get(title, 0), score)

        # Normalizing CB scores
        if cb_scores:
            max_cb = max(cb_scores.values())
            min_cb = min(cb_scores.values())
            for k in cb_scores:
                cb_scores[k] = (cb_scores[k] - min_cb) / (max_cb - min_cb + 1e-8)

        # Get CF recommendations with scores
        cf_scores = {}
        scores_array = np.zeros(len(self.cf_model.item_similarity_df))
        for movie in seed_movies:
            if movie not in self.cf_model.item_similarity_df.index:
                continue
            scores_array += self.cf_model.item_similarity_df.loc[movie].values

        # Removing seed movies
        for idx, movie in enumerate(self.cf_model.item_similarity_df.index):
            if movie in seed_movies:
                scores_array[idx] = 0

        # Normalizing CF scores
        if scores_array.max() > 0:
            scores_array = (scores_array - scores_array.min()) / (scores_array.max() - scores_array.min() + 1e-8)
        for idx, movie in enumerate(self.cf_model.item_similarity_df.index):
            cf_scores[movie] = scores_array[idx]

        # Blending scores
        hybrid_scores = {}
        all_movies = set(cb_scores.keys()) | set(cf_scores.keys())
        for movie in all_movies:
            hybrid_scores[movie] = self.alpha * cf_scores.get(movie, 0) + (1 - self.alpha) * cb_scores.get(movie, 0)

        # Top-N recommendations
        top_movies = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        return [m[0] for m in top_movies]


if __name__ == "__main__":
    seed_movies = ["Toy Story", "Batman Begins"]
    hybrid = HybridRecommender()
    hybrid.load_models()
    recommendations = hybrid.recommend(seed_movies, top_n=10)
    print(f"Hybrid recommendations for {seed_movies}:")
    for i, movie in enumerate(recommendations, 1):
        print(f"{i}. {movie}")
