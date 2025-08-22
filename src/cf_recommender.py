"""
This script implements a collaborative filtering (CF) recommender system
for movies using two approaches:

1. Neighborhood-based CF (Item-Item k-NN)
2. Model-based CF (Matrix Factorization / ALS)

Sample Usage:
from cf_recommender import CFRecommender
seed_movies = ['Toy Story', 'Batman Begins']

print('Loading Item-Item CF model...')
cf_knn = CFRecommender(approach="item-item")
cf_knn.load_model()
print('Item-Item CF model loaded.')

# Get recommendations
recommendations_knn = cf_knn.recommend(seed_movies)
print(f"Item-Item CF recommendations for {seed_movies}:")
for i, movie in enumerate(recommendations_knn, 1):
    print(f"{i}. {movie}")

print('\nLoading MF CF model...')
cf_mf = CFRecommender(approach="mf")
cf_mf.load_model()
print('MF CF model loaded.')

# Get recommendations
recommendations_mf = cf_mf.recommend(seed_movies)
print(f"MF CF recommendations for {seed_movies}:")
for i, movie in enumerate(recommendations_mf, 1):
    print(f"{i}. {movie}")
"""

import os
import pickle
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import coo_matrix
import implicit


class CFRecommender:
    def __init__(self, approach="item-item",
                 ratings_path="../data/raw/ratings_small.csv",
                 links_path="../data/raw/links_small.csv",
                 metadata_path="../data/processed/processed_cb_data.csv",
                 models_path="../models/cf-recommender"):
        """
        approach: "item-item" or "mf"
        """
        self.approach = approach
        self.ratings_path = ratings_path
        self.links_path = links_path
        self.metadata_path = metadata_path
        self.models_path = models_path
        os.makedirs(models_path, exist_ok=True)
        self.model = None
        self.item_similarity_df = None
        self.user_index_to_id = None
        self.item_index_to_title = None
        self.ratings_meta = None

    def prepare_data(self):
        """
        Loading the ratings dataset for building the model along with links and metadata.
        Metadata is needed for when we receive the input movies from the user and convert them
        to the movieID using links dataset. Also, for recommending movies and further deployment
        such as loading the movie posters in streamlit, the metadata is needed.
        """
        ratings = pd.read_csv(self.ratings_path).dropna()
        links = pd.read_csv(self.links_path).dropna()
        metadata = pd.read_csv(self.metadata_path)

        # Map movieId → tmdbId → metadata
        ratings_links = ratings.merge(links, on='movieId', how='left')
        ratings_links = ratings_links.dropna(subset=['tmdbId'])
        ratings_links['tmdbId'] = ratings_links['tmdbId'].astype(int)

        metadata['id'] = pd.to_numeric(metadata['id'], errors='coerce')
        metadata = metadata.dropna(subset=['id'])
        metadata['id'] = metadata['id'].astype(int)

        ratings_meta = ratings_links.merge(metadata[['id', 'title']], left_on='tmdbId', right_on='id', how='left')
        ratings_meta = ratings_meta.dropna(subset=['title'])
        ratings_meta = ratings_meta.groupby(['userId', 'title'], as_index=False)['rating'].mean()

        self.ratings_meta = ratings_meta
        self.item_index_to_title = ratings_meta['title'].unique()
        self.title_to_index = {title: i for i, title in enumerate(self.item_index_to_title)}

    def fit(self):
        """Building and saving the cf recommender model using the specified approach."""
        self.prepare_data()
        ratings_meta = self.ratings_meta

        if self.approach == "item-item":
            user_item_matrix = ratings_meta.pivot(index='title', columns='userId', values='rating').fillna(0)
            item_similarity = cosine_similarity(user_item_matrix)
            self.item_similarity_df = pd.DataFrame(item_similarity, index=user_item_matrix.index,
                                                   columns=user_item_matrix.index)

            with open(os.path.join(self.models_path, "item_item_cf.pkl"), "wb") as f:
                pickle.dump(self.item_similarity_df, f)
            print("Item-Item CF model trained and saved.")

        elif self.approach == "mf":
            user_map = ratings_meta['userId'].astype('category')
            item_map = ratings_meta['title'].astype('category')
            rows = user_map.cat.codes
            cols = item_map.cat.codes
            data = ratings_meta['rating'].values
            sparse_matrix = coo_matrix((data, (rows, cols)))
            model = implicit.als.AlternatingLeastSquares(factors=50, regularization=0.1, iterations=20)
            model.fit(sparse_matrix.T)  # item-user matrix
            self.model = model
            self.user_index_to_id = user_map.cat.categories
            self.item_index_to_title = item_map.cat.categories

            with open(os.path.join(self.models_path, "mf_als.pkl"), "wb") as f:
                pickle.dump((self.model, self.user_index_to_id, self.item_index_to_title), f)
            print("ALS MF model trained and saved.")

        else:
            raise ValueError("approach must be 'item-item' or 'mf'")

    def load_model(self):
        if self.approach == "item-item":
            path = os.path.join(self.models_path, "item_item_cf.pkl")
            with open(path, "rb") as f:
                self.item_similarity_df = pickle.load(f)
            print("Item-Item CF model loaded.")
        elif self.approach == "mf":
            path = os.path.join(self.models_path, "mf_als.pkl")
            with open(path, "rb") as f:
                self.model, self.user_index_to_id, self.item_index_to_title = pickle.load(f)
            # rebuild title → index mapping
            self.title_to_index = {title: i for i, title in enumerate(self.item_index_to_title)}
            print("ALS MF model loaded.")

    def recommend(self, seed_movies, top_n=5):
        if self.approach == "item-item":
            scores = np.zeros(self.item_similarity_df.shape[0])
            for movie in seed_movies:
                if movie not in self.item_similarity_df.index:
                    continue
                scores += self.item_similarity_df.loc[movie].values
            mask = [i not in seed_movies for i in self.item_similarity_df.index]
            scores = scores * mask
            top_idx = np.argsort(scores)[-top_n:][::-1]
            return list(self.item_similarity_df.index[top_idx])

        elif self.approach == "mf":
            seed_indices = [self.title_to_index[movie] for movie in seed_movies if movie in self.title_to_index]
            missing_movies = [movie for movie in seed_movies if movie not in self.title_to_index]

            if missing_movies:
                print(f"Warning: these seed movies are missing from the model and will be ignored: {missing_movies}")

            if not seed_indices:
                print("No valid seed movies available. Returning empty recommendation list.")
                return []

            factors = self.model.item_factors[seed_indices].mean(axis=0)
            scores = self.model.item_factors.dot(factors)
            for i in seed_indices:
                scores[i] = -np.inf
            top_idx = np.argsort(scores)[-top_n:][::-1]
            return [self.item_index_to_title[i] for i in top_idx]


if __name__ == "__main__":
    # Item-Item CF
    print('Training Item-Item CF Started !!')
    cf_knn = CFRecommender(approach="item-item")
    cf_knn.fit()
    print('Training Item-Item CF Completed !!')

    # ALS MF
    print('Training MF CF Started !!')
    cf_mf = CFRecommender(approach="mf")
    cf_mf.fit()
    print('Training MF CF Completed !!')
