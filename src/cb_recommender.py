"""
The implementation of a content-based recommender system with the TruncatedSVD

NOTE: Using SVD does not make a huge difference for increasing the speed, and it
      does not lower the cosine similarity matrix size.
      However, it does lower the accuracy and in several cases, it
      recommends irrelevant movies. Therefore, not using it is better.

Sample Usage:
    from cb_recommender import ContentIndexer
    cb_indexer = ContentIndexer()
    cb_indexer.load_model()
    titles = ['Toy Story', 'Batman Begins']
    ranks = [7, 6]
    recs = cb_indexer.get_recommendations(titles, ranks, k=4)
    print("Recommended movies:", recs)
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD


class ContentIndexer:
    def __init__(self, data_path=None, use_svd=False, n_components=200):
        self.data_path = data_path
        self.data = None
        self.indices = None
        self.cosine_sim = None
        self.tfidf = None
        self.use_svd = use_svd
        self.n_components = n_components
        self.svd = None

    def preprocess(self):
        """Loading the data and preprocessing columns into tags, ready for the model"""
        data = pd.read_csv(self.data_path)
        # Simple parser for objects
        parser = lambda x: str(x).replace('\'', '').replace('[', '').replace(']', '').replace(',', '').split()
        for col in ['genres', 'cast', 'crew', 'keywords']:
            if col in data.columns:
                data[col] = data[col].apply(parser)

        # Ensuring overview is a list of words
        if 'overview' in data.columns:
            data['overview'] = data['overview'].fillna('').apply(lambda x: x.split())

        # Creating combined tags
        data['tags'] = data['overview'].tolist()
        for col in ['genres', 'cast', 'crew', 'keywords']:
            if col in data.columns:
                data['tags'] = data.apply(lambda x: x['tags'] + x[col], axis=1)

        # Flatten lists to strings
        data['tags'] = data['tags'].apply(lambda x: " ".join(x) if isinstance(x, list) else str(x))

        # Adding the original_language and the release_year
        if 'original_language' in data.columns:
            data['tags'] = data['original_language'].astype(str) + ' ' + data['tags']
            data.drop(['original_language'], axis=1, inplace=True)

        if 'release_year' in data.columns:
            data['tags'] = data['release_year'].astype(str) + ' ' + data['tags']
            data.drop(['release_year'], axis=1, inplace=True)

        # Saving processed data
        self.data = data
        self.indices = pd.Series(data.index, index=data['title'])

    def fit(self):
        """Fitting TF-IDF, SVD (optional), and computing cosine similarity"""
        self.tfidf = TfidfVectorizer(stop_words='english')
        tfidf_matrix = self.tfidf.fit_transform(self.data['tags'])
        tfidf_matrix = tfidf_matrix.astype(np.float32)  # reducing memory

        if self.use_svd:
            print(f"Applying TruncatedSVD with {self.n_components} components...")
            self.svd = TruncatedSVD(n_components=self.n_components, random_state=42)
            reduced_matrix = self.svd.fit_transform(tfidf_matrix)
            self.cosine_sim = cosine_similarity(reduced_matrix)
        else:
            self.cosine_sim = cosine_similarity(tfidf_matrix)

        self.cosine_sim = self.cosine_sim.astype(np.float16)  # memory reduction

        # Saving artifacts
        path = '../models/cb-recommender/'
        pickle.dump(self.cosine_sim, open(path + 'similarity.pkl', 'wb'))
        pickle.dump(self.indices, open(path + 'indices.pkl', 'wb'))
        pickle.dump(self.tfidf, open(path + 'tfidf_vectorizer.pkl', 'wb'))
        self.data.to_csv(path + 'processed_cb_movies.csv', index=False)
        if self.use_svd:
            pickle.dump(self.svd, open(path + 'svd.pkl', 'wb'))

    def get_recommendations(self, titles, rank=None, k=5):
        """
        Recommend top k movies based on content similarity.

        Args:
            titles (list): list of movie titles
            rank (list): corresponding weight/rank for each input movie
            k: number of recommendations to return

        Returns:
            list: recommended movie titles
        """
        if rank is None:
            rank = [20 / 3.0 for _ in range(len(titles))]

        idx_list = []
        for m in titles:
            if m in self.indices:
                idx_val = self.indices[m]
                if isinstance(idx_val, np.int64):
                    idx_list.append(idx_val)
                else:
                    idx_list.append(idx_val[0])

        recommendations = []
        for count, i in enumerate(idx_list):
            sim_scores = list(enumerate(self.cosine_sim[i]))
            sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
            sim_scores = sim_scores[1:k + 1]  # top k excluding the movie itself

            # Apply ranking weight
            sim_scores = [(ss[0], ss[1] * (rank[count] / 10) ** 1.5) for ss in sim_scores]

            for j in sim_scores:
                if j[0] not in idx_list:
                    recommendations.append(j)

        recommendations.sort(key=lambda x: x[1], reverse=True)
        movie_indices = [i[0] for i in recommendations]
        return self.data['title'].iloc[movie_indices][:k].tolist()

    def load_model(self):
        """Loading precomputed TF-IDF, cosine similarity, indices, and processed data"""
        self.data = pd.read_csv('../models/cb-recommender/processed_cb_movies.csv')
        with open('../models/cb-recommender/similarity.pkl', 'rb') as f:
            self.cosine_sim = pickle.load(f)
        with open('../models/cb-recommender/indices.pkl', 'rb') as f:
            self.indices = pickle.load(f)
        with open('../models/cb-recommender/tfidf_vectorizer.pkl', 'rb') as f:
            self.tfidf = pickle.load(f)
        try:
            with open('../models/cb-recommender/svd.pkl', 'rb') as f:
                self.svd = pickle.load(f)
                self.use_svd = True
                print("SVD loaded.")
        except FileNotFoundError:
            print("No SVD model found, using full TF-IDF.")
        print("Model loaded successfully.")


if __name__ == "__main__":
    # Training the model
    data_path = '../data/processed/processed_cb_data.csv'
    cb_indexer = ContentIndexer(data_path)
    cb_indexer.preprocess()
    print('Training Started !!')
    cb_indexer.fit()
    print('Training Completed !!')
