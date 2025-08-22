"""
Content-based recommender system (memory-light version)
In this version, the similarity.pkl will not be saved due to its huge volume.
Instead, at recommendation time, cosine similarity is computed on the fly, only for the query movies

Sample Usage:
    from light_cb_recommender import ContentIndexer
    cb = ContentIndexer()
    cb.load_model()
    titles = ['Toy Story', 'Batman Begins']
    ranks = [7, 6]
    recs = cb.get_recommendations(titles, rank=ranks, k=5)
    print("Recommended movies:", recs)
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy import sparse


class ContentIndexer:
    def __init__(self, data_path=None):
        self.data_path = data_path
        self.data = None
        self.indices = None
        self.tfidf = None
        self.tfidf_matrix = None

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

        # Save processed data
        self.data = data
        self.indices = pd.Series(data.index, index=data['title'])

    def fit(self):
        """Fitting TF-IDF and saving artifacts (sparse-safe)"""
        self.tfidf = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = self.tfidf.fit_transform(self.data['tags'])  # sparse

        # Save artifacts
        path = '../models/light-cb-recommender/'
        sparse.save_npz(path + 'tfidf_matrix.npz', self.tfidf_matrix)
        pickle.dump(self.indices, open(path + 'indices.pkl','wb'))
        pickle.dump(self.tfidf, open(path + 'tfidf_vectorizer.pkl','wb'))
        self.data.to_csv(path + 'processed_cb_movies.csv', index=False)

    def get_recommendations(self, titles, rank=None, k=5):
        """
        Recommend top k movies based on content similarity (computed on the fly).
        """
        if rank is None:
            rank = [20/3.0 for _ in range(len(titles))]

        idx_list = []
        for m in titles:
            if m in self.indices:
                idx_val = self.indices[m]
                idx_list.append(idx_val if isinstance(idx_val, (int, np.int64)) else idx_val[0])

        recommendations = []
        for count, i in enumerate(idx_list):
            movie_vec = self.tfidf_matrix[i]
            sim_scores = cosine_similarity(movie_vec, self.tfidf_matrix)[0]

            # Apply weight to similarity
            weighted_scores = [(j, sim_scores[j] * (rank[count] / 10) ** 1.5)
                               for j in range(len(sim_scores)) if j not in idx_list]

            recommendations.extend(weighted_scores)

        # Final sorting and top-k selection
        recommendations.sort(key=lambda x: x[1], reverse=True)
        top_indices = [i[0] for i in recommendations[:k]]
        return self.data['title'].iloc[top_indices].tolist()

    def load_model(self):
        """Load artifacts from light-cb-recommender"""
        self.data = pd.read_csv('../models/light-cb-recommender/processed_cb_movies.csv')
        self.tfidf_matrix = sparse.load_npz('../models/light-cb-recommender/tfidf_matrix.npz')
        with open('../models/light-cb-recommender/indices.pkl', 'rb') as f:
            self.indices = pickle.load(f)
        with open('../models/light-cb-recommender/tfidf_vectorizer.pkl', 'rb') as f:
            self.tfidf = pickle.load(f)


if __name__ == "__main__":
    data_path = '../data/processed/processed_cb_data.csv'
    cb_indexer = ContentIndexer(data_path)
    cb_indexer.preprocess()
    print('Training Started !!')
    cb_indexer.fit()
    print('Training Completed !!')
