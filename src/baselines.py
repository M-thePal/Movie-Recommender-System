"""
Implementation of the global popularity recommender using IMDb’s weighted-rating (WR) formula for Task 2

Result:
    Global mean rating C = 3.528, minimum votes threshold m = 135
    The most popular movie: The Shawshank Redemption
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

# Paths
RAW_PATH = "../data/raw/"
PROC_PATH = "../data/processed/"
REPORT_PATH = "../report/baselines/"
os.makedirs(REPORT_PATH, exist_ok=True)

# Loading the datasets
ratings = pd.read_csv(RAW_PATH + "ratings.csv")
movies = pd.read_csv(PROC_PATH + "processed_cb_data.csv")
links = pd.read_csv(RAW_PATH + "links.csv")
movies['id'] = pd.to_numeric(movies['id'], errors='coerce')
links['tmdbId'] = pd.to_numeric(links['tmdbId'], errors='coerce')

# Merging ratings -> links -> movies
ratings_links = ratings.merge(links[['movieId','tmdbId']], on='movieId', how='left')
movie_stats = ratings_links.groupby('tmdbId')['rating'].agg(['mean','count']).reset_index()
movie_stats.rename(columns={'mean':'R','count':'v'}, inplace=True)

# Merging the metadata
movie_stats = movie_stats.merge(movies[['id','title','genres']], left_on='tmdbId', right_on='id', how='left')

# Weighted Rating (WR) calculation
C = ratings['rating'].mean()
m = movie_stats['v'].quantile(0.8)
print(f"Global mean rating C = {C:.3f}, minimum votes threshold m = {m:.0f}")
movie_stats['WR'] = (movie_stats['v'] / (movie_stats['v'] + m)) * movie_stats['R'] + \
                    (m / (movie_stats['v'] + m)) * C

# Top 10 global movies
top10_global = movie_stats.sort_values('WR', ascending=False).head(10)
top10_global[['title','WR','v','R']].to_csv(REPORT_PATH + "top10_global.csv", index=False)
top10_global_sorted = top10_global.dropna(subset=['title']).copy()
top10_global_sorted['title'] = top10_global_sorted['title'].astype(str)
plt.figure(figsize=(10,6))
plt.barh(top10_global_sorted.sort_values('WR')['title'],
         top10_global_sorted.sort_values('WR')['WR'], color='skyblue')
plt.xlabel("Weighted Rating (WR)")
plt.title("Top 10 Global Movies by Weighted Rating")
plt.tight_layout()
plt.savefig(REPORT_PATH + "top10_global_WR.png")
plt.close()
print(f"Top-10 global WR plot saved to {REPORT_PATH}top10_global_WR.png")
