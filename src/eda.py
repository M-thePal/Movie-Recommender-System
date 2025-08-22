"""
Exploratory data analysis for Task 1 of the project:
    1. Loading ratings + processed metadata
    2. Summarizing ratings distribution, long-tail effects, sparsity, and temporal dynamics
    3. Exploring coverage across genres, languages, and countries
    4. Saving plots and summary tables into report/eda/
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Paths
RAW_PATH = "../data/raw/"
PROC_PATH = "../data/processed/"
REPORT_PATH = "../report/eda/"
os.makedirs(REPORT_PATH, exist_ok=True)

# Loading the data
ratings = pd.read_csv(RAW_PATH + "ratings.csv")
movies = pd.read_csv(PROC_PATH + "processed_cb_data.csv")
print(f"Files opened => Ratings: {ratings.shape}, Movies: {movies.shape}")

# 1. Ratings Distribution
plt.figure(figsize=(6,4))
sns.histplot(ratings['rating'], bins=10, kde=False)
plt.title("Distribution of Ratings")
plt.xlabel("Rating")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(REPORT_PATH + "rating_distribution.png")
plt.close()

# 2. Long-Tail: Users & Movies
user_counts = ratings['userId'].value_counts()
movie_counts = ratings['movieId'].value_counts()

plt.figure(figsize=(8,4))
sns.histplot(user_counts, bins=50, log_scale=(True, False))
plt.title("Long-Tail of Users (log-scale)")
plt.xlabel("#Ratings per User")
plt.ylabel("Count of Users")
plt.tight_layout()
plt.savefig(REPORT_PATH + "longtail_users.png")
plt.close()

plt.figure(figsize=(8,4))
sns.histplot(movie_counts, bins=50, log_scale=(True, False))
plt.title("Long-Tail of Movies (log-scale)")
plt.xlabel("#Ratings per Movie")
plt.ylabel("Count of Movies")
plt.tight_layout()
plt.savefig(REPORT_PATH + "longtail_movies.png")
plt.close()

# 3. Sparsity
n_users = ratings['userId'].nunique()
n_movies = ratings['movieId'].nunique()
n_ratings = len(ratings)
sparsity = 1 - (n_ratings / (n_users * n_movies))
with open(REPORT_PATH + "sparsity.txt", "w") as f:
    f.write(f"Users: {n_users}\nMovies: {n_movies}\nRatings: {n_ratings}\n")
    f.write(f"Sparsity: {sparsity:.4f}\n")

# 4. Temporal Dynamics
ratings['datetime'] = pd.to_datetime(ratings['timestamp'], unit='s')
ratings['year'] = ratings['datetime'].dt.year
plt.figure(figsize=(8,4))
ratings.groupby('year')['rating'].count().plot()
plt.title("Ratings Over Time")
plt.xlabel("Year")
plt.ylabel("Count of Ratings")
plt.tight_layout()
plt.savefig(REPORT_PATH + "ratings_over_time.png")
plt.close()

# 5. Coverage Across Genres
genre_counts = {}
for row in movies['genres']:
    if isinstance(row, str):
        for g in eval(row):
            genre_counts[g] = genre_counts.get(g, 0) + 1
genre_df = pd.DataFrame.from_dict(genre_counts, orient='index',
                                  columns=['count']).sort_values('count', ascending=False)
genre_df.to_csv(REPORT_PATH + "genre_counts.csv")

plt.figure(figsize=(8,6))
genre_df.head(15).sort_values('count').plot(kind="barh", legend=False)
plt.title("Top Genres")
plt.xlabel("Number of Movies")
plt.ylabel("Genre")
plt.tight_layout()
plt.savefig(REPORT_PATH + "genre_distribution.png")
plt.close()

# 6. Coverage Across Languages
lang_counts = movies['original_language'].value_counts().head(20)
lang_counts.to_csv(REPORT_PATH + "language_counts.csv")
plt.figure(figsize=(8,6))
lang_counts.sort_values().plot(kind="barh", legend=False)
plt.title("Top Languages")
plt.xlabel("Number of Movies")
plt.ylabel("Language")
plt.tight_layout()
plt.savefig(REPORT_PATH + "language_distribution.png")
plt.close()

# 7. Coverage Across Countries
country_counts = {}
for row in movies['production_countries']:
    if isinstance(row, str):
        for c in eval(row):
            country_counts[c] = country_counts.get(c, 0) + 1
country_df = pd.DataFrame.from_dict(country_counts, orient='index',
                                    columns=['count']).sort_values('count', ascending=False)
country_df.to_csv(REPORT_PATH + "country_counts.csv")

plt.figure(figsize=(8,6))
country_df.head(15).sort_values('count').plot(kind="barh", legend=False)
plt.title("Top Production Countries")
plt.xlabel("Number of Movies")
plt.ylabel("Country")
plt.tight_layout()
plt.savefig(REPORT_PATH + "country_distribution.png")
plt.close()

# 8. Save row counts
with open(REPORT_PATH + "row_counts.txt", "w") as f:
    f.write(f"Ratings raw: {ratings.shape}\n")
    f.write(f"Movies processed: {movies.shape}\n")
    f.write(f"Users: {n_users}, Movies: {n_movies}, Ratings: {n_ratings}\n")

# 9. Number of Movies per Year
movies_per_year = movies['release_year'].value_counts().sort_index()
movies_per_year.to_csv(REPORT_PATH + "movies_per_year.csv")
plt.figure(figsize=(12,6))
movies_per_year.plot(kind="line", marker='o')
plt.title("Number of Movies per Year")
plt.xlabel("Year")
plt.ylabel("Number of Movies")
plt.grid(True)
plt.tight_layout()
plt.savefig(REPORT_PATH + "movies_per_year_line.png")
plt.close()

print(f'Results and figures saved in {REPORT_PATH}.')
