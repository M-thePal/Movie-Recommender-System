"""
Cleaning and saving the datasets related to the content-based recommender system and combining them:
    * movies_metadata
    * keywords
    * credits

Each dataset is cleaned and merged into the main dataset, with irrelevant and redundant features being removed.
Insights in `Data Understanding and Insights.ipynb`

NOTE: Datasets related to the CF recommender system are clean and do not need preparation

Result:
    Movies data opened: shape = (45466, 24)
    Processed CB data saved: shape = (44087, 11)
"""

import pandas as pd
import ast, json


# Utility functions
def json_to_list(row, want='name'):
    if pd.isna(row) or row in ['', '[]']:
        return []
    try:
        parsed = json.loads(row)
    except:
        try:
            parsed = ast.literal_eval(row)
        except:
            return []
    if not isinstance(parsed, list):
        return []
    return [d.get(want, None) for d in parsed if isinstance(d, dict)]


def convert_cast(text, top_n=3):
    L = []
    try:
        parsed = ast.literal_eval(text)
    except:
        return L
    for i, item in enumerate(parsed):
        if i >= top_n:
            break
        L.append(item.get('name'))
    return L


def fetch_director(text):
    L = []
    try:
        parsed = ast.literal_eval(text)
    except:
        return L
    for i in parsed:
        if i.get('job') == 'Director':
            L.append(i.get('name'))
    return L


def convert_keywords(text):
    L = []
    try:
        parsed = ast.literal_eval(text)
    except:
        return L
    for i in parsed:
        L.append(i.get('name'))
    return L


# Loading and cleaning movies_metadata
data = pd.read_csv('../data/raw/movies_metadata.csv', low_memory=False)
print("Movies data opened: shape =", data.shape)
data.drop_duplicates(inplace=True)

# Parsing JSON columns that remain
for col in ['genres', 'production_countries']:
    if col in data.columns:
        data[col] = data[col].apply(json_to_list)

# Release year
data = data[~data['release_date'].isna()]
data['release_date'] = pd.to_datetime(data['release_date'], errors='coerce')
data['release_year'] = data['release_date'].dt.year

# These columns that are dropped
drop_cols = [
    'budget', # Too many 0 values (probably NaN)
    'belongs_to_collection', # Too many missing values
    'adult', 'video', 'status', # 1 unique value => not helpful
    'imdb_id', 'vote_count', 'vote_average', 'popularity', # Not useful in this task
    'revenue', 'runtime', 'production_companies', 'homepage', # Not useful in this task
    'original_title', 'release_date', 'spoken_languages', 'tagline', # This information already existed in another
                                                                     # feature or extracted and added to the dataset
]

for col in drop_cols:
    if col in data.columns:
        data.drop(col, axis=1, inplace=True)

# Loading and cleaning credits
credit_data = pd.read_csv('../data/raw/credits.csv')
credit_data.drop_duplicates(inplace=True)
credit_data['cast'] = credit_data['cast'].apply(convert_cast)
credit_data['crew'] = credit_data['crew'].apply(fetch_director)

# Loading and cleaning keywords
keywords_data = pd.read_csv('../data/raw/keywords.csv')
keywords_data.drop_duplicates(inplace=True)
keywords_data['keywords'] = keywords_data['keywords'].apply(convert_keywords)

# Merging the datasets
data['id'] = pd.to_numeric(data['id'], errors='coerce')
data = data.merge(credit_data[['id','cast','crew']], on='id', how='left')
data = data.merge(keywords_data[['id','keywords']], on='id', how='left')

# Final cleaning
data.dropna(inplace=True)
data = data[~data[['id']].duplicated()]
data = data.reset_index(drop=True)

# Saving processed CB data
data.to_csv('../data/processed/processed_cb_data.csv', index=False)
print("Processed CB data saved: shape =", data.shape)
