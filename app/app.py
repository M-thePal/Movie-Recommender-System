import streamlit as st
import numpy as np
import requests
import os
from light_cb_recommender import ContentIndexer

# TMDB API key for loading posters
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "259851d7ff8e2947fb4f0ef5aaa4e9cb")

def fetch_poster(tmdb_id: int) -> str:
    """Fetch poster URL from TMDb."""
    try:
        if tmdb_id is None or np.isnan(tmdb_id):
            raise ValueError("invalid tmdb id")
        url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}?api_key={TMDB_API_KEY}"
        r = requests.get(url, timeout=5)
        r.raise_for_status()
        data = r.json()
        poster_path = data.get("poster_path")
        if poster_path:
            return f"https://image.tmdb.org/t/p/w500{poster_path}"
    except Exception:
        pass
    return "https://via.placeholder.com/342x513?text=No+Poster"


@st.cache_resource
def initialize_cb():
    """
    Load the light content-based model artifacts.
    Returns: cb_model, movies_df, movie_list
    """
    cb = ContentIndexer()
    cb.load_model()
    movies = cb.data
    # ensuring titles are unique and drop NA titles
    movies = movies.dropna(subset=["title"]).reset_index(drop=True)
    movie_list = movies["title"].astype(str).unique().tolist()
    return cb, movies, movie_list


st.set_page_config(page_title="Movie Recommender System", layout="wide")
st.title("🎬 Movie Recommender System")

# initializing model & data
with st.spinner("Loading model and movie data..."):
    cb_model, movies_df, movie_list = initialize_cb()

st.write("Select one or more movies and set a preference (rank) for each.")

# movie selector
selected = st.multiselect("Choose movies:", movie_list, max_selections=6)

# dynamic rank sliders for each selected movie
ranks = {}
if selected:
    st.markdown("### Set rank for each selected movie")
    cols = st.columns(1)
    for m in selected:
        # default rank 7.0
        ranks[m] = st.slider(f"Rank for: {m}", min_value=0.0, max_value=10.0, value=7.0, step=0.1, key=f"rank_{m}")

# number of recommendations
k = st.sidebar.slider("Number of recommendations", min_value=1, max_value=12, value=5)
if st.button("Show Recommendations"):
    if not selected:
        st.warning("Please select at least one movie to get recommendations.")
    else:
        titles = selected
        rank_list = [float(ranks[t]) for t in titles]

        try:
            recs = cb_model.get_recommendations(titles, rank=rank_list, k=k)
        except Exception as e:
            st.error(f"Error while generating recommendations: {e}")
            recs = []

        if not recs:
            st.info("No recommendations returned. Try different seed movies or ranks.")
        else:
            posters = []
            for title in recs:
                try:
                    row = movies_df[movies_df["title"] == title].iloc[0]
                    tmdb_id = None
                    if "id" in row.index:
                        tmdb_id = row["id"]
                    elif "tmdbId" in row.index:
                        tmdb_id = row["tmdbId"]
                    poster_url = fetch_poster(tmdb_id)
                except Exception:
                    poster_url = "https://via.placeholder.com/342x513?text=No+Poster"
                posters.append(poster_url)

            # display results in columns
            n_cols = len(recs)
            cols = st.columns(n_cols)
            for i, col in enumerate(cols):
                with col:
                    st.subheader(recs[i])
                    st.image(posters[i], use_container_width=True)
