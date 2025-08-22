"""
The following script prepares the data for evaluation using a time-aware splitting method.
"""

import os
import pandas as pd

DATA_RAW = "../data/raw"
DATA_PROCESSED = "../data/processed"
SPLITS_DIR = "../data/splits"


def map_ratings_to_titles(ratings_path, links_path, metadata_path):
    ratings = pd.read_csv(ratings_path)
    links = pd.read_csv(links_path)
    meta = pd.read_csv(metadata_path)

    # Cleaning & aligning ids
    ratings = ratings.dropna(subset=["userId", "movieId", "rating", "timestamp"]).drop_duplicates()
    links = links.dropna(subset=["movieId", "tmdbId"]).drop_duplicates()
    meta["id"] = pd.to_numeric(meta["id"], errors="coerce")
    meta = meta.dropna(subset=["id", "title"]).drop_duplicates(subset=["id"])
    meta["id"] = meta["id"].astype(int)
    links["tmdbId"] = links["tmdbId"].astype(int)

    # Mapping movieId -> tmdbId -> title
    rl = ratings.merge(links[["movieId","tmdbId"]], on="movieId", how="left")
    rl = rl.dropna(subset=["tmdbId"])
    rl["tmdbId"] = rl["tmdbId"].astype(int)

    rlm = rl.merge(meta[["id","title"]], left_on="tmdbId", right_on="id", how="left")
    rlm = rlm.dropna(subset=["title"])
    rlm = rlm[["userId","title","rating","timestamp"]].copy()
    rlm["timestamp"] = rlm["timestamp"].astype(int)
    return rlm

def time_aware_split(rlm, min_interactions=5, holdout_per_user=1, seed=42):
    # Filtering users
    counts = rlm.groupby("userId").size()
    keep_users = counts[counts >= min_interactions].index
    df = rlm[rlm["userId"].isin(keep_users)].copy()

    # Sorting by time per user
    df = df.sort_values(["userId","timestamp"])

    # Leave-last-N (holdout_per_user) for test
    def split_grp(grp):
        if len(grp) <= holdout_per_user:
            grp["split"] = "train"
            return grp
        grp.iloc[:-holdout_per_user, grp.columns.get_loc("rating")]
        grp["split"] = "train"
        grp.iloc[-holdout_per_user:, grp.columns.get_loc("split")] = "test"
        return grp

    df["split"] = "train"
    df = df.groupby("userId", group_keys=False).apply(split_grp)
    train = df[df["split"]=="train"].drop(columns=["split"])
    test  = df[df["split"]=="test"].drop(columns=["split"])
    return train, test

def save_popularity(train, out_path):
    pop = train.groupby("title").size().rename("count").reset_index()
    pop.to_csv(out_path, index=False)

if __name__ == "__main__":
    os.makedirs(SPLITS_DIR, exist_ok=True)
    print("Mapping ratings to titles...")
    rlm = map_ratings_to_titles(
        ratings_path=f"{DATA_RAW}/ratings_small.csv",
        links_path=f"{DATA_RAW}/links_small.csv",
        metadata_path=f"{DATA_PROCESSED}/processed_cb_data.csv",
    )
    print(f"Mapped rows: {len(rlm):,}")
    print("Time-aware split...")
    train, test = time_aware_split(rlm, min_interactions=5, holdout_per_user=1)
    train.to_csv(f"{SPLITS_DIR}/train_interactions.csv", index=False)
    test.to_csv(f"{SPLITS_DIR}/test_interactions.csv", index=False)
    print(f"Train: {len(train):,} | Test: {len(test):,}")
    print("Saving popularity from train...")
    save_popularity(train, f"{SPLITS_DIR}/popularity_train.csv")
    print("Done.")
