"""
The implementations of the evaluators of the recommender systems.
Metrics:
    * Accuracy Metrics
    * Beyond-Accuracy Metrics
    * Candidate Generation & Fairness
    * Statistical Confidence
Run runner_eval.py for the results.
"""

import math
import numpy as np
import pandas as pd
from itertools import combinations
from typing import List, Dict, Tuple
from light_cb_recommender import ContentIndexer
from cf_recommender import CFRecommender

REPORT_DIR = "../report"
FIG_DIR = f"{REPORT_DIR}/figures"
METRICS_DIR = f"{REPORT_DIR}/metrics"
SPLITS_DIR = "../data/splits"


# Metric helpers (per-user)
def precision_at_k(recs: List[str], gt: List[str], k: int) -> float:
    if k == 0: return 0.0
    recs_k = recs[:k]
    return len(set(recs_k) & set(gt)) / k


def recall_at_k(recs: List[str], gt: List[str], k: int) -> float:
    if len(gt) == 0: return 0.0
    recs_k = recs[:k]
    return len(set(recs_k) & set(gt)) / len(gt)


def hit_rate_at_k(recs: List[str], gt: List[str], k: int) -> float:
    recs_k = recs[:k]
    return 1.0 if len(set(recs_k) & set(gt)) > 0 else 0.0


def ap_at_k(recs: List[str], gt: List[str], k: int) -> float:
    """Average Precision@K (for binary relevance)."""
    if not gt: return 0.0
    score = 0.0
    hits = 0
    recs_k = recs[:k]
    for i, r in enumerate(recs_k, start=1):
        if r in gt:
            hits += 1
            score += hits / i
    return score / min(len(gt), k)


def ndcg_at_k(recs: List[str], gt: List[str], k: int) -> float:
    if not gt: return 0.0
    recs_k = recs[:k]
    dcg = 0.0
    for i, r in enumerate(recs_k, start=1):
        if r in gt:
            dcg += 1.0 / math.log2(i + 1)
    # IDCG for binary relevance
    ideal_hits = min(len(gt), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / (idcg + 1e-12)


# Diversity / Coverage / Novelty
def catalog_coverage(all_recs: List[List[str]], catalog: List[str], k: int) -> float:
    items = set()
    for recs in all_recs:
        items.update(recs[:k])
    return len(items) / max(1, len(catalog))


def novelty_at_k(recs: List[str], popularity: Dict[str, int], total_count: int, k: int) -> float:
    """Self-Information based novelty: average -log2(p(i))."""
    if k == 0: return 0.0
    recs_k = recs[:k]
    vals = []
    for i in recs_k:
        p = popularity.get(i, 0) / max(1, total_count)
        vals.append(-np.log2(p + 1e-12))
    return float(np.mean(vals)) if vals else 0.0


def intra_list_diversity_at_k(recs: List[str], title_to_row: Dict[str, int], item_matrix, k: int) -> float:
    """ILD = 1 - mean cosine similarity among pairs (using CB TF-IDF)."""
    recs_k = [r for r in recs[:k] if r in title_to_row]
    if len(recs_k) < 2:
        return 0.0
    rows = [title_to_row[r] for r in recs_k]
    vecs = item_matrix[rows]
    sims = (vecs @ vecs.T).toarray()
    pairs = []
    for i, j in combinations(range(len(recs_k)), 2):
        pairs.append(sims[i, j])
    mean_sim = float(np.mean(pairs)) if pairs else 1.0
    return 1.0 - mean_sim


class CBWrapper:
    def __init__(self, cb: ContentIndexer):
        self.cb = cb
        self.title_to_idx = {t: i for i, t in enumerate(self.cb.data["title"])}
        self.idx_to_title = list(self.cb.data["title"])

    def recommend(self, seed_titles: List[str], exclude: set, candidate_titles: List[str], topn: int) -> List[str]:
        # Building user vector = mean of seed vectors
        idxs = [self.title_to_idx[t] for t in seed_titles if t in self.title_to_idx]
        if not idxs:
            return []
        user_vec = self.cb.tfidf_matrix[idxs].mean(axis=0)
        cand_idxs = [self.title_to_idx[t] for t in candidate_titles if t in self.title_to_idx and t not in exclude]
        if not cand_idxs:
            return []
        scores = np.asarray((self.cb.tfidf_matrix[cand_idxs] @ user_vec.T)).ravel()
        order = np.argsort(scores)[::-1][:topn]
        return [candidate_titles[i] for i in np.array(range(len(cand_idxs)))[order]]


class CFWrapper:
    def __init__(self, cf: CFRecommender):
        self.cf = cf
        self.index_titles = list(self.cf.item_similarity_df.index)
        self.title_to_row = {t: i for i, t in enumerate(self.index_titles)}

    def recommend(self, seed_titles: List[str], exclude: set, candidate_titles: List[str], topn: int) -> List[str]:
        scores = np.zeros(len(self.index_titles), dtype=np.float32)
        valid_seeds = [t for t in seed_titles if t in self.title_to_row]
        for t in valid_seeds:
            scores += self.cf.item_similarity_df.loc[t].values.astype(np.float32)
        # masking seen and non-candidates
        for t in seed_titles:
            if t in self.title_to_row:
                scores[self.title_to_row[t]] = -np.inf
        # masking items not in candidate set
        cand_mask = np.zeros_like(scores, dtype=bool)
        for t in candidate_titles:
            r = self.title_to_row.get(t, None)
            if r is not None and t not in exclude:
                cand_mask[r] = True
        scores[~cand_mask] = -np.inf
        top_idx = np.argpartition(scores, -topn)[-topn:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [self.index_titles[i] for i in top_idx if np.isfinite(scores[i])]


class HybridWrapper:
    def __init__(self, cbw: CBWrapper, cfw: CFWrapper, alpha: float):
        self.cbw = cbw
        self.cfw = cfw
        self.alpha = alpha

    def recommend(self, seed_titles: List[str], exclude: set, candidate_titles: List[str], topn: int) -> List[str]:
        cb_list = self.cbw.recommend(seed_titles, exclude, candidate_titles, topn=len(candidate_titles))
        cf_list = self.cfw.recommend(seed_titles, exclude, candidate_titles, topn=len(candidate_titles))

        def to_scores(lst):
            if not lst: return {}
            n = len(lst)
            s = {t: (n - i) / n for i, t in enumerate(lst)}
            # min-max normalize
            vmax = max(s.values())
            vmin = min(s.values())
            if vmax > vmin:
                for k in s: s[k] = (s[k] - vmin) / (vmax - vmin)
            else:
                for k in s: s[k] = 0.0
            return s

        cb_scores = to_scores(cb_list)
        cf_scores = to_scores(cf_list)
        all_cands = set(candidate_titles) - set(exclude)
        blended = {}

        for t in all_cands:
            blended[t] = self.alpha * cf_scores.get(t, 0.0) + (1 - self.alpha) * cb_scores.get(t, 0.0)

        if not blended:
            return []

        items = np.array(list(blended.keys()))
        vals = np.array([blended[t] for t in items])
        top_idx = np.argpartition(vals, -topn)[-topn:]
        top_idx = top_idx[np.argsort(vals[top_idx])[::-1]]
        return items[top_idx].tolist()


# Evaluation loop
def evaluate(models: Dict[str, object],
             train_path: str,
             test_path: str,
             popularity_path: str,
             cb_tfidf_matrix,
             cb_title_to_row: Dict[str,int],
             K_list=(10,20),
             num_negatives: int = 1000,
             seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:

    rng = np.random.default_rng(seed)

    # Loading data
    train = pd.read_csv(train_path)
    test  = pd.read_csv(test_path)
    pop_df = pd.read_csv(popularity_path)
    pop_dict = dict(zip(pop_df["title"], pop_df["count"]))
    total_pop = int(pop_df["count"].sum())

    # Catalog = all titles seen in train
    catalog = sorted(train["title"].unique().tolist())

    # Build user -> seen titles (train)
    user_train = train.groupby("userId")["title"].apply(set).to_dict()
    user_test  = test.groupby("userId")["title"].apply(list).to_dict()

    # Per-user metrics records
    rows = []

    # Precompute candidate pools with negative sampling
    catalog_set = set(catalog)
    user_candidates = {}
    for u, seen in user_train.items():
        unseen = list(catalog_set - set(seen))
        if num_negatives is None:
            cands = unseen
        else:
            if len(unseen) <= num_negatives:
                cands = unseen
            else:
                cands = rng.choice(unseen, size=num_negatives, replace=False).tolist()
        for gt in user_test.get(u, []):
            if gt in catalog_set and gt not in cands:
                cands.append(gt)
        user_candidates[u] = cands

    # Evaluate each user
    users = sorted(set(train["userId"]) & set(test["userId"]))
    for u in users:
        seeds = list(user_train[u])
        heldout = user_test.get(u, [])
        if not heldout:
            continue

        exclude = set(seeds)
        candidates = user_candidates[u]

        for model_name, model in models.items():
            recs_k = {}
            ranked = model.recommend(seeds, exclude=exclude, candidate_titles=candidates, topn=max(K_list))
            if not ranked:
                ranked = []

            # metrics by K
            recs_k["userId"] = u
            recs_k["model"] = model_name

            for K in K_list:
                prec = precision_at_k(ranked, heldout, K)
                rec  = recall_at_k(ranked, heldout, K)
                hit  = hit_rate_at_k(ranked, heldout, K)
                mapk = ap_at_k(ranked, heldout, K)
                ndcg = ndcg_at_k(ranked, heldout, K)
                nov  = novelty_at_k(ranked, pop_dict, total_pop, K)
                ild  = intra_list_diversity_at_k(ranked, cb_title_to_row, cb_tfidf_matrix, K)

                recs_k[f"precision@{K}"] = prec
                recs_k[f"recall@{K}"] = rec
                recs_k[f"hit@{K}"] = hit
                recs_k[f"map@{K}"] = mapk
                recs_k[f"ndcg@{K}"] = ndcg
                recs_k[f"novelty@{K}"] = nov
                recs_k[f"ild@{K}"] = ild

            rows.append(recs_k)

    per_user = pd.DataFrame(rows)

    # Catalog coverage
    cov_rows = []
    for model_name, model in models.items():
        all_recs = []
        for u in users:
            seeds = list(user_train[u])
            exclude = set(seeds)
            candidates = user_candidates[u]
            ranked = model.recommend(seeds, exclude=exclude, candidate_titles=candidates, topn=max(K_list))
            all_recs.append(ranked)
        for K in K_list:
            cov = catalog_coverage(all_recs, catalog, K)
            cov_rows.append({"model": model_name, "K": K, "coverage": cov})
    coverage_df = pd.DataFrame(cov_rows)
    return per_user, coverage_df


# Bootstrap CIs
def bootstrap_ci(per_user_df: pd.DataFrame, metric_cols: List[str], n_boot: int = 500, seed: int = 42):
    rng = np.random.default_rng(seed)
    results = []
    for model, g in per_user_df.groupby("model"):
        n = len(g)
        for m in metric_cols:
            dist = []
            idx = np.arange(n)
            for _ in range(n_boot):
                sample = g.iloc[rng.choice(idx, size=n, replace=True)]
                dist.append(sample[m].mean())
            dist = np.array(dist)
            results.append({
                "model": model,
                "metric": m,
                "mean": g[m].mean(),
                "ci_lower": float(np.percentile(dist, 2.5)),
                "ci_upper": float(np.percentile(dist, 97.5))
            })
    return pd.DataFrame(results)
