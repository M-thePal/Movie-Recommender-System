import os
import pandas as pd
from evaluator import (CBWrapper, CFWrapper, HybridWrapper, evaluate, bootstrap_ci,
                       REPORT_DIR, FIG_DIR, METRICS_DIR, SPLITS_DIR)
from light_cb_recommender import ContentIndexer
from cf_recommender import CFRecommender
import matplotlib.pyplot as plt


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)

    print("Loading CB artifacts...")
    cb = ContentIndexer()
    cb.load_model()
    cbw = CBWrapper(cb)
    print("CB loaded.")

    print("Loading CF artifacts...")
    cf = CFRecommender(approach="item-item")
    cf.load_model()
    cfw = CFWrapper(cf)
    print("CF loaded.")

    print("Loading Hybrid...")
    alpha = 0.6
    hyb = HybridWrapper(cbw, cfw, alpha=alpha)
    print(f"Hybrid ready (alpha={alpha}).")

    # Evaluation
    models = {
        "CB": cbw,
        "CF_item": cfw,
        "Hybrid": hyb
    }

    K_list = (10, 20)
    per_user, coverage_df = evaluate(
        models=models,
        train_path=f"{SPLITS_DIR}/train_interactions.csv",
        test_path=f"{SPLITS_DIR}/test_interactions.csv",
        popularity_path=f"{SPLITS_DIR}/popularity_train.csv",
        cb_tfidf_matrix=cb.tfidf_matrix,
        cb_title_to_row={t: i for i, t in enumerate(cb.data["title"])},
        K_list=K_list,
        num_negatives=1000,
        seed=42
    )

    per_user.to_csv(f"{METRICS_DIR}/per_user_metrics.csv", index=False)
    coverage_df.to_csv(f"{METRICS_DIR}/coverage.csv", index=False)

    # Aggregate + Bootstrap CIs
    metric_cols = []
    for K in K_list:
        metric_cols += [f"precision@{K}", f"recall@{K}", f"hit@{K}", f"map@{K}", f"ndcg@{K}", f"novelty@{K}", f"ild@{K}"]

    summary = bootstrap_ci(per_user, metric_cols=metric_cols, n_boot=500, seed=42)
    summary.to_csv(f"{METRICS_DIR}/summary_bootstrap.csv", index=False)

    # Plots
    def plot_metric(metric_name, title):
        sub = summary[summary["metric"] == metric_name].copy()
        order = ["CB","CF_item","Hybrid"]
        sub["model"] = pd.Categorical(sub["model"], order)
        sub = sub.sort_values("model")
        plt.figure(figsize=(6.5, 4.2))
        plt.bar(sub["model"], sub["mean"], yerr=[sub["mean"]-sub["ci_lower"], sub["ci_upper"]-sub["mean"]],
                capsize=4)
        plt.ylabel(metric_name)
        plt.title(title)
        plt.tight_layout()
        out = f"{FIG_DIR}/{metric_name.replace('@','_at_')}.png"
        plt.savefig(out, dpi=200)
        plt.close()

    # Core ranking metrics @10 and @20
    for K in K_list:
        plot_metric(f"precision@{K}", f"Precision@{K}")
        plot_metric(f"recall@{K}",    f"Recall@{K}")
        plot_metric(f"hit@{K}",       f"Hit Rate@{K}")
        plot_metric(f"map@{K}",       f"MAP@{K}")
        plot_metric(f"ndcg@{K}",      f"NDCG@{K}")
        plot_metric(f"novelty@{K}",   f"Novelty@{K}")
        plot_metric(f"ild@{K}",       f"Intra-list Diversity@{K}")

    # Coverage plots
    for K in K_list:
        sub = coverage_df[coverage_df["K"]==K]
        order = ["CB","CF_item","Hybrid"]
        sub["model"] = pd.Categorical(sub["model"], order)
        sub = sub.sort_values("model")
        plt.figure(figsize=(6.5, 4.2))
        plt.bar(sub["model"], sub["coverage"])
        plt.ylabel("Catalog Coverage")
        plt.title(f"Coverage@{K}")
        plt.tight_layout()
        out = f"{FIG_DIR}/coverage_at_{K}.png"
        plt.savefig(out, dpi=200)
        plt.close()

    print("Evaluation complete. Metrics saved to report/.")

if __name__ == "__main__":
    main()
