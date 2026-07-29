"""Master execution script for All Three Acts of NCCS & AFS Portfolio Project.

Runs sequentially:
- Act 1: Target Leakage Analysis (Model A, Model B, Model C)
- Act 2: NCCS Grid Adaptation & Divergence Profiling
- Act 3: Unsupervised Customer Segmentation (Analysis 1 & Analysis 2)
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, adjusted_rand_score, silhouette_score
from sklearn.cluster import KMeans, MiniBatchKMeans, AgglomerativeClustering
from statsmodels.stats.weightstats import DescrStatsW

# Ensure repository root is on sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import (
    load_and_preprocess_data,
    train_and_evaluate_weighted,
    build_nccs_grades_and_evaluate,
    characterize_divergence,
    INDV_DATA_PATH,
    HH_DATA_PATH,
)
from src.generate_afs_rfm_demo import generate as generate_afs

ALT_INDV_PATH = "/mnt/e/My Projects/Notebooks/RawData2021/Data/PCMS2021_Individual.dta"
ALT_HH_PATH = "/mnt/e/My Projects/Notebooks/RawData2021/Data/PCMS2021_Household.dta"

HONEST_MINIMAL = ['education_top', 'occupation_hhhead']
HONEST_FULL = [
    'education_top', 'occupation_hhhead', 'prov', 'dgub', 'ecob',
    'h02', 'h03', 'h04', 'h05', 'h06', 'h07', 'h08', 'h09'
]
LEAKY = [
    'education_top', 'occupation_hhhead', 'prov', 'dgub', 'ecob',
    'h02', 'h03', 'h04', 'h05', 'h06', 'h07', 'h08', 'h09',
    'h10_A', 'h10_B', 'h10_C', 'h10_D', 'h10_E', 'h10_F', 'h10_G',
    'h10_H', 'h10_I', 'h10_J', 'h10_K', 'h10_L', 'h10_M', 'h10_N',
    'amenity_score'
]


def main():
    print("#" * 80)
    print("RUNNING ALL THREE ACTS — END-TO-END PIPELINE")
    print("#" * 80 + "\n")

    indv_path = INDV_DATA_PATH
    hh_path = HH_DATA_PATH

    if not (os.path.exists(indv_path) and os.path.exists(hh_path)):
        if os.path.exists(ALT_INDV_PATH) and os.path.exists(ALT_HH_PATH):
            indv_path = ALT_INDV_PATH
            hh_path = ALT_HH_PATH

    has_survey = os.path.exists(indv_path) and os.path.exists(hh_path)

    if has_survey:
        print("--- ACT 1: TARGET LEAKAGE ANALYSIS ---")
        df_clean = load_and_preprocess_data(indv_path, hh_path)

        print("\n================ MODEL A: MINIMAL CORE (HONEST) ================")
        pipe_a, report_a, acc_a, base_a = train_and_evaluate_weighted(df_clean, HONEST_MINIMAL)

        print("\n================ MODEL B: FULL STRUCTURAL (HONEST) ================")
        pipe_b, report_b, acc_b, _ = train_and_evaluate_weighted(df_clean, HONEST_FULL)

        print("\n================ MODEL C: LEAKY MODEL ==========================")
        pipe_c, report_c, acc_c, _ = train_and_evaluate_weighted(df_clean, LEAKY)

        print("\n" + "--- ACT 2: NCCS GRID ADAPTATION & DIVERGENCE PROFILING ---")
        df_act2 = build_nccs_grades_and_evaluate(df_clean)
        characterize_divergence(df_act2)

        print("\n" + "--- ACT 3 / ANALYSIS 1: NCCS HOUSEHOLD CLUSTERING ---")
        X_nccs = df_act2[["education_norm", "durable_norm"]].values
        k_range = range(2, 21)
        n_households = len(X_nccs)

        # MiniBatchKMeans, not full KMeans: full KMeans re-scans all n_households
        # rows every Lloyd iteration, and this loop needs many K values x n_init=10
        # fits. MiniBatchKMeans updates centroids from small batches each
        # iteration instead, so it scales to n_households-sized data — the
        # standard technique for K-means diagnostics at this scale.
        print(f"\nNCCS Diagnostic Table (Inertia & Silhouette Score across K=2..20, n={n_households}):")
        print(f"{'K':<4} | {'Inertia':<12} | {'Silhouette Score':<16}")
        print("-" * 38)
        for k in k_range:
            km = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=10, batch_size=2048)
            lbls = km.fit_predict(X_nccs)
            # silhouette_score is O(n^2) on the full n_households — subsample it
            # the same way sklearn's own docs recommend for large datasets.
            sil = silhouette_score(X_nccs, lbls, sample_size=5000, random_state=42)
            print(f"{k:<4d} | {km.inertia_:<12.2f} | {sil:<16.4f}", flush=True)

        n_unique_grid = np.unique(X_nccs, axis=0).shape[0]
        print(f"\nUnique (education_norm, durable_norm) combinations in the data: {n_unique_grid}")
        print("(silhouette climbs monotonically here rather than plateauing because education_norm/")
        print(" durable_norm are each derived from small ordinal counts — a discrete grid, not")
        print(" continuous space; K approaching the grid's cardinality trivially improves both metrics)")

        k_nccs = 4
        km_nccs = MiniBatchKMeans(n_clusters=k_nccs, random_state=42, n_init=10, batch_size=2048)
        df_act2["kmeans_cluster"] = km_nccs.fit_predict(X_nccs)

        # Ward-linkage AgglomerativeClustering builds a full pairwise distance
        # structure with no connectivity constraint given — O(n^2) memory, which
        # for n_households would need on the order of a terabyte and was never
        # going to complete. Run the K-means-vs-Ward agreement check on a random
        # subsample instead (standard practice for Ward at this scale); the
        # actual crosstab against wqnt/nccs_grade below still uses K-means
        # labels for the FULL survey-weighted population, since that comparison
        # needs to stay population-representative.
        ward_n = min(5000, n_households)
        rng = np.random.default_rng(42)
        sub_idx = rng.choice(n_households, size=ward_n, replace=False)
        X_sub = X_nccs[sub_idx]
        km_sub_labels = MiniBatchKMeans(n_clusters=k_nccs, random_state=42, n_init=10, batch_size=2048).fit_predict(X_sub)
        ward_sub_labels = AgglomerativeClustering(n_clusters=k_nccs, linkage="ward").fit_predict(X_sub)

        ari_nccs = adjusted_rand_score(km_sub_labels, ward_sub_labels)
        print(f"\nNCCS K-Means vs Ward Agreement on a random {ward_n}-household subsample (Adjusted Rand Index): {ari_nccs:.4f}")
        print("(Ward doesn't scale to the full population without a connectivity constraint — this agreement check is subsample-based by design.)")

        order_5 = ["E", "D", "C", "B", "A"]
        ct_wqnt = pd.crosstab(df_act2["kmeans_cluster"], df_act2["NCCS"], values=df_act2["household_wt"], aggfunc="sum", normalize="all").reindex(columns=order_5, fill_value=0) * 100
        ct_grade = pd.crosstab(df_act2["kmeans_cluster"], df_act2["nccs_grade"], values=df_act2["household_wt"], aggfunc="sum", normalize="all").reindex(columns=order_5, fill_value=0) * 100

        print("\nSurvey-Weighted Crosstab: Discovered Clusters (full population) vs wqnt (% of pop):")
        print(ct_wqnt.round(2).to_markdown())
        print("\nSurvey-Weighted Crosstab: Discovered Clusters (full population) vs nccs_grade (% of pop):")
        print(ct_grade.round(2).to_markdown())

    else:
        print("Survey data files not found. Skipping Act 1, Act 2, and Act 3 Analysis 1 survey runs.")

    print("\n" + "--- ACT 3 / ANALYSIS 2: AFS CUSTOMER RFM CLUSTERING ---")
    df_afs = generate_afs(seed=42)

    df_afs["recency_norm"] = (df_afs["Recency"] - df_afs["Recency"].min()) / (df_afs["Recency"].max() - df_afs["Recency"].min())
    df_afs["frequency_norm"] = (df_afs["Frequency"] - df_afs["Frequency"].min()) / (df_afs["Frequency"].max() - df_afs["Frequency"].min())
    df_afs["monetary_norm"] = (df_afs["Monetary"] - df_afs["Monetary"].min()) / (df_afs["Monetary"].max() - df_afs["Monetary"].min())

    X_afs = df_afs[["recency_norm", "frequency_norm", "monetary_norm"]].values
    k_range = range(2, 11)

    print("\nAFS Diagnostic Table (Inertia & Silhouette Score across K=2..10):")
    print(f"{'K':<4} | {'Inertia':<12} | {'Silhouette Score':<16}")
    print("-" * 38)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbls = km.fit_predict(X_afs)
        print(f"{k:<4d} | {km.inertia_:<12.4f} | {silhouette_score(X_afs, lbls):<16.4f}")

    k_afs = 3  # true silhouette max (0.6001) and inertia elbow — see 26.01-nccs-classifier.md Act 3 notes
    km_afs = KMeans(n_clusters=k_afs, random_state=42, n_init=10)
    ward_afs = AgglomerativeClustering(n_clusters=k_afs, linkage="ward")

    df_afs["kmeans_cluster"] = km_afs.fit_predict(X_afs)
    df_afs["ward_cluster"] = ward_afs.fit_predict(X_afs)

    ari_afs = adjusted_rand_score(df_afs["kmeans_cluster"], df_afs["ward_cluster"])
    print(f"\nAFS K-Means vs Ward Agreement (Adjusted Rand Index): {ari_afs:.4f}")

    def assign_afs_rule_segment(row):
        days = row["Recency"]
        r = 5 if days <= 30 else (4 if days <= 60 else (3 if days <= 90 else (2 if days <= 180 else 1)))
        purchases = row["Total Purchases"]
        f = 5 if purchases >= 10 else (4 if purchases >= 6 else (3 if purchases >= 3 else (2 if purchases >= 2 else 1)))
        revenue = row["Total Revenue"]
        m = 5 if revenue >= 5000 else (4 if revenue >= 2000 else (3 if revenue >= 1000 else (2 if revenue >= 500 else 1)))
        comp = r + f + m
        if comp >= 13: return "Champion"
        elif comp >= 10: return "Loyal Customer"
        elif comp >= 8: return "Potential Loyalist"
        elif comp >= 6: return "Recent Customer"
        elif comp >= 4: return "At Risk"
        elif comp >= 2: return "Hibernating"
        else: return "Lost"

    df_afs["afs_rule_segment"] = df_afs.apply(assign_afs_rule_segment, axis=1)

    print("\nAFS Rule-Based 7-Segment Value Counts:")
    print(df_afs["afs_rule_segment"].value_counts().to_markdown())

    afs_order = ["Champion", "Loyal Customer", "Potential Loyalist", "Recent Customer", "At Risk", "Hibernating", "Lost"]
    ct_afs_rule = pd.crosstab(df_afs["kmeans_cluster"], df_afs["afs_rule_segment"]).reindex(columns=afs_order, fill_value=0)

    print("\nCrosstab: Discovered K-Means Clusters vs AFS Rule-Based 7 Segments:")
    print(ct_afs_rule.to_markdown())

    arch_order = ["Budget Builder", "Growth Aspirant", "Stable Provider", "Practical Achiever", "Premium Seeker"]
    ct_arch = pd.crosstab(df_afs["kmeans_cluster"], df_afs["archetype"]).reindex(columns=arch_order, fill_value=0)

    print("\nSecondary Crosstab: Discovered K-Means Clusters vs Generation Archetypes:")
    print(ct_arch.to_markdown())

    print("\n" + "#" * 80)
    print("ALL THREE ACTS COMPLETED SUCCESSFULLY.")
    print("#" * 80)


if __name__ == "__main__":
    main()
