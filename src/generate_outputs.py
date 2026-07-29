"""Generate sanitized, aggregate-only figures for outputs/.

Reuses src.pipeline's data loading and modeling functions as-is — no new
analysis decisions, no row-level data ever reaches a plot. Every number here
already appears in README.md / the notebooks; this just visualizes them.

Run from the repo root:
    NCCS_INDV_DATA_PATH=... NCCS_HH_DATA_PATH=... python -m src.generate_outputs
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.pipeline import (
    INDV_DATA_PATH,
    HH_DATA_PATH,
    load_and_preprocess_data,
    train_and_evaluate_weighted,
    build_nccs_grades_and_evaluate,
)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")

HONEST_MINIMAL = ["education_top", "occupation_hhhead"]
HONEST_FULL = HONEST_MINIMAL + ["prov", "dgub", "ecob", "h02", "h03", "h04", "h05", "h06", "h07", "h08", "h09"]
LEAKY = HONEST_FULL + [
    "h10_A", "h10_B", "h10_C", "h10_D", "h10_E", "h10_F", "h10_G",
    "h10_H", "h10_I", "h10_J", "h10_K", "h10_L", "h10_M", "h10_N",
    "amenity_score",
]


def plot_leakage_comparison(baseline, acc_a, acc_b, acc_c):
    labels = ["Baseline\n(majority class)", "Model A\n(minimal honest)", "Model B\n(full honest)", "Model C\n(leaky)"]
    values = [baseline, acc_a * 100, acc_b * 100, acc_c * 100]
    colors = ["#999999", "#4C72B0", "#4C72B0", "#C44E52"]
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, values, color=colors)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1, f"{v:.2f}%", ha="center", fontweight="bold")
    ax.set_ylabel("Weighted accuracy (%)")
    ax.set_title("Act 1 — honest structural lift vs. leakage lift")
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "act1_leakage_comparison.png"), dpi=150)
    plt.close(fig)


def plot_middle_class_f1(report_a, report_b, report_c):
    f1_a = report_a.set_index("Class").loc["C", "F1-Score (W)"]
    f1_b = report_b.set_index("Class").loc["C", "F1-Score (W)"]
    f1_c = report_c.set_index("Class").loc["C", "F1-Score (W)"]
    fig, ax = plt.subplots(figsize=(6, 5))
    values = [f1_a, f1_b, f1_c]
    bars = ax.bar(["Model A", "Model B", "Model C"], values, color=["#4C72B0", "#4C72B0", "#C44E52"])
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
    ax.set_ylabel("Weighted F1-score, middle class (C)")
    ax.set_title("Act 1 — middle-class F1 is where leakage shows up hardest")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "act1_middle_class_f1.png"), dpi=150)
    plt.close(fig)


def plot_act2_heatmap(df_act2, weight_col="household_wt"):
    order = ["A", "B", "C", "D", "E"]
    crosstab = (
        pd.crosstab(df_act2["nccs_grade"], df_act2["NCCS"], values=df_act2[weight_col], aggfunc="sum", normalize="all")
        .reindex(index=order, columns=order[::-1])
        * 100
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(crosstab, annot=True, fmt=".1f", cmap="Blues", cbar_kws={"label": "% of population"}, ax=ax)
    ax.set_xlabel("wqnt (census wealth quintile)")
    ax.set_ylabel("Constructed NCCS grade")
    ax.set_title("Act 2 — where the two schemes agree / diverge")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "act2_crosstab_heatmap.png"), dpi=150)
    plt.close(fig)


def plot_act2_divergence(df_act2, weight_col="household_wt"):
    total_wt = df_act2[weight_col].sum()
    poor_prof = df_act2[df_act2["rank_diff"] >= 2][weight_col].sum() / total_wt * 100
    rich_less_edu = df_act2[df_act2["rank_diff"] <= -2][weight_col].sum() / total_wt * 100
    fig, ax = plt.subplots(figsize=(6, 5))
    values = [poor_prof, rich_less_edu]
    bars = ax.bar(["Asset-poor\nprofessionals", "Asset-rich,\nless-educated"], values, color=["#55A868", "#DD8452"])
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.1, f"{v:.2f}%", ha="center", fontweight="bold")
    ax.set_ylabel("% of population")
    ax.set_title("Act 2 — who the two schemes disagree about")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "act2_divergence.png"), dpi=150)
    plt.close(fig)


def plot_act3_clustering():
    from src.generate_afs_rfm_demo import generate
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    df = generate(seed=42)
    df["recency_norm"] = (df["Recency"] - df["Recency"].min()) / (df["Recency"].max() - df["Recency"].min())
    df["frequency_norm"] = (df["Frequency"] - df["Frequency"].min()) / (df["Frequency"].max() - df["Frequency"].min())
    df["monetary_norm"] = (df["Monetary"] - df["Monetary"].min()) / (df["Monetary"].max() - df["Monetary"].min())

    X_afs = df[["recency_norm", "frequency_norm", "monetary_norm"]].values

    # Elbow and Silhouette
    k_range = range(2, 11)
    inertias, sil_scores = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_afs)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_afs, labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(list(k_range), inertias, marker="o", color="#4C72B0")
    ax1.set_title("Act 3 — AFS RFM Inertia vs K")
    ax1.set_xlabel("K")
    ax1.set_ylabel("Inertia")

    ax2.plot(list(k_range), sil_scores, marker="s", color="#55A868")
    ax2.set_title("Act 3 — AFS RFM Silhouette Score vs K")
    ax2.set_xlabel("K")
    ax2.set_ylabel("Silhouette Score")

    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "act3_elbow_silhouette.png"), dpi=150)
    plt.close(fig)

    # Confusion matrix vs AFS rule-based segments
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

    df["afs_rule_segment"] = df.apply(assign_afs_rule_segment, axis=1)
    km_afs = KMeans(n_clusters=3, random_state=42, n_init=10)  # true silhouette max (0.6001) and inertia elbow
    df["Cluster"] = [f"Cluster {c}" for c in km_afs.fit_predict(X_afs)]
    order = ["Champion", "Loyal Customer", "Potential Loyalist", "Recent Customer", "At Risk", "Hibernating", "Lost"]
    ct = pd.crosstab(df["Cluster"], df["afs_rule_segment"]).reindex(columns=order, fill_value=0)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(ct, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("Act 3 — Discovered Clusters vs AFS Rule-Based 7 Segments")
    ax.set_xlabel("AFS Rule-Based Segment")
    ax.set_ylabel("Discovered Cluster")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "act3_cluster_heatmap.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if os.path.exists(INDV_DATA_PATH) and os.path.exists(HH_DATA_PATH):
        df_clean = load_and_preprocess_data(INDV_DATA_PATH, HH_DATA_PATH)

        _, report_a, acc_a, baseline = train_and_evaluate_weighted(df_clean, HONEST_MINIMAL)
        _, report_b, acc_b, _ = train_and_evaluate_weighted(df_clean, HONEST_FULL)
        _, report_c, acc_c, _ = train_and_evaluate_weighted(df_clean, LEAKY)
        plot_leakage_comparison(baseline, acc_a, acc_b, acc_c)
        plot_middle_class_f1(report_a, report_b, report_c)

        df_act2 = build_nccs_grades_and_evaluate(df_clean)
        plot_act2_heatmap(df_act2)
        plot_act2_divergence(df_act2)

    plot_act3_clustering()
    print(f"Figures written to {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()


