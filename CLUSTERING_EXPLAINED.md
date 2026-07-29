# NCCS & AFS Customer Segmentation: A Simple Explanation

This document answers 6 fundamental questions about unsupervised clustering, customer segmentation, and feature spaces — using everyday analogies, updated 2026-07-28 to match the real, executed results (the K values and numbers below are no longer the original placeholders).

---

## Part 1: NCCS Household Clustering (Education vs. Durable Asset Space)

### 1. Why wasn't $K$ hardcoded to 5 to match `wqnt`? What would hardcoding it have silently assumed?

#### The T-Shirt Sizes Analogy
Imagine a clothing store that sells shirts in **5 fixed sizes**: XS, S, M, L, and XL.

If you invite 500 people into a gym and force them into 5 groups *just because you happen to have 5 shirt sizes*, you are making a hidden assumption: you are assuming that human bodies naturally cluster into 5 neat sizes. But what if the people in the gym are actually 3 distinct groups, or 7 different groups?

#### What Hardcoding $K=5$ Silently Assumes:
The census wealth index (`wqnt`) divides the population into 5 equal 20% slices (quintiles) simply as an administrative sorting convenience.

If we hardcode $K=5$ in clustering, we silently assume that:
1. Society is naturally pre-divided into 5 distinct, isolated social classes.
2. The boundaries of those classes match the census bureau's equal 20% cutoffs.

#### The Data-Driven Alternative, and What It Actually Found:
Instead of forcing $K=5$, we tested $K=2$ through $K=20$ using **Elbow plots (Inertia)** and **Silhouette scores**. The real result is more interesting than a clean "peak": silhouette does **not** plateau anywhere in this range — it climbs monotonically from 0.42 at $K=2$ toward the high 0.8s by $K=20$.

The reason turns out to be structural, not a modeling failure: `education_norm` and `durable_norm` are each built from small ordinal counts — only 7 distinct education levels and 15 distinct durable-count levels — so the "2D space" is really a **discrete grid of at most 100 unique combinations**. As $K$ approaches that number, K-means can assign close to one cluster per unique grid cell, which trivially improves both metrics without discovering any real segment structure. Chasing the silhouette score here would just re-derive the grid's own resolution.

So we picked $K=4$ on a different, honest basis: the *inertia* curve's steepest relative drops happen between $K=2$ and $K=6$; after that, each extra cluster buys smaller and noisier reductions until the grid's discreteness takes over entirely. $K=4$ sits past the steepest early gains, stays small enough to be interpretable as customer segments, and deliberately avoids chasing a metric into a region where it stops meaning anything.

---

### 2. K-means and Ward hierarchical clustering were run at the same $K$ — what does it mean when they agree, and what if they disagree?

#### What Ward Linkage Actually Is
Ward linkage is not a type of cluster and not a place — it's a **merge rule**. Hierarchical clustering starts with every household as its own tiny cluster, then repeatedly merges two clusters into one, over and over, until only $K$ remain. Different linkage methods differ only in *which two clusters get merged at each step*. Ward's specific rule: at every step, out of all possible pairs, merge whichever pair would cause the **smallest possible increase in total within-cluster variance**. That's the whole definition — nothing about geography, nothing about "similar customers" as a stand-alone idea (that's just what any decent clustering method produces, regardless of linkage rule).

#### The Analogy of Two Different Investigators
* **K-Means (The City Planner):** Draws circular boundaries around neighborhoods on a map, trying to minimize the distance from the center of each circle.
* **Ward Hierarchical Clustering (The Variance-Minimizing Merger):** Builds the same neighborhoods from the bottom up, one merge at a time, always picking the merge that keeps each group as tight (low-variance) as possible.

#### What it means when they AGREE:
When two completely different mathematical methods — one drawing circles, one merging by variance — put the exact same household into the same group, it means that customer group is a **real, hard, distinct island in the data**, not an artifact of either method's particular assumptions.

#### What it means if they DISAGREE:
Disagreement means the household sits on a **fuzzy boundary** between two groups — different algorithms, with different rules for handling borderline cases, will draw the line in different places. Disagreement tells us where the underlying structure blends smoothly rather than having a hard border.

**Real result (NCCS space, $K=4$):** because Ward hierarchical clustering doesn't scale to all 554,437 households (it needs a full pairwise distance structure — O(n²) memory, on the order of a terabyte here), the agreement check was run on a random 5,000-household subsample instead. Result: Adjusted Rand Index = **0.6456** — moderate agreement, consistent with real but somewhat fuzzy boundaries between education/durable-asset combinations.

---

### 3. Does the discovered cluster structure track the existing 5-grade ordinal scheme (`wqnt` / `nccs_grade`), or cut across it? What does this mean for a real household?

#### Does it track or cut across?
It **cuts across**. The real survey-weighted crosstab (full population, all 554,437 households) shows one cluster landing almost entirely in `wqnt`/`nccs_grade` Grade A (12.28% / 15.59% of the population respectively, essentially nothing in D/C/E), while two other clusters spread themselves across the low-to-middle grades in different mixes — not a clean 1-to-1 match to any single grade.

#### What "Cutting Across" Means for a Real Household:
Think of `wqnt` as a **1-dimensional ladder** (Step 1 to Step 5). But real households vary along **2 independent dimensions** — education and durable assets:

1. **The "Book-Smart, Asset-Poor" Household:** High education, few durables. A 1D ladder like `wqnt` grades this household mostly on assets, so it lands lower than its education alone would suggest.
2. **The "Asset-Rich, Less-Educated" Household:** Many durables, low formal education. The same 1D ladder grades this household higher than its education alone would suggest.

Both households can land in the *same* `wqnt` grade despite having almost opposite profiles — which is exactly what "cutting across" means: the discovered clusters are organized around a different, genuinely 2D structure that a single ordinal ladder can't represent.

#### Business & Policy Impact:
A 1D ladder treats both households as generically "middle class." 2D clustering reveals they need entirely different products/services — one values connectivity and services that leverage education, the other values durable-asset-adjacent products and services, even though a single wealth-quintile number would treat them as interchangeable.

---

## Part 2: AFS Customer RFM Clustering (Synthetic Transaction Data)

Clustering here uses **only** the 3 RFM features (`recency_norm`, `frequency_norm`, `monetary_norm`) — no education/durable data is mixed in. AFS customers and NCCS households are two separate populations analyzed with two separate feature spaces; nothing about them is merged.

### 4. Why wasn't $K$ hardcoded to 7 to match AFS's own rule-based segment count?

#### The Analogy of the Rulebook vs. Actual Habits
AFS's commercial spreadsheet uses a fixed rulebook with **7 pre-made buckets** (Champion, Loyal Customer, Potential Loyalist, Recent Customer, At Risk, Hibernating, Lost) — a top-down managerial convenience, not a discovery.

#### Why Not Hardcode $K=7$?
Hardcoding $K=7$ would silently assume that real customer buying habits naturally fall into exactly those 7 spreadsheet boxes.

#### What Diagnostic Testing Actually Found:
Testing $K \in [2, 10]$ with Elbow and Silhouette diagnostics gave an **unambiguous** answer this time (unlike the NCCS side): silhouette peaks clearly at **$K=3$** (0.6001) — well above every other $K$ tested, including $K=2$ (0.5325) and $K=4$ (0.5123) — and the inertia curve shows its steepest drop over the same $K=2 \to 3$ step. Both diagnostics agree, so $K=3$ is picked directly from the data with no need to override either metric.

---

### 5. Same K-means vs. Ward agreement question, applied to the R/F/M feature space (Recency, Frequency, Monetary).

At $K=3$, K-Means and Ward hierarchical clustering agree **perfectly** — Adjusted Rand Index = **1.0000**. Every single customer gets assigned to the same cluster by both methods, regardless of which merge rule or distance-minimization approach is used.

#### What Perfect Agreement Means:
This is the strongest possible evidence that the 3 clusters are real structure in the RFM space, not an artifact of one algorithm's particular assumptions. Two completely different mathematical approaches independently landed on the exact same grouping.

#### The 3 Real Clusters:
* **Cluster 0 (100 customers):** Recency ≈ 208 days, Frequency ≈ 2, Monetary ≈ $343 — dormant/low-engagement. Falls almost entirely into AFS's own *At Risk* and *Hibernating* rule buckets.
* **Cluster 1 (301 customers):** Recency ≈ 62 days, Frequency ≈ 6.7, Monetary ≈ $3,537 — a broad "core" tier. Falls mostly into *Loyal Customer*, with some *Champion* and *Potential Loyalist*.
* **Cluster 2 (99 customers):** Recency ≈ 19 days, Frequency ≈ 18, Monetary ≈ $9,632 — high-value. Falls almost entirely into AFS's *Champion* bucket.

---

### 6. Does the unsupervised structure track AFS's 7 rule-based buckets or cut across them? What does this mean for a real customer?

#### Does it track or cut across?
**Both, in different places.** At the extremes, it tracks: Cluster 0 ≈ dormant/at-risk, Cluster 2 ≈ Champion — clean, close to 1-to-1 matches with AFS's own rule logic. But the middle cuts across: Cluster 1 alone contains customers AFS's rulebook splits into 3 different buckets (*Loyal Customer*, *Champion*, *Potential Loyalist*) — and it blends together 3 of the 5 synthetic generation archetypes (*Growth Aspirant*, *Stable Provider*, *Practical Achiever*), which the RFM feature space alone cannot tell apart.

#### What This Means for a Real Customer:
A customer buying frequent, small amounts and a customer buying rare, large bulk orders can land in the exact same unsupervised cluster if their overall recency/frequency/monetary profile is similar enough — the clustering doesn't see *why* someone spends the way they do, only the RFM footprint. AFS's finer 7-way rule split exists for a real reason (different campaign types need different messaging even within the same behavioral tier), but that finer split is a **business-rule decision**, not something the raw RFM numbers themselves demand — the data only supports 3 genuinely distinct tiers.

**Conclusion:** Rule-based buckets encode business logic and campaign-targeting granularity; unsupervised clustering reveals how many *behaviorally distinct* tiers the raw transaction data actually supports on its own — and for this dataset, that number is 3, not 7.
