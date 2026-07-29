# Nepal Consumer Classification

Adapting India's MRSI NCCS household classification scheme to Nepal, honestly, using a real household socio-economic survey.

## The three acts

- **Act 1 — Target Leakage Analysis** ([`notebooks/act1_honest_wealth_inference.ipynb`](notebooks/act1_honest_wealth_inference.ipynb)): proves and quantifies target leakage in a naive NCCS-style relabeling of the survey's own wealth-quintile target, using a properly survey-weighted, ordinal-aware evaluation across three models of increasing feature scope.
- **Act 2 — NCCS Grid Adaptation** ([`notebooks/act2_nccs_grid_comparison.ipynb`](notebooks/act2_nccs_grid_comparison.ipynb)): builds an independently-constructed NCCS-style grade (education + durable-asset composite, survey-weighted quantile banding) for Nepal, instead of transplanting India's 2011 version, and compares it honestly against the census wealth index as two different measurement schemes rather than a prediction task.
- **Act 3 — Unsupervised Customer Segmentation** ([`notebooks/act3_customer_segmentation.ipynb`](notebooks/act3_customer_segmentation.ipynb)): runs two separate, independent unsupervised clustering analyses (K-means and Ward hierarchical, $K \in [2, 10]$ selected via unguided elbow/silhouette diagnostics):
  1. *NCCS Household Clustering:* Clusters on 2 features (`education_norm`, `durable_norm`) and cross-tabs survey-weighted clusters against `wqnt` and `nccs_grade`.
  2. *AFS Customer RFM Clustering:* Clusters 500 synthetic customers on 3 min-max normalized features (`recency_norm`, `frequency_norm`, `monetary_norm`), reimplements AFS's real 7-segment rule-based logic, and cross-tabs discovered clusters against the 7 rule buckets and latent generation archetypes.

## Key findings

**Act 1 — the leakage, quantified.** Against a weighted majority-class baseline of 20.98%: a minimal honest model (education + occupation only) scores 35.96%; adding housing-infrastructure features lifts it to a fully honest **62.39%**; adding the same durable-asset flags that construct the wealth-quintile target itself inflates that to **88.27%**. The honest structural signal and the leakage are roughly equal in magnitude — about half of that headline 88% is the model predicting the target from its own inputs.

**Act 2 — comparison, not prediction.** The independently-constructed NCCS grade agrees with the census wealth quintile exactly 44.84% of the time, within one adjacent grade 84.40% of the time, and scores a weighted linear Cohen's kappa of **0.5384** — moderate-to-substantial agreement, corrected for chance. The two schemes diverge in specific, describable ways: **asset-poor professionals** (~4.75% of the population — high education, few durables, where NCCS grades them higher than the census index does) and **asset-rich, less-educated households** (~10.85% — many durables, low education, where the census index grades them higher than NCCS does).

**Act 3 — unsupervised discovery, two different pictures.** In Analysis 1 (NCCS space), $K=4$ is used, but the diagnostics don't show a clean peak in the tested range — silhouette keeps rising through $K=10$ (0.4399 at $K=4$ vs. 0.5563 at $K=10$), so this choice is provisional pending a wider sweep. The K-means/Ward agreement check (run on a random 5,000-household subsample, since Ward hierarchical clustering doesn't scale to the full 554K households without a connectivity constraint) is moderate ($\text{ARI}=0.6456$), and the resulting clusters cut across the 5-grade `wqnt`/`nccs_grade` scheme rather than tracking it 1-to-1. In Analysis 2 (AFS RFM space), the diagnostics are unambiguous: silhouette peaks at $K=3$ (0.6001), clearly above every other $K$ tested, and K-means and Ward hierarchical clustering agree perfectly ($\text{ARI}=1.0000$). The 3 discovered clusters cleanly separate AFS's two rule-based extremes (a dormant/at-risk tier and a Champion tier) but collapse the *middle* of its 7-segment scheme — and 3 of its 5 synthetic generation archetypes — into one undifferentiated "core" cluster, showing that AFS's finer 7-way split reflects business-rule granularity rather than a structural break the raw RFM data itself exhibits.

## Outputs

Sanitized, aggregate-only figures (no row-level or household-identifiable data) generated from a fresh run of the pipeline against the real survey: [`outputs/`](outputs/). Regenerate with `python -m src.generate_outputs` (same env vars as above).

## Data

This repository uses a household socio-economic survey with education, occupation, durable-asset, and geography variables at the individual and household level. **No data is included in this repo and none can be redistributed** — see [`DATA.md`](DATA.md) for the licensing constraint. The pipeline is written against a generic schema and is portable to any similarly-structured household survey.

## Run it yourself

```bash
pip install -r requirements.txt
```

Point the pipeline at your own survey extract, either by setting environment variables:

```bash
export NCCS_INDV_DATA_PATH=/path/to/your/Individual.dta
export NCCS_HH_DATA_PATH=/path/to/your/Household.dta
python -m src.pipeline
```

or by opening the notebooks in `notebooks/`, which import the same functions from `src/pipeline.py`.

## Why this exists

This project sits at the crossover between an MBA marketing-research background and applied data science: the questions (how do you honestly measure household wealth, what does a classification scheme silently assume, what does it get wrong and for whom) are marketing-research questions, answered here with a properly weighted, reproducible quantitative pipeline instead of an off-the-shelf accuracy number.
