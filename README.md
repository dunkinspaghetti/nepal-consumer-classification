# Nepal Consumer Classification

Adapting India's MRSI NCCS household classification scheme to Nepal, honestly, using a real household socio-economic survey.

## The two acts

- **Act 1 — Target Leakage Analysis** ([`notebooks/act1_honest_wealth_inference.ipynb`](notebooks/act1_honest_wealth_inference.ipynb)): proves and quantifies target leakage in a naive NCCS-style relabeling of the survey's own wealth-quintile target, using a properly survey-weighted, ordinal-aware evaluation across three models of increasing feature scope.
- **Act 2 — NCCS Grid Adaptation** ([`notebooks/act2_nccs_grid_comparison.ipynb`](notebooks/act2_nccs_grid_comparison.ipynb)): builds an independently-constructed NCCS-style grade (education + durable-asset composite, survey-weighted quantile banding) for Nepal, instead of transplanting India's 2011 version, and compares it honestly against the census wealth index as two different measurement schemes rather than a prediction task.

## Key findings

**Act 1 — the leakage, quantified.** Against a weighted majority-class baseline of 20.98%: a minimal honest model (education + occupation only) scores 35.96%; adding housing-infrastructure features lifts it to a fully honest **62.39%**; adding the same durable-asset flags that construct the wealth-quintile target itself inflates that to **88.27%**. The honest structural signal and the leakage are roughly equal in magnitude — about half of that headline 88% is the model predicting the target from its own inputs.

**Act 2 — comparison, not prediction.** The independently-constructed NCCS grade agrees with the census wealth quintile exactly 44.84% of the time, within one adjacent grade 84.40% of the time, and scores a weighted linear Cohen's kappa of **0.5384** — moderate-to-substantial agreement, corrected for chance. The two schemes diverge in specific, describable ways: **asset-poor professionals** (~4.75% of the population — high education, few durables, where NCCS grades them higher than the census index does) and **asset-rich, less-educated households** (~10.85% — many durables, low education, where the census index grades them higher than NCCS does).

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
