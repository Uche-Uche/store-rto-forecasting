# Store-Level Retail Turnover Forecasting

Portfolio-ready solution for a Yandex retail forecasting competition. The project predicts March 2025 retail turnover (`RTO`) for 18,657 Pyaterochka stores using monthly store history, operational signals, and static location attributes.

The final public leaderboard score was **90.55**. The repository contains the reproducible Python pipeline, final notebook, generated submission files, and supporting research notes.

## Project Highlights

- Built a full forecasting pipeline for panel time series data with one row per store-month.
- Combined calendar baselines, year-over-year growth, March-specific momentum models, residual correction, and a conservative transition-shape model.
- Used CatBoost and scikit-learn's histogram gradient boosting to handle mixed numeric and categorical features.
- Preserved the global forecast level with geometric alignment while allowing model layers to improve store-level ranking.
- Produced a deterministic final submission with 18,657 predictions in the required `new_id,rto` format.

## Business Problem

The task was to estimate next-month revenue for a large retail chain. Each store had:

- Monthly historical turnover from January 2023 through February 2025.
- Monthly operational metrics such as promo items per check, items per check, cancellations, and working hours.
- Static store context such as opening category, trade area, city, region, population, household count, traffic, nearby infrastructure, competitors, registers, and alcohol license flag.

The output is a March 2025 forecast for every store.

## Metric

The competition used MAPE converted to points:

```text
points = 100 * ((100 - min(MAPE, 100)) / 100) ** 2
```

The selected final candidate was:

```text
candidate_public9055_transition_shape_blend_w30.csv -> public score 90.55
```

`test.csv` is an identical copy of the selected final candidate.

## Modeling Approach

The solution is intentionally conservative because public feedback showed that broad scale changes hurt the score. The final forecast keeps a trusted global level and applies small, ranking-oriented corrections.

1. **Calendar and ratio baseline**
   - Estimates March turnover from February using historical February-to-March ratios.
   - Blends seasonal calendar behavior, a generic month-to-month ratio model, and recent year-over-year growth.

2. **March momentum ensemble**
   - Builds March-specific features from recent sales, February/January ratios, year-over-year movement, dynamic operational signals, and static store attributes.
   - Trains CatBoost and histogram gradient boosting models on log March-over-February ratios.
   - Blends the model forecast into the baseline using geometric mean preservation.

3. **Residual feature correction**
   - Simulates the old-style forecast for March 2024.
   - Learns the log residual between actual March 2024 turnover and the simulated prediction.
   - Applies only a small correction (`alpha = 0.05`) to avoid overfitting public leaderboard noise.

4. **Transition-shape model**
   - Trains CatBoost across all historical month-to-month transitions.
   - Predicts March 2025 transition shape from lagged sales, recent trends, dynamic features, calendar features, and store context.
   - Blends this model at weight `0.30`, then realigns scale to the residual anchor.

## Repository Contents

```text
.
├── solution.py
├── final_submission_reproducible.ipynb
├── train_2.csv
├── candidate_public9055_transition_shape_blend_w30.csv
├── test.csv
├── SOTA Research Papers for Store-Level Time Series Forecasting.pdf
├── Time Series Forecasting Research Report gemini.docx
├── yandex_contest_94540_llm_instructions.txt
├── requirements.txt
└── README.md
```

Important files:

- `solution.py`: main reproducible pipeline.
- `final_submission_reproducible.ipynb`: notebook version of the final submission workflow.
- `train_2.csv`: competition training data used by the script.
- `candidate_public9055_transition_shape_blend_w30.csv`: selected final submission.
- `test.csv`: identical copy of the selected submission in the required contest filename.

## Reproduce The Final Submission

Create and activate a Python environment, then install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Run the pipeline:

```bash
python solution.py
```

Expected output:

```text
Wrote candidate_public9055_transition_shape_blend_w30.csv
Copied to test.csv
Rows: 18657
```

The script reads `train_2.csv` from the project root and writes both final CSV files to the project root.

For a quick smoke test on a small subset of stores:

```bash
python solution.py --fast --output-path smoke_submission.csv --no-test-copy
```

The full default run trains several CatBoost models and can take a while on CPU-only machines. The smoke-test command is intended for reviewers who want to verify the code path quickly without regenerating the official full-size submission.

## Feature Engineering

The strongest signals came from a mixture of temporal, operational, and store-context features:

- Lagged monthly turnover and log turnover.
- February-to-January and year-over-year ratios.
- Recent log-sales slope, range, and volatility.
- Promo, basket-size, cancellation, and working-hour dynamics.
- Population, household density, pedestrian and car traffic.
- Nearby grocery and Pyaterochka competition.
- Group-level priors by opening category, area category, city, and region.

## Validation And Experiment Notes

Several more aggressive ideas underperformed on the public leaderboard, including broad rolling residual corrections and global scaling changes. The final solution therefore favors calibrated ensembling and scale preservation over large model replacement.

Rejected public probes included:

```text
rolling residual rank correction      -> 90.37
inverse rolling residual correction   -> 90.30
stronger March residual alpha         -> 90.51
+1.4% global scale                    -> 90.01
-0.5% global scale                    -> 90.46
```

The main lesson was that the public slice was highly sensitive to global level. The best-performing approach made small store-level ranking corrections while preserving the trusted forecast scale.

## Skills Demonstrated

- Retail demand forecasting and panel time series modeling.
- Feature engineering for seasonal, operational, and geographic signals.
- Robust ensembling with CatBoost and scikit-learn.
- Leaderboard feedback analysis and overfitting control.
- Reproducible ML packaging with a script and notebook artifact.

## Notes For Reviewers

This repository is structured as a competition portfolio project. The raw training file may be excluded from a public GitHub version if the competition data license requires it; the pipeline remains reproducible once `train_2.csv` is placed in the project root.
