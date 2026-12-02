# Predicting March Madness Upsets

**Course:** I 310D | **Team:** Ivan Gutierrez, Nathan Zhang, Jeremy Thomas, Vijay Nakirikanti

> **Question:** Are regular-season team statistics enough to predict NCAA men's tournament upsets?
>
> **Short answer:** They can flag risky games better than chance, but they do **not** improve on the seed gap alone, and they cannot tell which risky games will actually flip.

## Summary

An **upset** is a game won by the team with the numerically higher (worse) seed. Same-seed games are excluded. We built a leakage-free table of **744 tournament games (2013-2025, 12 seasons)**, of which **29.2% (217) were upsets**, and trained logistic regression models to flag upsets. Always picking the favorite is right 70.8% of the time but never catches an upset.

We tested only on **future seasons**: models were trained on earlier seasons and scored on later ones.

| Walk-forward test (2018-2025): 434 games, 129 upsets | Accuracy | Precision | Recall (upsets caught) | F1 | AUC |
|---|---|---|---|---|---|
| Always pick favorite | 0.703 | n/a | 0.000 | n/a | 0.500 |
| Seed difference only | 0.618 | 0.411 | 0.659 | 0.506 | 0.655 |
| Seed difference + team stats | 0.599 | 0.390 | 0.620 | 0.479 | 0.645 |

| Single split: train 2013-2022, test 2023-2025 (185 games, 49 upsets) | Accuracy | Precision | Recall (upsets caught) | F1 | AUC |
|---|---|---|---|---|---|
| Always pick favorite | 0.735 | n/a | 0.000 | n/a | 0.500 |
| Seed difference only | 0.611 | 0.376 | 0.714 | 0.493 | 0.673 |
| Seed difference + team stats | 0.605 | 0.375 | 0.735 | 0.497 | 0.687 |

Both models use balanced class weights, which make missed upsets count more during training. This trades accuracy and precision for recall, so their accuracy is below the baseline's.

![Model comparison](figures/fig05_model_comparison.png)

## Key findings

- **The models find real but modest signal.** The seeds-only model caught 85 of 129 upsets and the seeds + stats model caught 80, versus about 61 expected from flagging the same share of games at random. To do that they flag nearly half of all games, and about 6 in 10 flagged games are not upsets.
- **Team stats did not clearly improve on seed difference.** Walk-forward AUC was 0.645 with stats vs. 0.655 without; the stats helped in 3 of 7 test seasons (average AUC difference -0.015). On the 2023-2025 split they were slightly ahead (0.687 vs. 0.673). Both differences are within noise for samples this small.
- **The seed gap drives the model.** Its coefficient is negative and stable across every fit: the bigger the gap, the lower the upset chance.
- **Some coefficients are unreliable.** `d_AvgMargin` and `d_OffEff` trade weight from fit to fit (correlated at 0.70), and `d_WinPct` is negative in all seven fits, opposite of what we expected. We have no tested explanation.
- **Errors depend on seed range.** The models show the most signal for underdogs seeded 9-12. Among long shots seeded 13-16, seeds only caught 0 of 18 upsets and seeds + stats caught 5 (which could be chance).
- **No clear bias against mid-major conferences beyond seed,** but samples are small. All 130 underdogs seeded 13-16 came from non-power conferences, so conference and seed cannot be separated there.
- **The biggest upsets are not predictable from season stats.** UMBC over Virginia (2018), St. Peter's over Kentucky (2022), and Fairleigh Dickinson over Purdue (2023) received some of the lowest scores of any upset.

## Data

| Source | Use | Link |
|---|---|---|
| Kaggle: March Machine Learning Mania 2026 (men's files) | Tournament results, seeds, regular-season box scores, conferences, team names | https://www.kaggle.com/competitions/march-machine-learning-mania-2026/data |
| Andrew Sundberg's College Basketball Dataset | **Evaluated and rejected** (leakage) | https://www.kaggle.com/datasets/andrewsundberg/college-basketball-dataset |

**Why Sundberg's data was dropped.** Comparing his games-played column with Kaggle's regular-season game counts, teams that missed the tournament differed by about 0.5 games, while the gap grew with each tournament game played (about 4.75 for teams that played six). His season totals therefore include tournament games, which would leak the outcome. See `notebooks/01_data_prep.ipynb`.

![Sundberg leakage check](figures/fig03_sundberg_leakage_check.png)

**Coverage.** The labeled seasons are 2013-2019 and 2021-2025. 2020 had no tournament. 2021 has 66 games because one game was a no contest. 2026 has seeds and regular-season data, but no tournament results in the Kaggle files, so it is not labeled.

**The data files are not included in this repository.** Kaggle's competition rules govern redistribution, so please download the files from the links above (accept the competition rules first).

## Method

1. **Label.** Upset = the team with the higher seed number wins. Each game is described as favorite vs. underdog (not winner vs. loser, which would reveal the answer).
2. **Features (no leakage).** Every statistic is computed from regular-season games through Selection Sunday (day 132) only. Each game's inputs are the underdog's value minus the favorite's:

   | Feature | Meaning | Better when |
   |---|---|---|
   | `SeedDiff` | underdog seed - favorite seed | n/a |
   | `d_WinPct` | win percentage | higher |
   | `d_AvgMargin` | average scoring margin | higher |
   | `d_OffEff` / `d_DefEff` | points scored / allowed per 100 possessions | higher / **lower** |
   | `d_eFG` | effective field goal percentage | higher |
   | `d_TOV` / `d_ORB` | turnover rate / offensive rebound rate | **lower** / higher |

3. **Models.** Logistic regression in a scikit-learn pipeline (`StandardScaler` + `LogisticRegression(class_weight="balanced")`), so scaling is learned only from training data. Compared against always picking the favorite and a seed-difference-only model.
4. **Evaluation.** Time-based testing only: a single split (train 2013-2022, test 2023-2025) and a walk-forward test (for each season from 2018 on, train on all earlier seasons). Metrics: accuracy, precision, recall (upsets caught), F1, AUC, and confusion matrices.

![Walk-forward design](figures/fig04_walkforward_design.png)

## Repository structure

```
README.md
requirements.txt
notebooks/
    01_data_prep.ipynb               # data coverage, upset label, Sundberg leakage test
    02_features.ipynb                # team stats, matchup features, EDA
    03_models.ipynb                  # baseline, logistic regression, walk-forward test
    04_error_analysis.ipynb          # errors by conference, seed group, example games
    05_feature_interpretation.ipynb  # coefficients and their stability
figures/                             # charts used in the report and slides
```

Run the notebooks in order; each saves a file the next one loads (`matchups_labeled.csv`, `matchup_features.csv`, `walkforward_predictions.csv`).

## How to run

The notebooks were written for **Google Colab** with files stored in Google Drive.

1. Download the Kaggle files (links above) and place them in a Drive folder, for example:
   ```
   March Madness ML Project/data/data_kaggle/    # Kaggle men's files (M*.csv, Conferences.csv)
   March Madness ML Project/data/data_sundberg/  # Sundberg CSVs (only needed for the 01 appendix)
   March Madness ML Project/data/data_processed/ # created by the notebooks
   ```
2. Open a notebook in Colab and run the setup cells. If your Drive folder has a different name or location, edit `PROJECT_DIR` at the top.
3. Run the notebooks in order (01 to 05).

To run locally, install the packages in `requirements.txt` and replace the Drive mount with local paths.

## Limitations

- **Small sample:** 129 upsets across the seven walk-forward test seasons, and only 11 to 21 per season, so differences of a few games are within noise.
- **Stats are not adjusted for strength of schedule,** so a team that dominated a weak conference can look better than it is.
- **Correlated features** make individual coefficients unreliable; they should be read as a group.
- **The 0.5 cutoff was not tuned,** and balanced weights push all scores upward, so scores are rankings, not calibrated probabilities.
- Only logistic regression was tested. Tree-based models, a tuned cutoff, and opponent-adjusted statistics are future work.

## Figures

All charts are in [`figures/`](figures/): upset rate by season and matchup, the leakage check, the walk-forward design, model comparison, confusion matrices, per-season AUC, coefficient stability, and errors by seed group.

## AI assistance disclosure

This project was developed with Claude (Anthropic's AI assistant) as a step-by-step walkthrough. Claude provided the plan, most of the code, and the explanations; the team ran the code, checked the outputs, and wrote up the results. The numbers in this README come from the team's own notebook outputs.

## Links

- Report: [add link]
- Slides: [add link]
