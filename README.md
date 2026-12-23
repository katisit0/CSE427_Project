# Box Office Revenue Prediction

Estimating how much a movie earns from its budget, genre, cast, director and release date, using about 25,000 movies and six regression models.

Built by **Kawser Latif Kabbo** and **Sarjil Hasan** for CSE427 (Machine Learning) at BRAC University.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/katisit0/CSE427_Project/blob/main/project.ipynb)

![R² of the six models](docs/model_comparison.png)

## Results

Scores on 4,996 movies the models never saw. Revenue is predicted on a log scale, so RMSE and MAE are in log units.

| Model | R² | RMSE | MAE |
|---|---|---|---|
| **XGBoost** | **0.799** | **1.931** | **1.269** |
| Random Forest | 0.786 | 1.992 | 1.332 |
| Neural Network | 0.778 | 2.031 | 1.345 |
| Ridge Regression | 0.769 | 2.067 | 1.417 |
| Linear Regression | 0.754 | 2.137 | 1.494 |
| Decision Tree | 0.738 | 2.206 | 1.507 |

In plain terms, half of XGBoost's estimates are within a factor of 2.3 of the real revenue.

### How far can that score be trusted?

About 10% of the movies in the source data have an impossible revenue, such as $1 or $23, because someone typed a placeholder or left out the zeros. Votes and popularity also only exist after a movie is out. We removed these one at a time:

| XGBoost setup (each row adds to the one above) | R² | RMSE | Typical error |
|---|---|---|---|
| Main result | 0.799 | 1.931 | ×2.3 |
| Only movies with a revenue of $1,000 or more | 0.742 | 1.532 | ×2.1 |
| Only information known before release | 0.700 | 1.651 | ×2.4 |
| Train on movies up to 2018, predict 2019 to 2024 | 0.652 | 1.931 | ×3.3 |

Removing the impossible revenues cuts the error by a fifth. R² still drops, because it measures the error against how spread out the revenues are, and those entries spread them out. Overall, the model is good at estimating revenue from a movie's public record, and weaker as a real forecast.

## How it works

1. **Data:** movies released up to the end of 2024 with a known revenue. Revenue is log-transformed because a few blockbusters earn far more than everything else.
2. **Features (184):** budget (also compared with other budgets of its time), release date, runtime, genres, languages, countries, votes and ratings, plus a track record for the director, cast, writers, producers, companies, keywords and film series: how much their other movies earned.
3. **No leakage from the target:** the data is split before encoding, and track records are computed out-of-fold, so a movie's own revenue never ends up in its features.
4. **Models:** linear and ridge regression, decision tree, random forest, XGBoost and a neural network. Their settings were chosen with cross-validation on the training movies only, and all are scored on the same test movies.

## Run it

Open it in Colab with the badge above, or run it locally with Python 3.11 or newer:

```bash
git clone https://github.com/katisit0/CSE427_Project.git
cd CSE427_Project
pip install -r requirements.txt
jupyter notebook project.ipynb
```

The data is included, and the whole notebook runs in about four minutes on a laptop.

## Files

| File | What it is |
|---|---|
| `project.ipynb` | The full analysis with its outputs |
| `data/movies.csv.gz` | The 24,976 movies used (6.6 MB) |
| `data/prepare_data.py` | Recreates that file from the Kaggle download |
| `report.pdf` | The original course report |

The report describes the first version of the project, which used an older copy of the dataset and simpler features, so its numbers differ (XGBoost R² 0.794). In its results table, the neural network's MAE and MSE are swapped.

## Data source

[The Ultimate 1Million Movies Dataset (TMDB + IMDb)](https://www.kaggle.com/datasets/alanvourch/tmdb-movies-daily-updates) by Alan Vourc'h, Apache 2.0 license. The copy here was downloaded in December 2026 and reduced to the rows and columns this project uses.
