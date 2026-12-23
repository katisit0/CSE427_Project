# Box Office Revenue Prediction

Estimating how much a movie earns from its budget, genre, cast, director and release date, using about 25,000 movies and six regression models.

Built by **Kawser Latif Kabbo** and **Sarjil Hasan** for CSE427 (Machine Learning) at BRAC University.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/katisit0/CSE427_Project/blob/main/project.ipynb)

![R² of the six models](docs/model_comparison.png)

## Results

Scores on 4,996 movies the models never saw. Revenue is predicted on a log scale, so RMSE and MAE are in log units.

| Model | R² | RMSE | MAE |
|---|---|---|---|
| **XGBoost** | **0.785** | **1.995** | **1.318** |
| Random Forest | 0.770 | 2.064 | 1.379 |
| Neural Network | 0.751 | 2.148 | 1.476 |
| Ridge Regression | 0.733 | 2.225 | 1.576 |
| Linear Regression | 0.733 | 2.226 | 1.576 |
| Decision Tree | 0.618 | 2.661 | 1.799 |

In plain terms, half of XGBoost's estimates are within a factor of 2.4 of the real revenue.

### How far can that score be trusted?

The main result uses vote counts and popularity, which only exist after a movie is out, and some revenue entries in the source data are clearly wrong. We removed these advantages one at a time:

| XGBoost setup (each row adds to the one above) | R² | Typical error |
|---|---|---|
| Main result | 0.785 | ×2.4 |
| Only movies with a revenue of $1,000 or more | 0.725 | ×2.2 |
| Only information known before release | 0.665 | ×2.6 |
| Train on movies up to 2018, predict 2019 to 2024 | 0.619 | ×3.4 |

So the model is good at estimating revenue from a movie's public record, and weaker as a real forecast.

## How it works

1. **Data:** movies released up to the end of 2024 with a known revenue. Revenue is log-transformed because a few blockbusters earn far more than everything else.
2. **Features (37):** genres, runtime, budget, release date and season, language and country, popularity and vote count, plus how much other movies by the same director, cast and production companies earned.
3. **No leakage from the target:** the data is split before encoding, and the revenue averages for directors, cast and companies are computed out-of-fold, so a movie's own revenue never ends up in its features.
4. **Models:** linear and ridge regression, decision tree, random forest, XGBoost and a neural network, all scored on the same test set.

## Run it

Open it in Colab with the badge above, or run it locally with Python 3.11 or newer:

```bash
git clone https://github.com/katisit0/CSE427_Project.git
cd CSE427_Project
pip install -r requirements.txt
jupyter notebook project.ipynb
```

The data is included, and the whole notebook runs in about two minutes on a laptop.

## Files

| File | What it is |
|---|---|
| `project.ipynb` | The full analysis with its outputs |
| `data/movies.csv.gz` | The 24,976 movies used (2.3 MB) |
| `data/prepare_data.py` | Recreates that file from the Kaggle download |
| `report.pdf` | The original course report |

The report describes the first version of the project, which used an older copy of the dataset, so its numbers differ slightly (XGBoost R² 0.794). In its results table, the neural network's MAE and MSE are swapped.

## Data source

[The Ultimate 1Million Movies Dataset (TMDB + IMDb)](https://www.kaggle.com/datasets/alanvourch/tmdb-movies-daily-updates) by Alan Vourc'h, Apache 2.0 license. The copy here was downloaded in December 2026 and reduced to the rows and columns this project uses.
