"""Recreate movies.csv.gz from the Kaggle dataset.

1. Download TMDB_all_movies.csv (about 800 MB) from
   https://www.kaggle.com/datasets/alanvourch/tmdb-movies-daily-updates
2. Run: python data/prepare_data.py path/to/TMDB_all_movies.csv

The Kaggle file is refreshed daily, so a new copy gives slightly different numbers.
"""
import sys
from pathlib import Path

import pandas as pd

COLUMNS = [
    "title", "release_date", "revenue", "budget", "runtime", "original_language", "spoken_languages", "genres",
    "keywords", "certification_us", "production_companies", "production_countries",
    "cast", "director", "writers", "producers", "music_composer", "director_of_photography",
    "popularity", "vote_count", "vote_average", "imdb_rating", "imdb_votes",
]


def main(source):
    parts = []
    for chunk in pd.read_csv(source, usecols=COLUMNS, chunksize=50_000):  # the full file needs too much memory
        usable = chunk[(chunk["revenue"] > 0) & (chunk["release_date"] <= "2024-12-31")]
        parts.append(usable[COLUMNS])

    movies = pd.concat(parts).sort_values(["release_date", "title"], kind="stable")
    movies = movies.drop_duplicates(["title", "release_date"])
    movies["cast"] = movies["cast"].str.split(", ").str[:15].str.join(", ")  # keeps the file small
    target = Path(__file__).with_name("movies.csv.gz")
    movies.to_csv(target, index=False)
    print(f"Saved {len(movies):,} movies to {target}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
