# IMDb Score Prediction: What Can Be Known Before Release?

Predicting a film's IMDb rating from its metadata. The project revisits a 2024 model that looked reasonable until it became clear that most of its skill came from `num_voted_users`, a count that only exists after the audience has seen and rated the film. This version separates pre-release from post-release information, rebuilds the model with leakage-safe target encodings and embedding-based retrieval, and tests whether a local LLM can do better.

> **Status:** code complete; the full GPU run (Colab) is pending. Results and figures will be added here.

**Tech:** Python, pandas, scikit-learn, XGBoost, LightGBM, CatBoost, BERT, Word2Vec, bge-small sentence embeddings, Qwen2.5-1.5B-Instruct, Colab GPU

---

## Data

[IMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/carolzhangdc/imdb-5000-movie-dataset): 5,043 films scraped from IMDb in 2016 with director, three leading actors, genres, plot keywords, budget, runtime, Facebook likes and audience counts. After removing 124 repeated titles and the rows with missing core fields (the same filter as in 2024), 4,634 films remain: 3,707 for training and 927 for a fixed hold-out test set, stratified by score.

The data is not included in this repository; download `movie_metadata.csv` from Kaggle into `data/`.

## The problem with the 2024 model

The columns fall into three groups by when they become known:

| Group | Columns | Known before release? |
|---|---|---|
| Metadata | year, runtime, budget, language, country, content rating, genres, plot keywords, director, actors | yes |
| People popularity | Facebook likes of the director and cast (scraped 2016) | roughly, as a proxy for star power |
| Audience response | number of votes, user and critic reviews, gross, film page likes | no |

`num_voted_users` has the strongest correlation with the score of all numeric columns (Spearman 0.39). A well-rated film attracts more voters, so the count partly *reflects* the score instead of predicting it. A model that relies on it cannot be used for the realistic question: how good will an unreleased film be?

## Method

**2024 pipeline, reproduced.** BERT [CLS] vectors of plot keywords, title and genres, Word2Vec vectors of director and actor names, one-hot country and content rating, standardised numeric columns, XGBoost with 72 trees and depth 10. Run with and without `num_voted_users`.

**Rebuilt model.** LightGBM and CatBoost averaged, with feature groups added one at a time:

- **Metadata:** runtime, log budget, year, format, language, country, content rating, genre indicators.
- **People:** smoothed mean score of each director's and actor's other films (actors pooled over the three billing slots), and how many films each has. Fitted out of fold, so a film never sees its own score.
- **Content and retrieval:** a [bge-small](https://huggingface.co/BAAI/bge-small-en-v1.5) embedding of genres and plot keywords (16 principal components), plus the ratings of the 20 most similar training films, found by cosine similarity. This is the retrieval part of retrieval-augmented generation, used here as features.
- **Facebook likes** of the director and cast.
- **Audience response:** votes, reviews, gross, votes per year since release.

All rebuilt models are evaluated with 5-fold cross-validation on the training split and once on the hold-out test split.

**Local LLM.** Qwen2.5-1.5B-Instruct (no API) is asked for the rating of every test film in three ways:

| Prompt | Content | What it measures |
|---|---|---|
| named | title, year, director, stars | mostly recall: the model may have seen the rating during pre-training |
| anonymous | year, country, language, runtime, content rating, budget, genres, plot keywords | prediction from description only |
| retrieval-augmented | the anonymous prompt plus the five most similar training films and their ratings | whether retrieved examples help the LLM |

Comparing the error across films grouped by vote count shows memorisation: if the named prompt is far better on the most-voted films, the model is remembering rather than predicting.

## Run it

**On Colab (recommended):** open [`colab/imdb_colab.ipynb`](colab/imdb_colab.ipynb) in Colab, choose a T4 GPU, *Run all*, upload `movie_metadata.csv` when asked. It downloads `imdb_results.zip` with metrics, predictions and figures.

**Locally** (the XGBoost baseline and the LLM need a GPU to run in reasonable time):

```bash
pip install -r requirements.txt && pip install -e .
python -m imdb_score.train   # baselines and rebuilt models
python -m imdb_score.llm     # LLM predictions on the test set
python -m imdb_score.plots   # figures into docs/figures
```

## Project structure

```
src/imdb_score/
  data.py        loading, de-duplication, split, metrics
  embeddings.py  BERT [CLS] and bge-small embeddings, cached
  baseline.py    the 2024 pipeline
  features.py    feature groups, out-of-fold people encoding, retrieval features
  train.py       all experiments, CV and hold-out evaluation
  llm.py         local LLM: named, anonymous and retrieval-augmented prompts
  plots.py       README figures
colab/           self-contained Colab notebook and its generator
```

## Author

**Büşra Şahin**. Original project August to October 2024; stopped in October 2024 after finding that the model depended on `num_voted_users`. Rebuilt in December 2026.

## Acknowledgements

Thanks to Ruşen Birben for supervising the original project.
