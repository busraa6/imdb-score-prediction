# IMDb Score Prediction: What Can Be Known Before Release?

Predicting a film's IMDb rating from its metadata. The project revisits a 2024 model that looked reasonable until it became clear that most of its skill came from `num_voted_users`, a count that only exists after the audience has seen and rated the film. This version separates pre-release from post-release information, rebuilds the model with leakage-safe target encodings and embedding-based retrieval, and tests whether a local LLM can do better.

**Result:** without any information from after release, the rebuilt model reaches **test RMSE 0.805 (R² 0.48)**: as accurate as the 2024 model that relied on the vote count (0.796, R² 0.49), and far better than the 2024 pipeline restricted to the same pre-release information (0.946, R² 0.29). With the audience-response columns it reaches RMSE 0.642 (R² 0.67). A small local LLM cannot predict ratings from a description, and when the film is named it partly recalls them.

![RMSE of every experiment](docs/figures/ablation.png)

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

`num_voted_users` has the strongest correlation with the score of all numeric columns (Spearman 0.43), and the two review counts follow it. A well-rated film attracts more voters, so the count partly *reflects* the score instead of predicting it. A model that relies on it cannot be used for the realistic question: how good will an unreleased film be?

## Method

**2024 pipeline, reproduced.** BERT [CLS] vectors of plot keywords, title and genres, Word2Vec vectors of director and actor names, one-hot country and content rating, standardised numeric columns, XGBoost with 72 trees and depth 10. Run with and without `num_voted_users`.

**Rebuilt model.** LightGBM and CatBoost averaged, with feature groups added one at a time:

- **Metadata:** runtime, log budget, year, format, language, country, content rating, genre indicators.
- **People:** smoothed mean score of each director's and actor's other films (actors pooled over the three billing slots), and how many films each has. Fitted out of fold, so a film never sees its own score.
- **Content and retrieval:** a [bge-small](https://huggingface.co/BAAI/bge-small-en-v1.5) embedding of genres and plot keywords (16 principal components), plus the ratings of the 20 most similar training films, found by cosine similarity. This is the retrieval part of retrieval-augmented generation, used here as features.
- **Facebook likes** of the director and cast.
- **Audience response:** votes, reviews, gross, votes per year since release.

All rebuilt models are evaluated with 5-fold cross-validation on the training split and once on the hold-out test split. The 2024 pipeline is evaluated on the hold-out split only (its XGBoost is slow and memory-hungry; on the GPU it uses 128 histogram bins instead of 256 to fit in memory).

**Local LLM.** Qwen2.5-1.5B-Instruct (no API) is asked for the rating of every test film in three ways:

| Prompt | Content | What it measures |
|---|---|---|
| named | title, year, director, stars | mostly recall: the model may have seen the rating during pre-training |
| anonymous | year, country, language, runtime, content rating, budget, genres, plot keywords | prediction from description only |
| retrieval-augmented | the anonymous prompt plus the five most similar training films and their ratings | whether retrieved examples help the LLM |

Comparing how well each prompt ranks the films within groups of similar popularity separates recall from prediction: if the named prompt ranks the most-voted films much better than the least-voted ones, while the anonymous prompt does not, the model is remembering rather than predicting.

## Results

Hold-out test set, 927 films. RMSE and MAE are in IMDb score points; the last two columns are the share of films predicted within 0.5 and 1.0 points.

| Model | Uses post-release data | Test RMSE | MAE | R² | Within ±0.5 | Within ±1.0 |
|---|---|---|---|---|---|---|
| Predict the training mean | no | 1.120 | 0.859 | 0.00 | 37% | 67% |
| 2024 pipeline | **yes** | 0.796 | 0.570 | 0.49 | 56% | 84% |
| 2024 pipeline without `num_voted_users` | partly | 0.943 | 0.709 | 0.29 | 47% | 76% |
| 2024 pipeline, pre-release columns only | no | 0.946 | 0.711 | 0.29 | 47% | 75% |
| Rebuilt: metadata | no | 0.861 | 0.644 | 0.41 | 49% | 81% |
| + people | no | 0.806 | 0.604 | 0.48 | 53% | 83% |
| + content embedding and retrieval | no | 0.812 | 0.602 | 0.47 | 52% | 82% |
| **+ Facebook likes (pre-release model)** | no | **0.805** | 0.598 | **0.48** | 53% | 83% |
| + audience response (full model) | **yes** | **0.642** | 0.455 | **0.67** | 69% | 91% |

5-fold CV RMSE of the rebuilt models on the training split: 0.886, 0.840, 0.843, 0.834, 0.659, in the same order.

- **The 2024 finding is confirmed.** Removing `num_voted_users` from the 2024 pipeline raises the RMSE from 0.796 to 0.943 and drops R² from 0.49 to 0.29.
- **Simple, well-encoded features beat the 2024 embeddings.** Metadata alone (0.861) already beats the 2024 pipeline with the same information (0.946). Its 3 x 768 BERT vectors of short keyword lists and its Word2Vec vectors of names (each name occurs in only a few films, so the vectors carry little meaning) add about 2,700 noisy columns to 3,700 training films.
- **Who made the film matters most.** The out-of-fold director and actor encodings give the largest pre-release gain (0.861 to 0.806); the director's track record is the single most important feature, followed by runtime, release year and budget.
- **Content embeddings and retrieval add nothing on top.** The scores of the 20 most similar films are still among the most used features, but what similar films score is already captured by the genres and the people encodings, so the RMSE does not improve (0.806 to 0.812, within the CV noise).
- **Audience response is worth 0.16 RMSE**, but only after release. The full model (R² 0.67) answers a different question: how good a film is, once people have voted on it.

![Feature importance of the pre-release model](docs/figures/importance.png)

![Predicted vs actual](docs/figures/predicted_vs_actual.png)

Both models compress the extremes: films rated below 4 are predicted around 5 to 6, because few such films exist and the features cannot tell a failure in advance.

### Local LLM

| Prompt | RMSE | Spearman with true score | Mean prediction |
|---|---|---|---|
| Named film | 1.559 | 0.35 | 7.56 |
| Anonymous | 1.486 | -0.02 | 7.25 |
| Anonymous + 5 retrieved films | 1.212 | 0.25 | 6.50 |
| Pre-release GBM (for reference) | 0.805 | 0.72 | 6.42 |

(true mean score: 6.42)

- **From a description alone, the 1.5B model has no skill** (rank correlation about zero) and answers around 7.5 for most films; it is worse than predicting the mean.
- **Naming the film helps only for well-known films.** The named prompt's rank correlation rises from 0.18 for the least-voted fifth of films to 0.45 for the most-voted fifth, while the anonymous prompt stays at zero for every group. The model recalls something about famous films; it does not predict. Larger models remember more, which is exactly why an LLM asked about a named film is not a valid predictor: it has seen the answer during pre-training, and it knows nothing about a film that is not yet released.
- **Retrieval fixes the bias but not the skill gap.** Given five similar films with their ratings, the LLM's answers move to the right level (mean 6.50) and the RMSE falls from 1.49 to 1.21, but its ranking (0.25) stays far below the gradient-boosting model (0.72).

![LLM rank correlation by film popularity](docs/figures/llm_by_popularity.png)

## Limitations

- The data is a 2016 scrape of about 5,000 mostly American films; scores have drifted since then.
- Facebook likes were collected in 2016, after most films were released, so the "pre-release" model is slightly optimistic for that group (it changes the RMSE by only 0.007).
- One fixed train/test split; the CV numbers show the spread to expect (CV RMSE is about 0.03 higher than test for the pre-release model).
- The LLM is small (1.5B parameters) so that it runs free on a Colab T4; a larger model would recall more ratings of named films, which would make the named result look better for the wrong reason.

## Run it

**On Colab (recommended):** open [`colab/imdb_colab.ipynb`](colab/imdb_colab.ipynb) in Colab, choose a T4 GPU, *Run all*, upload `movie_metadata.csv` when asked. It downloads `imdb_results.zip` with metrics, predictions and figures. The run behind the results above is kept with its outputs in [`colab/imdb_colab_executed.ipynb`](colab/imdb_colab_executed.ipynb), and its metrics and predictions are in [`results/`](results/).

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
colab/           self-contained Colab notebook, its generator, and the executed run
results/         metrics, test predictions, LLM answers, feature importance
docs/figures/    figures used in this README
```

## Author

**Büşra Şahin**. Original project August to October 2024; stopped in October 2024 after finding that the model depended on `num_voted_users`. Rebuilt in December 2026.

## Acknowledgements

Thanks to Ruşen Birben for supervising the original project.
