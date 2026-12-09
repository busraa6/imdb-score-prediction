# IMDb Score Prediction: What Can Be Known Before Release?

Predicting a film's IMDb rating before the film is released. The project has two parts:

- **Part 1** revisits a 2024 model on the 5,000-film Kaggle dataset. That model looked reasonable until it became clear that most of its skill came from `num_voted_users`, a count that only exists after the audience has seen and rated the film. Part 1 separates pre-release from post-release information and rebuilds the model without the leak.
- **Part 2** scales the question up to 44,440 films from 1960 to 2025. A PySpark pipeline builds the films and the career record of every director, writer and actor from the full IMDb dumps, and TMDB adds the plot descriptions. It compares five text models, tests whether a local LLM predicts ratings or remembers them, and ships the model as a website that runs in the browser.

**Results:**
- Part 1: without any post-release information, the rebuilt model reaches **test RMSE 0.805 (R² 0.48)**, as accurate as the 2024 model that relied on the vote count (0.796).
- Part 2: on films released 2021 to 2025, after the training period, the best model reaches **RMSE 0.867 (R² 0.47)**, compared with 1.199 for predicting the average. The track record of the people who made the film is worth more than the plot. A text model alone stops near RMSE 1.01, whether it is TF-IDF or a fine-tuned transformer.

**Website:** [Opening Night](https://busraa6.github.io/imdb-score-prediction/) estimates the rating of a film you describe. It takes a plot, genres and names; the embedding model and the network run in your browser.

![Test RMSE of the Part 2 models](docs/figures/part2_models.png)

**Tech:**
- Data: Python, PySpark, pandas.
- Models: scikit-learn, LightGBM, XGBoost, CatBoost, PyTorch.
- Text: Hugging Face Transformers (ModernBERT fine-tuning; bge and Qwen3 embeddings), Qwen2.5 Instruct LLMs.
- Website: transformers.js.
- Compute: Kaggle and Colab GPUs.

---

## Part 1: the 5,000-film dataset and the vote-count leak

![RMSE of every Part 1 experiment](docs/figures/ablation.png)

### Data

[IMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/carolzhangdc/imdb-5000-movie-dataset): 5,043 films scraped from IMDb in 2016 with director, three leading actors, genres, plot keywords, budget, runtime, Facebook likes and audience counts. After removing 124 repeated titles and the rows with missing core fields (the same filter as in 2024), 4,634 films remain: 3,707 for training and 927 for a fixed hold-out test set, stratified by score.

The data is not included in this repository; download `movie_metadata.csv` from Kaggle into `data/`.

### The problem with the 2024 model

The columns fall into three groups by when they become known:

| Group | Columns | Known before release? |
|---|---|---|
| Metadata | year, runtime, budget, language, country, content rating, genres, plot keywords, director, actors | yes |
| People popularity | Facebook likes of the director and cast (scraped 2016) | roughly, as a proxy for star power |
| Audience response | number of votes, user and critic reviews, gross, film page likes | no |

`num_voted_users` has the strongest correlation with the score of all numeric columns (Spearman 0.43), and the two review counts follow it. A well-rated film attracts more voters, so the count partly *reflects* the score instead of predicting it. A model that relies on it cannot be used for the realistic question: how good will an unreleased film be?

### Method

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

### Results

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

#### Local LLM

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

### Limitations

- The data is a 2016 scrape of about 5,000 mostly American films; scores have drifted since then.
- Facebook likes were collected in 2016, after most films were released, so the "pre-release" model is slightly optimistic for that group (it changes the RMSE by only 0.007).
- One fixed train/test split; the CV numbers show the spread to expect (CV RMSE is about 0.03 higher than test for the pre-release model).
- The LLM is small (1.5B parameters) so that it runs free on a Colab T4; a larger model would recall more ratings of named films, which would make the named result look better for the wrong reason.

## Part 2: 44,000 films, careers from the full IMDb dumps, and plot text

### Data

| Source | What it gives | Licence |
|---|---|---|
| [IMDb non-commercial datasets](https://developer.imdb.com/non-commercial-datasets/) (`title.basics`, `title.ratings`, `title.crew`, `title.principals`, `name.basics`), downloaded December 2026 | titles, years, runtimes, genres, ratings, vote counts, directors, writers, top-billed cast | personal and non-commercial use |
| [Full TMDB Movies Dataset](https://www.kaggle.com/datasets/alanvourch/tmdb-movies-daily-updates) on Kaggle (`TMDB_all_movies.csv`) | plot overview, tagline, keywords, budget, original language, production countries, US certification | Apache 2.0 |

Neither source is included in this repository. Both notebooks download them.

**Which films are kept:**
- feature films (not series or episodes), not adult;
- released 1960 to 2025;
- at least 1,000 IMDb votes, so the rating is stable;
- a TMDB plot overview of at least 20 characters.

That leaves 44,440 films.

**How they are split:** by release year, so every model is tested on films that came out after everything it was trained on.

| Split | Years | Films |
|---|---|---|
| Train | 1960 to 2017 | 31,965 |
| Validation | 2018 to 2020 | 4,758 |
| Test | 2021 to 2025 | 7,717 (1,335 from 2025) |

**What the models may use:** only facts known before release.
- TMDB popularity, TMDB and IMDb vote counts, revenue: excluded, because they come from the audience.
- The IMDb vote count: used only to choose which films are kept.

### Spark pipeline

[`bigdata.py`](src/imdb_score/bigdata.py) runs PySpark in local mode on a 4-core Kaggle machine. It takes 5.5 minutes.

1. Reads 641,065 IMDb feature films (348,467 of them rated) and their 3.5 million director, writer and cast credits. The cast is the first four billed actors.
2. Drops TV episodes early with semi-joins.
3. Builds a career record for every person in every role.
   - A window over release years with `rangeBetween(unboundedPreceding, -1)` summarises only the films they made in **strictly earlier years**: number of rated films, mean and best rating, votes and number of credits.
   - So a 2023 film sees its director's record up to 2022, never its own rating or a later one.
4. Averages the records over the people on each film, giving per-film features.
5. Joins the result to TMDB by IMDb id.

As a check, *The Dark Knight* (2008) gets a director with 5 earlier rated films and *Oppenheimer* (2023) one with 11, which matches Christopher Nolan's filmography.

### Models

All models are fitted on the training years. Model choice and early stopping use the validation years. Each model is evaluated once on the test years.

**Plot text only.** The text is the genres, the TMDB overview, the tagline and the keywords. Five ways to read it:
- **TF-IDF** of words and word pairs, then ridge regression.
- **Sentence embeddings**, then ridge regression:
  - [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (384 dimensions);
  - [bge-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5) (1,024 dimensions);
  - [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) (1,024 dimensions).
- **Fine-tuned transformer:** [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) trained end to end as a regressor for 3 epochs, keeping the epoch with the best validation RMSE.

**Gradient boosting (LightGBM),** with feature groups added in this order:
- **Metadata:** year, runtime, log budget, genres, original language, production country, US certification.
- **Careers:** the earlier-year records of the director, the writers and the cast, as means, best values and counts. A version of each mean is shrunk toward the global mean when the person has few films.
- **Text and retrieval:**
  - the first 32 principal components of the Qwen3 embedding (the embedding with the best validation score);
  - the ratings of the 5 and 20 most similar training films by cosine similarity, their similarity-weighted mean and spread. For training films, the film itself is excluded.

  This retrieval is the "R" of retrieval-augmented generation, used directly as features.

**Blend.** A non-negative linear combination of the gradient-boosting model and the text models, with weights fitted on the validation years.

### Results

Test set: 7,717 films released 2021 to 2025. RMSE and MAE are in rating points. The last column is the share of films predicted within one point.

| Model | Test RMSE | MAE | R² | Within ±1.0 |
|---|---|---|---|---|
| Predict the training mean | 1.199 | 0.930 | -0.02 | 63% |
| Text: bge-small embedding + ridge | 1.036 | 0.780 | 0.24 | 71% |
| Text: bge-large embedding + ridge | 1.022 | 0.768 | 0.26 | 73% |
| Text: fine-tuned ModernBERT | 1.018 | 0.756 | 0.26 | 73% |
| Text: Qwen3-0.6B embedding + ridge | 1.017 | 0.764 | 0.27 | 72% |
| Text: TF-IDF + ridge | 1.012 | 0.757 | 0.27 | 73% |
| Metadata (LightGBM) | 0.969 | 0.716 | 0.33 | 76% |
| Metadata + careers | 0.913 | 0.672 | 0.41 | 78% |
| Metadata + careers + text + retrieval | 0.887 | 0.650 | 0.44 | 80% |
| **Blend** | **0.867** | **0.636** | **0.47** | **81%** |

The blend weights are 0.81 for the combined LightGBM, 0.17 for ModernBERT, 0.08 for TF-IDF and 0 for the Qwen3 ridge.

- **The plot alone predicts the rating only weakly, and model size does not change that.** All five text models land between RMSE 1.01 and 1.04 (R² about 0.25). A fine-tuned ModernBERT and a 0.6B embedding model are no better than TF-IDF. A plot says what a film is about and which genre it belongs to; it says little about how well the film is made.
- **Who made the film matters more than what it is about.** Metadata and careers reach 0.913 without any text. Careers are the largest feature group in the combined model, with 34% of the split gain.
- **At this scale, text and retrieval do help on top of careers** (0.913 to 0.887). In Part 1, with 3,700 training films, they added nothing. The similarity-weighted rating of the 20 nearest plots is the single most used feature, with 20% of the gain.
- **More data helps the combined model, not the text model.** From 1,600 to 32,000 training films, the combined model improves from 0.919 to 0.887. The text-only model barely moves (1.033 to 1.017).
- **Recent films are harder.** The validation RMSE of the blend is 0.812, the test RMSE 0.867, and on the 2025 films alone the combined model has RMSE 0.97 (0.81 on 2021 and 2022). A likely reason is that ratings of very recent films rest on fewer votes and are still moving.

![Learning curve](docs/figures/part2_learning_curve.png)

![Feature groups of the combined model](docs/figures/part2_importance.png)

### Does a local LLM predict, or remember?

[Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) was released in September 2024.
- Films from 2021 and 2022, and their ratings, can be in its pre-training data.
- Films from 2025 cannot.

It was asked for the rating of 500 random test films from each period, with three prompts:
- **Named:** title, year, genres and plot.
- **Anonymous:** the same without the title.
- **RAG:** the anonymous prompt plus the 8 most similar training plots with their ratings, and the director's earlier record.

If the model remembers ratings, the named prompt should beat the anonymous one for 2021 and 2022, but not for 2025.

| Period | Prompt | Spearman | RMSE |
|---|---|---|---|
| 2021-2022 | LLM, named | 0.41 | 1.141 |
| | LLM, anonymous | 0.35 | 1.184 |
| | LLM + retrieval (RAG) | 0.48 | 1.129 |
| | Trained model (combined LightGBM) | **0.72** | **0.809** |
| 2025 | LLM, named | 0.28 | 1.313 |
| | LLM, anonymous | 0.25 | 1.310 |
| | LLM + retrieval (RAG) | 0.42 | 1.288 |
| | Trained model (combined LightGBM) | **0.63** | **0.967** |

- **Every method is worse on 2025,** including the trained model, which has never seen a rating from either period. So the drop itself is not evidence of memorisation. The useful comparison is named against anonymous within each period.
- **The memorisation signal is small.**
  - Naming the film raises the rank correlation by 0.06 for 2021-2022 and by 0.03 for 2025.
  - It lowers the RMSE by 0.04 for 2021-2022 and not at all for 2025.
  - This fits weak recall of films the model may have seen, but with 500 films per period the gap is close to the noise level.
- **The 3B model has some skill from the description,** unlike the 1.5B model in Part 1. But 66 to 75% of its named and anonymous answers are the same number.
- **Retrieval helps the LLM most.** It spreads the answers (at most 18% share one value) and gives its best ranking. Its RMSE still stays above 1.1, while the trained model reaches 0.81 to 0.97.

![Local LLM against the trained model](docs/figures/part2_llm.png)

### The website

[`docs/`](docs/) is a static page served by GitHub Pages. Nothing you type leaves the browser.

How it works:
- **Embedding:** [transformers.js](https://huggingface.co/docs/transformers.js) loads a quantised bge-small and embeds the genres and plot.
- **Prediction:** a small neural network written in plain JavaScript combines the 384-number embedding with year, runtime, genres and the record of the director, writers and cast. The network has two hidden layers (128 and 32 units, GELU).
- **People lookup:** by name, from a table of 16,306 directors, 23,681 writers and 22,165 actors. Each has at least two rated films and at least one widely seen film (1,000 votes for directors, 2,000 for writers, 5,000 for actors).
- **Similar films:** the page shows the six most similar released films, from 7,046 films with at least 25,000 votes.

How it is checked:
- [`part2/export.py`](src/imdb_score/part2/export.py) trains the network on Kaggle. On the 2021-2025 test films it reaches RMSE 0.907 (R² 0.42). The plot-only estimate shown next to it reaches 1.063.
- The exported model contains three test films with their Python predictions. The page recomputes them on load: the JavaScript port matches to within 0.00004.

### Limitations

- **Selection by votes.** Only films with at least 1,000 IMDb votes are kept. An unreleased film that ends up with very few votes is outside what the model has seen.
- **TMDB text can change after release.** Keywords and taglines are edited after release, so the text is slightly more informed than a real pre-release description would be.
- **Recent ratings move.** Ratings of 2024 and 2025 films are recent snapshots and may still change.
- **People lookup is by name.** The website matches people by name only, so two people with the same name are merged, keeping the one with more votes.
- **Data terms.** IMDb data is licensed for personal and non-commercial use. This is a non-commercial student project, not affiliated with IMDb or TMDB.

## Run it

### Part 1

**On Colab (recommended):** open [`colab/imdb_colab.ipynb`](colab/imdb_colab.ipynb) in Colab, choose a T4 GPU, *Run all*, upload `movie_metadata.csv` when asked. It downloads `imdb_results.zip` with metrics, predictions and figures. The run behind the results above is kept with its outputs in [`colab/imdb_colab_executed.ipynb`](colab/imdb_colab_executed.ipynb), and its metrics and predictions are in [`results/`](results/).

**Locally** (the XGBoost baseline and the LLM need a GPU to run in reasonable time):

```bash
pip install -r requirements.txt && pip install -e .
python -m imdb_score.train   # baselines and rebuilt models
python -m imdb_score.llm     # LLM predictions on the test set
python -m imdb_score.plots   # figures into docs/figures
```

### Part 2

Two Kaggle notebooks, generated by [`kaggle/build_notebooks.py`](kaggle/build_notebooks.py):

1. [`kaggle/imdb_data_spark.ipynb`](kaggle/imdb_data_spark.ipynb)
   - Settings: CPU, internet on, the TMDB dataset attached.
   - It downloads the IMDb dumps and runs the Spark pipeline.
   - Output: `films.parquet` and `people.parquet`.
2. [`kaggle/imdb_text_models.ipynb`](kaggle/imdb_text_models.ipynb)
   - Settings: T4 GPU, internet on, the output of notebook 1 attached.
   - It runs the module steps listed below in order, about 45 minutes in total.
   - Output: `part2_results.zip`.

The same steps from the command line:

```bash
python -m imdb_score.bigdata --imdb <imdb dumps> --tmdb <folder with TMDB_all_movies.csv> --out data/part2
for step in embed finetune models llm export plots; do
  python -m imdb_score.part2.$step --data data/part2 --out out/part2
done
```

The metrics of the run reported above are in [`results/part2/`](results/part2/). `export` writes the website files that go into `docs/model/`.

## Project structure

```
src/imdb_score/
  data.py, embeddings.py, baseline.py, features.py, train.py, llm.py, plots.py
                 Part 1: loading, embeddings, the 2024 pipeline, the rebuild, the LLM test, figures
  bigdata.py     Part 2: Spark pipeline over the IMDb dumps and TMDB
  part2/
    data.py      loading, time split, text formats, tabular features
    embed.py     bge-small, bge-large and Qwen3 embeddings
    finetune.py  ModernBERT regression fine-tuning
    models.py    text models, LightGBM groups, retrieval features, blend, learning curve
    llm.py       local LLM: named, anonymous and RAG prompts on 2021-2022 and 2025 films
    export.py    website model, people lookup, reference films
    plots.py     Part 2 figures
colab/           Part 1 Colab notebook, its generator, and the executed run
kaggle/          Part 2 Kaggle notebooks and their generator
results/         Part 1 metrics and predictions; results/part2/ for Part 2
docs/            the website (index.html, app.js, style.css, model/) and README figures
```

## Author

**Büşra Şahin**.
- Original project: August to October 2024. It stopped in October 2024 after the dependence on `num_voted_users` was found.
- Rebuilt and extended: December 2026. Part 2 and the website are new.

## Acknowledgements

Thanks to Ruşen Birben for supervising the original project.

Data: [IMDb non-commercial datasets](https://developer.imdb.com/non-commercial-datasets/) (information courtesy of IMDb, used with permission for non-commercial use) and the [Full TMDB Movies Dataset](https://www.kaggle.com/datasets/alanvourch/tmdb-movies-daily-updates) (Kaggle user alanvourch). The TMDB data comes from TMDB; this project is not endorsed or certified by TMDB.
