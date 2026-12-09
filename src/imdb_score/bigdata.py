"""Part 2 data pipeline (PySpark): IMDb's official dumps + TMDB plot descriptions.

Sources
  IMDb non-commercial datasets (https://developer.imdb.com/non-commercial-datasets/):
    title.basics, title.ratings, title.crew, title.principals (~95 M rows), name.basics
  TMDB movies on Kaggle (alanvourch/tmdb-movies-daily-updates, Apache 2.0):
    plot overview, tagline, keywords, budget, language, certification, joined on the IMDb id

What it builds
  films.parquet   one row per film with >= MIN_VOTES IMDb votes: metadata, text, and the track record
                  of its director(s), writer(s) and top-billed cast computed ONLY from films released in
                  earlier years (so nothing from the film itself or later films leaks in)
  people.parquet  every director / writer / actor's record over all their rated films, used by the
                  website to look up a new film's people

    python -m imdb_score.bigdata --imdb /kaggle/tmp/imdb --tmdb /kaggle/input --out /kaggle/working/data
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

MIN_VOTES = 1000          # target films: enough votes for a stable rating
CAREER_MIN_VOTES = 20     # films that count towards a person's record
YEARS = (1960, 2025)
TOP_CAST = 4
NULL = r"\N"
LOCAL_MASTER = "local[*]"

# Candidate TMDB column names (the file's schema is detected at run time).
TMDB_COLUMNS = {
    "imdb_id": ["imdb_id", "imdbid", "imdb"],
    "overview": ["overview", "plot", "description"],
    "tagline": ["tagline"],
    "keywords": ["keywords", "keyword"],
    "budget": ["budget"],
    "original_language": ["original_language", "language"],
    "production_countries": ["production_countries", "countries", "country"],
    "certification": ["certification_us", "us_certification", "certification", "mpaa", "content_rating"],
}


def spark_session(memory: str, tmp: Path) -> SparkSession:
    return (SparkSession.builder.appName("imdb-careers").master(LOCAL_MASTER)
            .config("spark.driver.memory", memory)
            .config("spark.local.dir", str(tmp / "spark-local"))
            .config("spark.sql.shuffle.partitions", "32")
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.sql.execution.arrow.pyspark.enabled", "true")
            .getOrCreate())


def read_tsv(spark: SparkSession, path: Path) -> DataFrame:
    return spark.read.csv(str(path), sep="\t", header=True, nullValue=NULL, quote="")


def films_table(spark: SparkSession, imdb: Path) -> DataFrame:
    basics = (read_tsv(spark, imdb / "title.basics.tsv.gz")
              .where((F.col("titleType") == "movie") & (F.col("isAdult") == "0"))
              .select("tconst", "primaryTitle", F.col("startYear").cast("int").alias("year"),
                      F.col("runtimeMinutes").cast("int").alias("runtime"), "genres")
              .where(F.col("year").isNotNull()))
    ratings = read_tsv(spark, imdb / "title.ratings.tsv.gz").select(
        "tconst", F.col("averageRating").cast("double").alias("rating"),
        F.col("numVotes").cast("int").alias("votes"))
    return basics.join(ratings, "tconst", "left")


def credits_table(spark: SparkSession, imdb: Path, movies: DataFrame) -> DataFrame:
    """(tconst, nconst, role) with role in director / writer / cast (top-billed actors), feature films only.

    title.principals has ~95 M rows, mostly TV episodes; they are dropped first (semi-join with the
    movie ids) so that the window and the shuffles only see film credits.
    """
    crew = read_tsv(spark, imdb / "title.crew.tsv.gz").join(movies, "tconst", "left_semi")
    directors = crew.select("tconst", F.explode(F.split("directors", ",")).alias("nconst"), F.lit("director").alias("role"))
    writers = crew.select("tconst", F.explode(F.split("writers", ",")).alias("nconst"), F.lit("writer").alias("role"))
    cast = (read_tsv(spark, imdb / "title.principals.tsv.gz")
            .where(F.col("category").isin("actor", "actress", "self")
                   & (F.col("ordering").cast("int") <= TOP_CAST + 2))
            .join(movies, "tconst", "left_semi")
            .withColumn("rank", F.row_number().over(Window.partitionBy("tconst").orderBy(F.col("ordering").cast("int"))))
            .where(F.col("rank") <= TOP_CAST)
            .select("tconst", "nconst", F.lit("cast").alias("role")))
    return directors.unionByName(writers).unionByName(cast).where(F.col("nconst").isNotNull()).dropDuplicates()


def careers(credits: DataFrame, films: DataFrame) -> DataFrame:
    """For every (film, person, role): the person's record in that role over films from EARLIER years."""
    rated = films.where(F.col("votes") >= CAREER_MIN_VOTES).select("tconst", "year", "rating", "votes")
    x = credits.join(films.select("tconst", "year"), "tconst").join(
        rated.select("tconst", "rating", F.log1p("votes").alias("log_votes")), "tconst", "left")
    w = (Window.partitionBy("nconst", "role").orderBy("year")
         .rangeBetween(Window.unboundedPreceding, -1))  # strictly earlier years
    return x.select(
        "tconst", "nconst", "role", "year",
        F.count("rating").over(w).alias("prior_n"),
        F.avg("rating").over(w).alias("prior_mean"),
        F.max("rating").over(w).alias("prior_max"),
        F.avg("log_votes").over(w).alias("prior_log_votes"),
        F.count("tconst").over(w).alias("prior_credits"),  # all earlier credits, rated or not
    )


def per_film_features(career: DataFrame) -> DataFrame:
    out = None
    for role in ("director", "writer", "cast"):
        agg = (career.where(F.col("role") == role).groupBy("tconst").agg(
            F.count("nconst").alias(f"{role}_count"),
            F.avg("prior_mean").alias(f"{role}_prior_mean"),
            F.max("prior_mean").alias(f"{role}_prior_best_mean"),
            F.max("prior_max").alias(f"{role}_prior_max"),
            F.sum("prior_n").alias(f"{role}_prior_n"),
            F.max("prior_n").alias(f"{role}_prior_n_max"),
            F.avg("prior_log_votes").alias(f"{role}_prior_log_votes"),
            F.max("prior_credits").alias(f"{role}_prior_credits_max"),
        ))
        out = agg if out is None else out.join(agg, "tconst", "full")
    return out


def people_table(credits: DataFrame, films: DataFrame, names: DataFrame) -> DataFrame:
    rated = films.where(F.col("votes") >= CAREER_MIN_VOTES)
    agg = (credits.join(rated.select("tconst", "rating", "votes", "year"), "tconst")
           .groupBy("nconst", "role").agg(F.count("tconst").alias("n_films"), F.avg("rating").alias("mean_rating"),
                                          F.max("rating").alias("max_rating"),
                                          F.avg(F.log1p("votes")).alias("mean_log_votes"),
                                          F.max("votes").alias("max_votes"), F.max("year").alias("last_year")))
    return agg.where(F.col("n_films") >= 2).join(names, "nconst", "left")


def tmdb_table(spark: SparkSession, tmdb_root: Path) -> tuple[DataFrame, dict]:
    csv = next(p for p in sorted(Path(tmdb_root).rglob("*.csv")) if "movie" in p.name.lower())
    raw = spark.read.csv(str(csv), header=True, multiLine=True, quote='"', escape='"')
    lower = {c.lower(): c for c in raw.columns}
    found = {}
    for key, options in TMDB_COLUMNS.items():
        for o in options:
            if o in lower:
                found[key] = lower[o]
                break
    if "imdb_id" not in found or "overview" not in found:
        raise ValueError(f"TMDB file {csv.name} lacks an IMDb id or overview column: {raw.columns}")
    df = raw.select([F.col(src).alias(dst) for dst, src in found.items()])
    df = df.where(F.col("imdb_id").rlike(r"^tt\d+$")).dropDuplicates(["imdb_id"])
    return df.withColumnRenamed("imdb_id", "tconst"), {"file": csv.name, "columns": raw.columns, "used": found}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imdb", default="/kaggle/tmp/imdb")
    ap.add_argument("--tmdb", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working/data")
    ap.add_argument("--memory", default="8g")
    ap.add_argument("--tmp", default="/kaggle/tmp/stage", help="scratch folder for intermediate parquet files")
    ap.add_argument("--stage-in-memory", action="store_true",
                    help="cache instead of writing parquet (local tests on Windows, where Spark needs winutils to write)")
    args = ap.parse_args()
    out, tmp, imdb = Path(args.out), Path(args.tmp), Path(args.imdb)
    out.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{(time.time() - t0) / 60:5.1f} min] {msg}", flush=True)

    def stage(df: DataFrame, name: str) -> DataFrame:
        """Write to parquet and read back: keeps each step's memory use small and shows progress."""
        if args.stage_in_memory:
            back = df.cache()
        else:
            df.write.mode("overwrite").parquet(str(tmp / name))
            back = spark.read.parquet(str(tmp / name))
        log(f"{name}: {back.count():,} rows")
        return back

    spark = spark_session(args.memory, tmp)
    spark.sparkContext.setLogLevel("ERROR")

    films = stage(films_table(spark, imdb), "films")
    credits = stage(credits_table(spark, imdb, films.select("tconst")), "credits")
    feats = stage(per_film_features(careers(credits, films)), "career_features")
    tmdb, tmdb_info = tmdb_table(spark, Path(args.tmdb))
    print("TMDB file:", tmdb_info, flush=True)
    target_ids = films.where((F.col("votes") >= MIN_VOTES) & F.col("year").between(*YEARS)).select("tconst")
    tmdb = stage(tmdb.join(target_ids, "tconst", "left_semi"), "tmdb")

    target = (films.join(target_ids, "tconst", "left_semi")
              .join(tmdb, "tconst", "left").join(feats, "tconst", "left"))
    films_pd = target.toPandas()
    films_pd = films_pd[films_pd["overview"].fillna("").str.len() >= 20].reset_index(drop=True)
    films_pd.to_parquet(out / "films.parquet", index=False)
    log(f"films.parquet: {len(films_pd):,} films with a plot description")

    names = read_tsv(spark, imdb / "name.basics.tsv.gz").select("nconst", "primaryName")
    people_pd = stage(people_table(credits, films, names), "people").toPandas()
    people_pd.to_parquet(out / "people.parquet", index=False)
    log(f"people.parquet: {len(people_pd):,} people")

    stats = {
        "imdb_movies": films.count(), "imdb_movies_with_rating": films.where(F.col("rating").isNotNull()).count(),
        "credits_rows": credits.count(), "target_films_with_overview": len(films_pd), "people_rows": len(people_pd),
        "tmdb": tmdb_info, "min_votes": MIN_VOTES, "career_min_votes": CAREER_MIN_VOTES, "years": YEARS,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (out / "pipeline_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))
    spark.stop()


if __name__ == "__main__":
    main()
