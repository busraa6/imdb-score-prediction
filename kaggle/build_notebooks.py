"""Build the self-contained Kaggle notebooks for part 2 from src/imdb_score.

    python kaggle/build_notebooks.py

1. imdb_data_spark.ipynb   CPU notebook: downloads IMDb's dumps, runs the Spark pipeline,
                           saves films.parquet and people.parquet as notebook output.
2. imdb_text_models.ipynb  GPU notebook: embeddings, fine-tuning, models, web export (added later).
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "imdb_score"
WORK = "/kaggle/working"
IMDB_FILES = ["title.basics", "title.ratings", "title.crew", "title.principals", "name.basics"]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


def writefile(name: str) -> dict:
    return code(f"%%writefile {WORK}/src/imdb_score/{name}\n" + (SRC / name).read_text(encoding="utf-8"))


def save(cells: list, name: str) -> None:
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    (ROOT / "kaggle" / name).write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", name)


data_cells = [
    md("""
# IMDb part 2, step 1: Spark data pipeline

**Setup (once):**
1. Open the dataset page `alanvourch/tmdb-movies-daily-updates` on Kaggle and click **Code > New Notebook**
   (the dataset is then attached automatically). Import this notebook with **File > Import Notebook**.
2. Right panel, **Session options**: Accelerator **None** (CPU is enough), **Internet on**.

**Run:** **Save Version > Save & Run All (Commit)**, then close the tab. It takes about 30 to 40 minutes.
Only a committed version keeps its output files. The output (`data/films.parquet`, `data/people.parquet`,
`data/pipeline_stats.json`) is used as the input of step 2.
"""),
    code(f"""
!pip -q install "pyspark==3.5.*"
!java -version 2>&1 | head -1 || true
import shutil, subprocess, os
if shutil.which("java") is None:
    subprocess.run("apt-get -qq update && apt-get -qq install -y openjdk-17-jre-headless > /dev/null", shell=True, check=True)
!java -version 2>&1 | head -1
os.makedirs("{WORK}/src/imdb_score", exist_ok=True)
os.environ["PYTHONPATH"] = "{WORK}/src"
!nproc; free -g | head -2
"""),
    code(f'%%writefile {WORK}/src/imdb_score/__init__.py\n"""IMDb score prediction."""\n'),
    writefile("bigdata.py"),
    md("## Download IMDb's official dumps (about 1.4 GB, into a scratch folder that is not saved)"),
    code("!mkdir -p /kaggle/tmp/imdb && cd /kaggle/tmp/imdb && for f in " + " ".join(IMDB_FILES)
         + "; do wget -q https://datasets.imdbws.com/$f.tsv.gz; done; ls -lh /kaggle/tmp/imdb"),
    md("## Run the Spark pipeline"),
    code(f"!cd {WORK} && python -m imdb_score.bigdata --imdb /kaggle/tmp/imdb --tmdb /kaggle/input --out {WORK}/data"),
    code(f"""
import pandas as pd
films = pd.read_parquet("{WORK}/data/films.parquet")
print(films.shape); print(films.dtypes.to_string())
print(films.year.value_counts(bins=[1959, 1980, 2000, 2010, 2015, 2019, 2021, 2025]).sort_index())
films.sample(5, random_state=0).T
"""),
    code(f"!rm -rf {WORK}/src && ls -lh {WORK}/data"),
]

if __name__ == "__main__":
    save(data_cells, "imdb_data_spark.ipynb")
