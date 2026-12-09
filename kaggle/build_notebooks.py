"""Build the self-contained Kaggle notebooks for part 2 from src/imdb_score.

    python kaggle/build_notebooks.py

1. imdb_data_spark.ipynb   CPU notebook: downloads IMDb's dumps, runs the Spark pipeline,
                           saves films.parquet and people.parquet as notebook output.
2. imdb_text_models.ipynb  GPU notebook: embeddings, fine-tuning, models, LLM test, web export.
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
    code(f"""
# Checks the inputs first, then runs Spark. Everything is also written to pipeline_log.txt (kept in the output).
import glob, subprocess, sys, time
def size(f):
    p = f"/kaggle/tmp/imdb/{{f}}.tsv.gz"
    return os.path.getsize(p) if os.path.exists(p) else 0
missing = [f for f in {IMDB_FILES!r} if size(f) < 1_000_000]
csvs = glob.glob("/kaggle/input/**/*.csv", recursive=True)
print("IMDb files missing or empty:", missing or "none")
print("TMDB csv files found:", csvs or "NONE - attach the dataset alanvourch/tmdb-movies-daily-updates")
assert not missing and csvs, "inputs are missing, see the two lines above"
t0 = time.time()
with open("{WORK}/pipeline_log.txt", "w") as log:
    p = subprocess.Popen([sys.executable, "-m", "imdb_score.bigdata", "--imdb", "/kaggle/tmp/imdb", "--tmdb",
                          "/kaggle/input", "--out", "{WORK}/data"], cwd="{WORK}", text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in p.stdout:
        log.write(line); log.flush()
        if " WARN " not in line and "Stage" not in line:
            print(line, end="", flush=True)
code = p.wait()
print(f"exit code {{code}} after {{(time.time() - t0) / 60:.1f}} min")
assert code == 0, "the Spark pipeline failed: the last lines above (and pipeline_log.txt) show why"
"""),
    code(f"""
import pandas as pd
films = pd.read_parquet("{WORK}/data/films.parquet")
print(films.shape); print(films.dtypes.to_string())
print(films.year.value_counts(bins=[1959, 1980, 2000, 2010, 2015, 2019, 2021, 2025]).sort_index())
films.sample(5, random_state=0).T
"""),
    code(f"!rm -rf {WORK}/src && ls -lh {WORK}/data"),
]

P2 = f"{WORK}/p2"
RUN = f"!cd {WORK} && python -m imdb_score.part2.{{}} --data /kaggle/input --out {P2}"

model_cells = [
    md("""
# IMDb part 2, step 2: text embeddings, fine-tuning, models, LLM test, website export

**Setup (once):**
1. Create a new notebook on Kaggle (**Create > New Notebook**) and import this file with **File > Import Notebook**.
2. **Add Input** (right panel) > **Your Work** > **Notebooks** > select the step 1 notebook (`imdb_data_spark`).
   Its output (`films.parquet`, `people.parquet`) appears under `/kaggle/input`.
3. **Session options**: Accelerator **GPU T4 x1** (or P100), **Internet on**.

**Run:** **Save Version > Save & Run All (Commit)**, then close the tab. It takes about 1.5 to 2 hours.
When it is done, open the version, go to **Output** and download **`part2_results.zip`** (a few MB).

Time split: train on films from 1960-2017, choose settings on 2018-2020, report on 2021-2025.
"""),
    code(f"""
!pip -q install "transformers>=4.51" lightgbm
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["PYTHONPATH"] = "{WORK}/src"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.makedirs("{WORK}/src/imdb_score/part2", exist_ok=True)
!nvidia-smi --query-gpu=name,memory.total --format=csv
!find /kaggle/input -name "*.parquet" -o -name "pipeline_stats.json" | head
"""),
    code(f'%%writefile {WORK}/src/imdb_score/__init__.py\n"""IMDb score prediction."""\n'),
    writefile("data.py"),
    *[writefile(f"part2/{n}") for n in ("__init__.py", "data.py", "embed.py", "finetune.py", "models.py", "llm.py",
                                         "export.py", "plots.py")],
    md("## 1. Sentence embeddings of the plot text (bge-small, bge-large, Qwen3-Embedding-0.6B)"),
    code(RUN.format("embed")),
    md("## 2. Fine-tune ModernBERT-base to predict the rating from the text"),
    code(RUN.format("finetune")),
    md("## 3. All models, the blend and the learning curve"),
    code(RUN.format("models")),
    md("## 4. LLM memorisation test (Qwen2.5-3B-Instruct): films it could have seen vs films from after its release"),
    code(RUN.format("llm")),
    md("## 5. Website model and lookup files"),
    code(RUN.format("export")),
    md("## 6. Figures and the result zip"),
    code(f"!cd {WORK} && python -m imdb_score.part2.plots --out {P2}"),
    code(f"""
import json, zipfile, pathlib
p2 = pathlib.Path("{P2}")
with zipfile.ZipFile("{WORK}/part2_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in p2.rglob("*"):
        if f.is_file() and f.suffix != ".npy":
            z.write(f, f.relative_to(p2))
for k, v in json.loads((p2 / "metrics.json").read_text()).items():
    print(f"{{k:60s}} test RMSE {{v['test']['rmse']:.3f}}  R2 {{v['test']['r2']:.3f}}")
!ls -lh {WORK}/part2_results.zip
"""),
]

if __name__ == "__main__":
    save(data_cells, "imdb_data_spark.ipynb")
    save(model_cells, "imdb_text_models.ipynb")
