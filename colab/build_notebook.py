"""Build a self-contained Colab notebook from src/imdb_score.

The 2024 XGBoost baseline and the LLM are too heavy for a laptop CPU, so the full run is done on a
Colab GPU. Every module is written into the notebook as a %%writefile cell. Run after code changes:

    python colab/build_notebook.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "imdb_score"
MODULES = ["__init__.py", "data.py", "embeddings.py", "baseline.py", "features.py", "train.py", "llm.py", "plots.py"]
WORK = "/content/imdb-score-prediction"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


cells = [
    md("""
# IMDb score prediction: full run on a Colab GPU

1. **Runtime > Change runtime type > T4 GPU.**
2. **Runtime > Run all.** The upload cell asks for `movie_metadata.csv`.
3. At the end `imdb_results.zip` downloads automatically (about 15 to 20 minutes in total).
"""),
    code(f"""
!pip -q install catboost gensim
import os, torch
print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")
os.makedirs("{WORK}/src/imdb_score", exist_ok=True)
os.makedirs("{WORK}/data", exist_ok=True)
os.chdir("{WORK}")
os.environ["PYTHONPATH"] = "{WORK}/src"
"""),
]
for name in MODULES:
    cells.append(code(f"%%writefile {WORK}/src/imdb_score/{name}\n" + (SRC / name).read_text(encoding="utf-8")))

cells += [
    md("## Data\nUpload `movie_metadata.csv` (IMDB 5000 Movie Dataset)."),
    code(f"""
import shutil
from google.colab import files
if not os.path.exists("{WORK}/data/movie_metadata.csv"):
    up = files.upload()
    shutil.move(next(iter(up)), "{WORK}/data/movie_metadata.csv")
print(os.path.getsize("{WORK}/data/movie_metadata.csv"), "bytes")
"""),
    md("## 1. 2024 baseline and rebuilt model"),
    code("!python -W ignore -m imdb_score.train"),
    md("## 2. Local LLM (Qwen2.5-1.5B-Instruct): named, anonymous, retrieval-augmented"),
    code("!python -W ignore -m imdb_score.llm"),
    md("## 3. Figures"),
    code("!python -W ignore -m imdb_score.plots"),
    code(f"""
from IPython.display import Image, display
import glob
for f in sorted(glob.glob("{WORK}/docs/figures/*.png")):
    print(f); display(Image(f, width=700))
"""),
    md("## 4. Download the results"),
    code(f"""
!cd {WORK} && rm -f imdb_results.zip && zip -qr imdb_results.zip results docs && ls -lh imdb_results.zip
files.download("{WORK}/imdb_results.zip")
"""),
]

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "colab" / "imdb_colab.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"wrote {out}")
