# NarrativeNavigator

Course project code for an **AI story plot generator** (graph search) plus a **movie-genre classifier** trained on Wikipedia plot summaries.

Remote: [HuzaifaAbdulRehman/NarrativeNavigator](https://github.com/HuzaifaAbdulRehman/NarrativeNavigator)

## What’s inside

- **Task 1 — A\* narrative search (`task1_search/`)**
  - Builds a narrative event graph and runs A\* to connect a start beat to an end beat.
  - Saves visualizations under `task1_search/visualizations/` (ignored by git).

- **Task 2 — Genre classification (`task2_ml/`)**
  - Trains several sklearn models on TF‑IDF features of plot text.
  - Saves the best model under `task2_ml/models/` (ignored by git).
  - Generates evaluation charts under `task2_ml/visualizations/` (ignored by git).

## Setup

1. Install Python **3.10+** (recommended). This repo may work on newer Python versions, but course dependencies are simplest on 3.10–3.12.
2. Create a venv (optional but recommended) and install requirements:

```bash
pip install -r requirements.txt
```

## Dataset (Task 2)

Download the Kaggle dataset and place the CSV here:

- `task2_ml/data/wiki_movie_plots.csv`

Dataset page: [Wikipedia Movie Plots (Kaggle)](https://www.kaggle.com/datasets/jrobischon/wikipedia-movie-plots)

## Run

Task 1:

```bash
python task1_search/src/main.py
```

Task 2 training + evaluation:

```bash
python task2_ml/src/train.py
python task2_ml/src/evaluate.py
```

Optional EDA notebook:

```bash
jupyter notebook task2_ml/notebooks/eda.ipynb
```

## Notes

- Large generated artifacts (CSV/plots/models) are **gitignored** by default to keep pushes small; keep them locally when you run the project.
