# AI Story Plot Generator + Genre Classifier

## Project Overview
FAST NUCES Karachi - AI/ML Course Project (Spring 2026)

**Task 1:** A* Search on a narrative event graph to generate coherent story plots (with visualization)
**Task 2:** Text classification of movie plot summaries into genres (Wikipedia Movie Plots dataset)

## Folder Structure
```
huzaifaaiproj/
├── proposal/              # Proposal PDF + LaTeX source
├── task1_search/
│   ├── src/               # A* algorithm, event graph builder, main runner
│   ├── data/              # Event graph JSON definitions
│   └── visualizations/    # Saved graph/path images
├── task2_ml/
│   ├── src/               # Preprocessing, training, evaluation scripts
│   ├── data/              # Wikipedia Movie Plots CSV (download from Kaggle)
│   ├── models/            # Saved trained models (.pkl)
│   └── notebooks/         # Jupyter notebooks for EDA and experiments
├── docs/                  # Final report and presentation
├── requirements.txt       # Python dependencies
└── CLAUDE.md              # This file
```

## Task 1 Details (A* Story Generator)
- Event graph: ~40-50 nodes representing story beats
- Edges: weighted by narrative coherence cost
- Heuristic: remaining required story beats + semantic distance to goal
- Visualization: NetworkX + Matplotlib (animated search process)
- Key files: `task1_search/src/astar.py`, `task1_search/src/event_graph.py`, `task1_search/src/visualize.py`

## Task 2 Details (Genre Classifier)
- Dataset: Wikipedia Movie Plots (~35K entries) from Kaggle
- Features: TF-IDF vectors of plot text
- Models: Logistic Regression, Naive Bayes, Random Forest
- Target accuracy: 70-80%
- Key files: `task2_ml/src/preprocess.py`, `task2_ml/src/train.py`, `task2_ml/src/evaluate.py`

## Tech Stack
- Python 3.10+
- NetworkX, Matplotlib, Seaborn (visualization)
- Scikit-learn, Pandas, NumPy (ML)
- NLTK (text preprocessing)
- Jupyter Notebook (experimentation)

## Commands
```bash
# Install dependencies
pip install -r requirements.txt

# Run Task 1 - Story Generator
python task1_search/src/main.py

# Run Task 2 - Genre Classifier
python task2_ml/src/train.py
```
