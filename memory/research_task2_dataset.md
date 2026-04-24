---
name: Wikipedia Movie Plots Dataset Details
description: Verified dataset details for Task 2 genre classification - columns, size, preprocessing needs, accuracy benchmarks
type: reference
---

**Dataset:** Wikipedia Movie Plots (Kaggle - jrobischon/wikipedia-movie-plots)
- 34,886 rows, ~31.4 MB, CC BY-SA 4.0
- Columns: Release Year, Title, Origin/Ethnicity, Director, Cast, Genre, Wiki Page, Plot
- 2,265 unique genre values → must consolidate to top 8-10

**Real benchmark results (from Prashant-Tiwari26/Using-movie-plot-for-genre-classification-):**
- Logistic Regression + BERT: 68% (best)
- Logistic Regression + TF-IDF: ~58-62%
- LightGBM + BERT: 66.9%
- Class imbalance issue: Horror=1167, Mystery=310

**Key preprocessing:** Genre consolidation, label encoding, TF-IDF (max_features=10000), class_weight='balanced'

**Sources:**
- https://www.kaggle.com/datasets/jrobischon/wikipedia-movie-plots
- https://github.com/Prashant-Tiwari26/Using-movie-plot-for-genre-classification-
- https://www.kaggle.com/code/aminejallouli/genre-classification-based-on-wiki-movies-plots
