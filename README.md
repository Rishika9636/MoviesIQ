# MovieIQ: Predictive Analytics on Film Success

MovieIQ analyses 2,000 movies and predicts whether a film will be commercially successful. A movie counts as **successful when its revenue is greater than its budget**.

**Live app:** <paste your .streamlit.app link here>

## What the project does

- Cleans and prepares the movie data and creates the `success` label
- Explores the data with charts (budget vs revenue, genre trends, correlation heatmap)
- Runs statistical tests (t-tests and a chi-square test)
- Trains a Random Forest classifier and evaluates it
- Presents everything in an interactive Streamlit dashboard with filters and a prediction form

## Dataset

`movies.csv` has 2,000 rows and 7 columns: `budget`, `revenue`, `popularity`, `runtime`, `vote_average`, `title` and `genres`.

## Key findings

- **80.7%** of the movies in the data are successful, so the classes are imbalanced.
- Budget and revenue are strongly correlated (0.76).
- Genre, runtime and vote average show no significant link to success. Popularity is significant but the effect is small (p = 0.040).
- The Random Forest reaches 80.7% accuracy, which is no better than always predicting "success" (80.8%). It rarely detects failed movies.

## Dashboard features

- Sidebar filters for genre and minimum vote average
- EDA charts and statistical test results that update with the filters
- Model performance, confusion matrix and feature importance
- A form to enter a movie's details and get a success / not-success prediction

## Tech stack

Python, pandas, NumPy, SciPy, scikit-learn, Seaborn, Matplotlib, Streamlit

## Run it locally

```bash
pip install -r requirements.txt
streamlit run MovieIQ.py
```

Then open http://localhost:8501 in your browser.

## Repository files

| File | Purpose |
|---|---|
| `MovieIQ.py` | Streamlit dashboard |
| `movies.csv` | Dataset |
| `requirements.txt` | Python libraries needed to run the app |

## Limitations

The dataset appears synthetic, and the available features carry little predictive signal, so the model should be treated as a demonstration, not a tool for real investment decisions. Better results would need real, pre-release data such as cast, director, studio, release date and marketing spend.
