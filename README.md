# F1 incident risk: predicting incidents 5-10 s ahead from public telemetry

Weakly supervised, self-supervised and unsupervised learning on Formula 1 telemetry (2018-2026).

| Folder | Content |
|---|---|
| `notebooks/` | Cleaning, weak labels, models, hypotheses, normal behaviour, hybrid model, association rules, hyperparameter search (03-11) |
| `scripts/` | Libraries used by the notebooks (fetching, cleaning, features, models, rules, search, report) |
| `app/` | Web application (Flask + vanilla JS) |
| `presentation/` | PowerPoint deck |
| `report/` | PDF report |

## Data is not in this repository
The raw and processed telemetry (tens of GB) and the trained models are excluded.
To rebuild them, run the fetch scripts in `scripts/` (`fetch_*.py`), then the notebooks in order (04 to 11).

## Run the web app
Needs the data and the models above, then:

```
pip install flask pandas pyarrow scikit-learn joblib
python app/precompute.py      # scores the 2025-26 races -> app/data/
python app/build_tracks.py    # circuit coordinates
python app/build_insights.py  # results shown on the site
python app/server.py          # http://localhost:8000
```
