# Air Quality Analysis of Indian Cities (2015-2020)

An exploratory analysis, next-day AQI prediction model, and interactive dashboard for air pollution across 26 Indian cities.

**Live dashboard:** TODO-paste-your-streamlit-link-here

![Dashboard screenshot](screenshots/dashboard.png)

## Question
Which Indian cities have the worst air, what drives it, and can we predict tomorrow's AQI better than simply assuming it stays the same as today?

## Key findings
<!-- TODO: replace these 3 lines with what YOU saw in your own charts, e.g. which city had the highest average AQI, which months are worst, what happened in 2020 -->
- TODO finding 1
- TODO finding 2
- TODO finding 3

## Next-day AQI prediction
A Random Forest model predicts the next day's AQI for each city, using lag features (previous days' AQI), a 7-day rolling average, calendar features, and pollutant readings. The model is trained on earlier years and tested on 2020 (a time-based split, so it never sees the future).

I compared it with a naive baseline that assumes tomorrow's AQI equals today's.

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| Baseline (tomorrow = today) | 19.37 | 42.47 | 0.731 |
| Random Forest (lag + calendar features) | 18.88 | 36.60 | 0.800 |

**Takeaways**
- RMSE improved by about 14% and R² rose from 0.73 to 0.80, so the model is better at avoiding large misses on high-pollution days.
- MAE improved by only about 2.5%, so on a typical day the model is only slightly better than the baseline.
- The most important feature is the 7-day rolling AQI (about 57% of importance), followed by CO (about 16%) and PM2.5 (about 12%). Recent trend matters more than individual pollutant readings.

**How the model evolved**
1. A first version scored R² 0.90, but it was predicting same-day AQI from same-day pollutants, which is close to recomputing the AQI formula, so I discarded it.
2. A proper next-day, time-based version scored R² 0.79 and did not beat the baseline on MAE.
3. Adding lag and rolling features gave the result in the table above.

**Limitations**
- The test year (2020) includes COVID-19 lockdown effects, so results may not generalise to other years.
- Missing values in the raw data were handled by dropping/filling as described in the notebook.

## Dataset
Kaggle: "Air Quality Data in India (2015 - 2020)", using `city_day.csv`.

## Project structure
```
app.py                    Streamlit dashboard
city_day.csv              Dataset
model_results.csv         Test-set predictions (actual, baseline, random forest)
feature_importance.csv    Random Forest feature importances
notebook.ipynb            Analysis and model training
requirements.txt          Python dependencies
```

## Run locally
```
pip install -r requirements.txt
python -m streamlit run app.py
```

## Tech
Python, pandas, scikit-learn, Plotly, Streamlit
