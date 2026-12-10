# Air Quality Analysis of Indian Cities (2015-2020)

An exploratory analysis, a next-day AQI prediction model, and an interactive dashboard built on daily air quality data from Indian cities.

**Live dashboard:** https://air-quality-analysis-p46axbku7k48hbjb9puotm.streamlit.app/

![Dashboard screenshot](screenshots/dashboard.png)

## Questions
1. Which Indian cities have the worst air quality?
2. How does air quality change through the year?
3. How did it change in 2020?
4. Can tomorrow's AQI be predicted better than by assuming it stays the same as today?

## Key findings

**1. Ahmedabad has the worst air, followed by cities in north India.**
Ranked by median daily AQI: Ahmedabad (385), Delhi (257), Patna (215), Gurugram (208) and Lucknow (198). The ranking is identical when using the mean (Ahmedabad 429, Delhi 259, Patna 235, Gurugram 223, Lucknow 217).

**2. Air quality follows a strong seasonal pattern.**
Average AQI peaks in November (232), January (221) and December (218), and is lowest in July and August (about 121), so winter pollution is nearly double the monsoon level.

**3. Air quality was markedly cleaner in early 2020.**
For the 9 cities with complete data from 2015 to 2019, average AQI in January-June stayed between 183 and 207 every year, then fell to about 132 in 2020, roughly 31% below 2019. This coincides with the COVID-19 lockdown; the data shows the timing but cannot prove the cause.

## Next-day AQI prediction
A Random Forest model predicts each city's next-day AQI using lagged AQI values, a 7-day rolling average, calendar features and pollutant readings. It is trained on data before 2020 and tested on 2020, so it never sees the future (a time-based split, not a random one).

I compared it with a naive baseline that assumes tomorrow's AQI equals today's.

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| Baseline (tomorrow = today) | 19.37 | 42.47 | 0.731 |
| Random Forest | 18.88 | 36.60 | 0.800 |

**Takeaways**
- RMSE improved by about 14% and R² rose from 0.73 to 0.80, so the model is better at avoiding large misses on high-pollution days.
- MAE improved by only about 2.5%, so on a typical day the model is only slightly better than the baseline.
- The most important feature is the 7-day rolling AQI (about 57% of importance), followed by CO (about 16%) and PM2.5 (about 12%). Recent trend matters more than individual pollutant readings.

**How the model evolved**
1. The first version scored R² 0.90, but it predicted same-day AQI from same-day pollutants, which is close to recomputing the AQI formula, so I discarded it.
2. A proper next-day version with a time-based split scored R² 0.79 and did not beat the baseline on MAE.
3. Adding lag and rolling features gave the result in the table above.

## Data quality notes and limitations
- About 1.8% of daily AQI readings exceed 500, the top of the standard AQI scale. Ahmedabad accounts for 412 of them, far more than any other city (Delhi has 48). The data cannot show whether these are extreme pollution events or measurement problems, so city rankings use the median as well as the mean.
- 2020 covers only January to June, so full-year comparisons would be misleading. The year-on-year comparison uses matching months only.
- That comparison includes only the 9 cities with near-complete data in 2015-2019, so it may not represent all cities.
- The model's test year (2020) includes lockdown effects, so results may not generalise to other years.

## Dataset
Kaggle: "Air Quality Data in India (2015 - 2020)", using `city_day.csv`.

## Project structure
```
app.py                    Streamlit dashboard
air1.ipynb                Analysis and model training
city_day.csv              Dataset
model_results.csv         Test-set predictions (actual, baseline, random forest)
feature_importance.csv    Random Forest feature importances
requirements.txt          Python dependencies
```

## Run locally
```
pip install -r requirements.txt
python -m streamlit run app.py
```

## Tech
Python, pandas, scikit-learn, Plotly, Streamlit
