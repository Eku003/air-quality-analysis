import calendar

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Air Quality in India", page_icon="🌫️", layout="wide")

POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3"]

# Standard Indian AQI categories and their usual colours
CATEGORY_ORDER = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
CATEGORY_COLORS = {
    "Good": "#2f9e44",
    "Satisfactory": "#94d82d",
    "Moderate": "#f2c200",
    "Poor": "#ff922b",
    "Very Poor": "#e03131",
    "Severe": "#7b0000",
}

# Approximate city coordinates, used only for the map
CITY_COORDS = {
    "Ahmedabad": (23.02, 72.57), "Aizawl": (23.73, 92.72), "Amaravati": (16.57, 80.36),
    "Amritsar": (31.63, 74.87), "Bengaluru": (12.97, 77.59), "Bhopal": (23.26, 77.41),
    "Brajrajnagar": (21.82, 83.92), "Chandigarh": (30.73, 76.78), "Chennai": (13.08, 80.27),
    "Coimbatore": (11.02, 76.96), "Delhi": (28.61, 77.21), "Ernakulam": (9.98, 76.30),
    "Gurugram": (28.46, 77.03), "Guwahati": (26.14, 91.74), "Hyderabad": (17.39, 78.49),
    "Jaipur": (26.91, 75.79), "Jorapokhar": (23.70, 86.42), "Kochi": (9.93, 76.27),
    "Kolkata": (22.57, 88.36), "Lucknow": (26.85, 80.95), "Mumbai": (19.08, 72.88),
    "Patna": (25.59, 85.14), "Shillong": (25.58, 91.89), "Talcher": (20.95, 85.22),
    "Thiruvananthapuram": (8.52, 76.94), "Visakhapatnam": (17.69, 83.22),
}


# ---------------------------------------------------------------- data loading
@st.cache_data
def load_air():
    df = pd.read_csv("city_day.csv", parse_dates=["Date"])
    df = df.dropna(subset=["AQI"])  # keep only rows that have an AQI value
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Category"] = pd.cut(
        df["AQI"],
        bins=[-np.inf, 50, 100, 200, 300, 400, np.inf],
        labels=CATEGORY_ORDER,
    )
    return df


@st.cache_data
def load_model_files():
    try:
        results = pd.read_csv("model_results.csv", parse_dates=["Date"])
        importance = pd.read_csv("feature_importance.csv")
        return results, importance
    except FileNotFoundError:
        return None, None


@st.cache_data
def compute_findings(df):
    # Finding 1: cities ranked by median AQI (the median ignores extreme readings)
    median_by_city = df.groupby("City")["AQI"].median().sort_values(ascending=False)

    # Finding 2: average AQI for each month of the year
    monthly = df.groupby("Month")["AQI"].mean()

    # Finding 3: January-June average per year, using only cities that have
    # near-complete data (300+ days) in every year from 2015 to 2019
    coverage = df.groupby(["City", "Year"])["AQI"].count().unstack()
    complete = coverage.loc[:, 2015:2019].min(axis=1) > 300
    full_cities = list(coverage[complete].index)
    first_half = df[(df["Month"] <= 6) & (df["City"].isin(full_cities))]
    h1_by_year = first_half.groupby("Year")["AQI"].mean()
    return median_by_city, monthly, full_cities, h1_by_year


def error_metrics(actual, predicted):
    err = actual - predicted
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    r2 = 1 - np.sum(err ** 2) / np.sum((actual - np.mean(actual)) ** 2)
    return mae, rmse, r2


df = load_air()
results, importance = load_model_files()
median_by_city, monthly, full_cities, h1_by_year = compute_findings(df)

# ---------------------------------------------------------------- header
st.title("🌫️ Air Quality in Indian Cities, 2015-2020")
st.caption(
    "Analysis, a next-day AQI prediction model, and an interactive explorer. "
    "Data: Kaggle, Air Quality Data in India (2015 - 2020)."
)

tab_overview, tab_explore, tab_map, tab_model, tab_about = st.tabs(
    ["Overview", "Explore", "Map", "Model", "About"]
)

# ================================================================ OVERVIEW
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cities", df["City"].nunique())
    c2.metric("Daily readings", f"{len(df):,}")
    c3.metric("Period", f"{df['Year'].min()}-{df['Year'].max()}")
    c4.metric("Worst city (median AQI)", median_by_city.index[0])

    st.subheader("Key findings")
    f1, f2, f3 = st.columns(3)

    # ---- Finding 1
    with f1:
        with st.container(border=True):
            st.markdown("**1. Ahmedabad has the worst air, followed by north Indian cities**")
            top5 = median_by_city.head(5)
            st.write(
                "Ranked by median daily AQI: "
                + ", ".join(f"{city} ({value:.0f})" for city, value in top5.items())
                + "."
            )
            top = top5.reset_index()
            top.columns = ["City", "Median AQI"]
            fig = px.bar(top.sort_values("Median AQI"), x="Median AQI", y="City", orientation="h")
            fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig)

    # ---- Finding 2
    with f2:
        with st.container(border=True):
            st.markdown("**2. Winter is the worst season, the monsoon the best**")
            worst = monthly.sort_values(ascending=False).head(3)
            best = monthly.sort_values().head(2)
            st.write(
                "Average AQI peaks in "
                + ", ".join(f"{calendar.month_name[m]} ({v:.0f})" for m, v in worst.items())
                + " and is lowest in "
                + " and ".join(f"{calendar.month_name[m]} ({v:.0f})" for m, v in best.items())
                + "."
            )
            m = monthly.reset_index()
            m.columns = ["Month", "Average AQI"]
            m["Month"] = m["Month"].apply(lambda x: calendar.month_abbr[x])
            fig = px.bar(m, x="Month", y="Average AQI")
            fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig)

    # ---- Finding 3
    with f3:
        with st.container(border=True):
            st.markdown("**3. Early 2020 was markedly cleaner**")
            drop = (h1_by_year[2019] - h1_by_year[2020]) / h1_by_year[2019] * 100
            st.write(
                f"For the {len(full_cities)} cities with complete data, the January-June "
                f"average AQI was {h1_by_year[2019]:.0f} in 2019 and {h1_by_year[2020]:.0f} "
                f"in 2020, about {drop:.0f}% lower. This coincides with the COVID-19 "
                "lockdown; the data shows timing, not proof of cause."
            )
            h = h1_by_year.reset_index()
            h.columns = ["Year", "Average AQI (Jan-Jun)"]
            h["Year"] = h["Year"].astype(str)
            fig = px.bar(h, x="Year", y="Average AQI (Jan-Jun)")
            fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig)

    st.info(
        "Rankings use the median because some cities have extreme readings above 500, "
        "the top of the standard AQI scale. See the About tab for data quality notes."
    )

# ================================================================ EXPLORE
with tab_explore:
    all_cities = sorted(df["City"].unique())
    pollutants = [p for p in POLLUTANTS if p in df.columns]
    default_cities = [c for c in ["Delhi", "Mumbai", "Lucknow"] if c in all_cities]
    min_date, max_date = df["Date"].min().date(), df["Date"].max().date()

    fc1, fc2, fc3 = st.columns([2, 2, 1])
    cities = fc1.multiselect("Cities", all_cities, default=default_cities)
    date_range = fc2.date_input(
        "Date range", (min_date, max_date), min_value=min_date, max_value=max_date
    )
    pollutant = fc3.selectbox("Pollutant", pollutants)

    if len(date_range) != 2 or not cities:
        st.info("Pick at least one city and both a start and end date.")
    else:
        start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        in_range = (df["Date"] >= start) & (df["Date"] <= end)
        filtered = df[in_range & df["City"].isin(cities)]

        if filtered.empty:
            st.warning("No data for this selection. Try a wider date range.")
        else:
            month_avg = filtered.groupby("Month")["AQI"].mean()
            k1, k2, k3 = st.columns(3)
            k1.metric("Average AQI", f"{filtered['AQI'].mean():.0f}")
            k2.metric("Worst month (on average)", calendar.month_name[int(month_avg.idxmax())])
            k3.metric("Peak AQI recorded", f"{filtered['AQI'].max():.0f}")

            left, right = st.columns(2)
            with left:
                st.subheader("AQI over time (monthly average)")
                trend = (
                    filtered.set_index("Date")
                    .groupby("City")["AQI"]
                    .resample("MS")
                    .mean()
                    .reset_index()
                )
                st.plotly_chart(px.line(trend, x="Date", y="AQI", color="City"))
            with right:
                st.subheader("Average AQI by city (all cities)")
                city_avg = (
                    df[in_range].groupby("City")["AQI"].mean().sort_values(ascending=False).reset_index()
                )
                st.plotly_chart(px.bar(city_avg, x="City", y="AQI"))

            left2, right2 = st.columns(2)
            with left2:
                st.subheader(f"{pollutant}: average by month")
                by_month = filtered.groupby(["Month", "City"])[pollutant].mean().reset_index()
                st.plotly_chart(px.line(by_month, x="Month", y=pollutant, color="City", markers=True))
            with right2:
                st.subheader("Days in each AQI category")
                cats = (
                    filtered["Category"].value_counts().reindex(CATEGORY_ORDER).fillna(0).reset_index()
                )
                cats.columns = ["Category", "Days"]
                st.plotly_chart(
                    px.bar(cats, x="Category", y="Days", color="Category", color_discrete_map=CATEGORY_COLORS)
                )

            st.download_button(
                "Download this selection as CSV",
                filtered.drop(columns=["Category"]).to_csv(index=False),
                file_name="air_quality_selection.csv",
                mime="text/csv",
            )
            with st.expander("Show data"):
                st.dataframe(filtered)

# ================================================================ MAP
with tab_map:
    st.subheader("Median AQI by city")
    year_choice = st.selectbox("Year", ["All years"] + sorted(df["Year"].unique().tolist()))
    map_data = df if year_choice == "All years" else df[df["Year"] == year_choice]

    stats = map_data.groupby("City")["AQI"].median().reset_index()
    stats.columns = ["City", "Median AQI"]
    stats["lat"] = stats["City"].map(lambda c: CITY_COORDS.get(c, (np.nan, np.nan))[0])
    stats["lon"] = stats["City"].map(lambda c: CITY_COORDS.get(c, (np.nan, np.nan))[1])
    stats = stats.dropna(subset=["lat", "lon"])
    stats["Category"] = pd.cut(
        stats["Median AQI"], bins=[-np.inf, 50, 100, 200, 300, 400, np.inf], labels=CATEGORY_ORDER
    ).astype(str)

    fig = px.scatter_geo(
        stats,
        lat="lat",
        lon="lon",
        size="Median AQI",
        color="Category",
        color_discrete_map=CATEGORY_COLORS,
        category_orders={"Category": CATEGORY_ORDER},
        hover_name="City",
        hover_data={"lat": False, "lon": False, "Median AQI": ":.0f"},
        size_max=40,
    )
    fig.update_geos(
        fitbounds="locations",
        showcountries=False,
        showland=True,
        landcolor="#eef1f4",
        showocean=True,
        oceancolor="#dbe9f6",
        showcoastlines=True,
        coastlinecolor="#9aa5b1",
        showframe=False,
    )
    fig.update_layout(height=600, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig)
    st.caption(
        "Bubble size and colour show each city's median AQI. City positions are approximate. "
        "Not every city has data in every year."
    )
    st.dataframe(stats[["City", "Median AQI", "Category"]].sort_values("Median AQI", ascending=False), hide_index=True)

# ================================================================ MODEL
with tab_model:
    st.subheader("Predicting next-day AQI")
    st.write(
        "A Random Forest predicts each city's AQI for tomorrow from lagged AQI values, a 7-day "
        "rolling average, calendar features and pollutant readings. It is trained on data before "
        "2020 and tested on 2020. It is compared with a naive baseline that assumes tomorrow's "
        "AQI equals today's."
    )

    if results is None:
        st.warning("model_results.csv and feature_importance.csv were not found in the project folder.")
    else:
        results = results.dropna(subset=["actual", "baseline", "random_forest"])
        b_mae, b_rmse, b_r2 = error_metrics(results["actual"], results["baseline"])
        m_mae, m_rmse, m_r2 = error_metrics(results["actual"], results["random_forest"])

        k1, k2, k3 = st.columns(3)
        k1.metric("MAE (lower is better)", f"{m_mae:.2f}",
                  delta=f"{(m_mae - b_mae) / b_mae * 100:.1f}% vs baseline", delta_color="inverse")
        k2.metric("RMSE (lower is better)", f"{m_rmse:.2f}",
                  delta=f"{(m_rmse - b_rmse) / b_rmse * 100:.1f}% vs baseline", delta_color="inverse")
        k3.metric("R² (higher is better)", f"{m_r2:.3f}",
                  delta=f"{m_r2 - b_r2:+.3f} vs baseline")

        table = pd.DataFrame(
            {
                "Model": ["Baseline (tomorrow = today)", "Random Forest"],
                "MAE": [round(b_mae, 2), round(m_mae, 2)],
                "RMSE": [round(b_rmse, 2), round(m_rmse, 2)],
                "R²": [round(b_r2, 3), round(m_r2, 3)],
            }
        )
        st.dataframe(table, hide_index=True)
        st.write(
            "The model's biggest gain is on RMSE, meaning fewer large misses on high-pollution days. "
            "On a typical day (MAE) it is only slightly better than the baseline."
        )

        st.subheader("Actual vs predicted")
        city_pick = st.selectbox("City", sorted(results["City"].unique()), key="model_city")
        one = results[results["City"] == city_pick].sort_values("Date")
        long = one.melt(
            id_vars="Date",
            value_vars=["actual", "baseline", "random_forest"],
            var_name="Series",
            value_name="AQI",
        )
        st.plotly_chart(px.line(long, x="Date", y="AQI", color="Series"))

        if importance is not None:
            st.subheader("What drives the predictions?")
            top_feat = importance.sort_values("importance", ascending=False).head(10)
            fig = px.bar(top_feat.sort_values("importance"), x="importance", y="feature", orientation="h")
            st.plotly_chart(fig)
            lead = top_feat.iloc[0]
            st.write(
                f"The most important feature is `{lead['feature']}` "
                f"({lead['importance'] * 100:.0f}% of importance): recent air quality matters "
                "more than any single pollutant reading."
            )

    with st.expander("How the model evolved"):
        st.markdown(
            "1. A first version scored R² 0.90, but it predicted same-day AQI from same-day "
            "pollutants, which is close to recomputing the AQI formula, so it was discarded.\n"
            "2. A proper next-day version with a time-based split scored R² 0.79 and did not "
            "beat the baseline on MAE.\n"
            "3. Adding lag and rolling-average features gave the result shown above."
        )

# ================================================================ ABOUT
with tab_about:
    over = df[df["AQI"] > 500]
    st.subheader("Data quality notes and limitations")
    top_over = over["City"].value_counts()
    st.markdown(
        f"- **Readings above 500:** {len(over):,} daily readings exceed 500, the top of the standard "
        f"AQI scale. {top_over.index[0]} accounts for {top_over.iloc[0]:,} of them. The data cannot "
        "show whether these are extreme pollution events or measurement problems, so city rankings "
        "use the median.\n"
        "- **2020 is a partial year:** it covers only January to June, so comparisons use matching months.\n"
        f"- **Year-on-year comparison:** it includes only the {len(full_cities)} cities with near-complete "
        "data in 2015-2019, so it may not represent all cities.\n"
        "- **Model test year:** 2020 includes lockdown effects, so results may not generalise to other years."
    )
    st.subheader("About this project")
    st.markdown(
        "Built with Python, pandas, scikit-learn, Plotly and Streamlit. "
        "Source code, notebook and README: "
        "[GitHub repository](https://github.com/Eku003/air-quality-india-analysis)."
    )
