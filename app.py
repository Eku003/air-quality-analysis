import calendar

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Air Quality India", layout="wide")

POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3"]


@st.cache_data
def load_data():
    # city_day.csv must be in the same folder as this file
    df = pd.read_csv("city_day.csv", parse_dates=["Date"])
    df = df.dropna(subset=["AQI"])  # keep only rows that have an AQI value
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    return df


df = load_data()
pollutants = [p for p in POLLUTANTS if p in df.columns]
all_cities = sorted(df["City"].unique())

# ---------- Sidebar filters ----------
st.sidebar.header("Filters")
default_cities = [c for c in ["Delhi", "Mumbai", "Lucknow"] if c in all_cities]
cities = st.sidebar.multiselect("Cities", all_cities, default=default_cities)
min_date, max_date = df["Date"].min().date(), df["Date"].max().date()
date_range = st.sidebar.date_input(
    "Date range", (min_date, max_date), min_value=min_date, max_value=max_date
)
pollutant = st.sidebar.selectbox("Pollutant", pollutants)

if len(date_range) != 2 or not cities:
    st.info("Pick at least one city and a start and end date in the sidebar.")
    st.stop()

start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
mask = (df["Date"] >= start) & (df["Date"] <= end)
filtered = df[mask & df["City"].isin(cities)]

if filtered.empty:
    st.warning("No data for this selection. Try a wider date range.")
    st.stop()

# ---------- Title and metric cards ----------
st.title("Air Quality in Indian Cities (2015-2020)")
st.caption("Source: Kaggle, Air Quality Data in India (2015 - 2020)")

monthly_avg = filtered.groupby("Month")["AQI"].mean()
worst_month = calendar.month_name[int(monthly_avg.idxmax())]

c1, c2, c3 = st.columns(3)
c1.metric("Average AQI", f"{filtered['AQI'].mean():.0f}")
c2.metric("Worst month (on average)", worst_month)
c3.metric("Peak AQI recorded", f"{filtered['AQI'].max():.0f}")

# ---------- Charts ----------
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
    st.plotly_chart(px.line(trend, x="Date", y="AQI", color="City"), use_container_width=True)

with right:
    st.subheader("Average AQI by city (all cities)")
    city_avg = (
        df[mask].groupby("City")["AQI"].mean().sort_values(ascending=False).reset_index()
    )
    st.plotly_chart(px.bar(city_avg, x="City", y="AQI"), use_container_width=True)

left2, right2 = st.columns(2)

with left2:
    st.subheader(f"{pollutant}: average by month")
    by_month = filtered.groupby(["Month", "City"])[pollutant].mean().reset_index()
    st.plotly_chart(
        px.line(by_month, x="Month", y=pollutant, color="City", markers=True),
        use_container_width=True,
    )

with right2:
    st.subheader("AQI category distribution")
    if "AQI_Bucket" in filtered.columns:
        buckets = filtered["AQI_Bucket"].value_counts().reset_index()
        buckets.columns = ["AQI_Bucket", "Days"]
        st.plotly_chart(px.bar(buckets, x="AQI_Bucket", y="Days"), use_container_width=True)

with st.expander("Show data"):
    st.dataframe(filtered)
