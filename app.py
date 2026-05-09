import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

st.set_page_config(page_title="Restaurant Growth Dashboard", layout="wide")

# Load Data
df = pd.read_csv("SkyCity Auckland Restaurants & Bars.csv")

# Clean column names
df.columns = df.columns.str.strip()

# Sidebar
st.sidebar.title("Controls")

segment = st.sidebar.selectbox(
    "Select Segment",
    ["All"] + list(df["Segment"].dropna().unique())
)

subregion = st.sidebar.selectbox(
    "Select Subregion",
    ["All"] + list(df["Subregion"].dropna().unique())
)

cluster_count = st.sidebar.slider("Number of Clusters", 3, 8, 5)

# Filters
filtered_df = df.copy()

if segment != "All":
    filtered_df = filtered_df[filtered_df["Segment"] == segment]

if subregion != "All":
    filtered_df = filtered_df[filtered_df["Subregion"] == subregion]

# Features for clustering
features = [
    "MonthlyOrders",
    "GrowthFactor",
    "AOV",
    "COGSRate",
    "OPEXRate",
    "CommissionRate",
    "DeliveryRadiusKM",
    "InStoreNetProfit",
    "UberEatsNetProfit",
    "DoorDashNetProfit",
    "SelfDeliveryNetProfit"
]

X = filtered_df[features].fillna(0)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
filtered_df["Cluster"] = kmeans.fit_predict(X_scaled)

# Growth Potential Score
filtered_df["GrowthScore"] = (
    filtered_df["MonthlyOrders"] * filtered_df["GrowthFactor"]
) / (filtered_df["COGSRate"] + filtered_df["OPEXRate"] + 1)

# Dashboard Title
st.title("🍽️ Restaurant Growth Potential Dashboard")

# KPI Section
col1, col2, col3, col4 = st.columns(4)

col1.metric("Restaurants", len(filtered_df))
col2.metric("Avg Growth Score", round(filtered_df["GrowthScore"].mean(), 2))
col3.metric("Avg Monthly Orders", int(filtered_df["MonthlyOrders"].mean()))
col4.metric("Avg AOV", f"${round(filtered_df['AOV'].mean(), 2)}")

# Cluster Scatter
st.subheader("📍 Restaurant Cluster Map")

fig1 = px.scatter(
    filtered_df,
    x="MonthlyOrders",
    y="GrowthScore",
    color="Cluster",
    hover_data=["RestaurantName"],
    title="Growth Potential Clustering"
)

st.plotly_chart(fig1, use_container_width=True)

# Segment Analysis
st.subheader("📊 Segment Performance")

segment_perf = filtered_df.groupby("Segment")["GrowthScore"].mean().reset_index()

fig2 = px.bar(
    segment_perf,
    x="Segment",
    y="GrowthScore",
    color="Segment",
    title="Average Growth Score by Segment"
)

st.plotly_chart(fig2, use_container_width=True)

# Revenue Distribution
st.subheader("💰 Revenue Channel Distribution")

revenue_cols = [
    "InStoreRevenue",
    "UberEatsRevenue",
    "DoorDashRevenue",
    "SelfDeliveryRevenue"
]

revenue_data = filtered_df[revenue_cols].sum().reset_index()
revenue_data.columns = ["Channel", "Revenue"]

fig3 = px.pie(
    revenue_data,
    names="Channel",
    values="Revenue",
    title="Revenue Distribution by Channel"
)

st.plotly_chart(fig3, use_container_width=True)

# Profit Comparison
st.subheader("📈 Profit Comparison")

profit_cols = [
    "InStoreNetProfit",
    "UberEatsNetProfit",
    "DoorDashNetProfit",
    "SelfDeliveryNetProfit"
]

profit_data = filtered_df[profit_cols].sum().reset_index()
profit_data.columns = ["Channel", "Profit"]

fig4 = px.bar(
    profit_data,
    x="Channel",
    y="Profit",
    color="Channel",
    title="Net Profit by Channel"
)

st.plotly_chart(fig4, use_container_width=True)

# Top Restaurants
st.subheader("🏆 Top Growth Restaurants")

top_restaurants = filtered_df.sort_values(
    by="GrowthScore",
    ascending=False
)[["RestaurantName", "Segment", "Subregion", "GrowthScore"]].head(10)

st.dataframe(top_restaurants, use_container_width=True)

st.success("Dashboard Loaded Successfully")