import streamlit as st
import pandas as pd
import plotly.express as px

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="RetailPulse Dashboard",
    page_icon="🛒",
    layout="wide"
)

# =====================================
# LOAD DATA
# =====================================

rfm = pd.read_csv("../models/rfm.csv")
forecast = pd.read_csv("../models/forecast_results.csv")
churn = pd.read_csv("../models/churn_results.csv")

# =====================================
# TITLE
# =====================================

st.title("🛒 RetailPulse Dashboard")
st.markdown(
    """
    AI-Powered Retail Analytics Platform
    """
)

# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("RetailPulse")

st.sidebar.info(
    """
    ### Modules
    
    ✅ Customer Segmentation
    
    ✅ Demand Forecasting
    
    ✅ Churn Prediction
    
    Built using:
    - Python
    - Streamlit
    - Prophet
    - KMeans
    - Logistic Regression
    """
)

# =====================================
# KPI CARDS
# =====================================

st.subheader("Business Overview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Customers",
    len(rfm)
)

col2.metric(
    "Forecast Records",
    len(forecast)
)

col3.metric(
    "High Risk Customers",
    len(churn[churn["ChurnRisk"] > 0.8])
)

st.divider()

# =====================================
# CUSTOMER SEGMENTATION
# =====================================

st.header("👥 Customer Segmentation")

cluster_counts = rfm["Cluster"].value_counts()

fig1 = px.pie(
    values=cluster_counts.values,
    names=cluster_counts.index,
    title="Customer Segments Distribution"
)

st.plotly_chart(fig1, use_container_width=True)

segment_table = (
    rfm["Cluster"]
    .value_counts()
    .reset_index()
)

segment_table.columns = ["Cluster", "Customers"]

st.subheader("Segment Distribution")

st.dataframe(
    segment_table,
    use_container_width=True
)

st.divider()

# =====================================
# DEMAND FORECASTING
# =====================================

st.header("📈 Demand Forecasting")

fig2 = px.line(
    forecast,
    x="ds",
    y="yhat",
    title="30-Day Sales Forecast"
)

fig2.update_layout(
    xaxis_title="Date",
    yaxis_title="Predicted Sales"
)

st.plotly_chart(
    fig2,
    use_container_width=True
)

st.subheader("Upcoming Forecast")

st.dataframe(
    forecast[["ds", "yhat"]].tail(10),
    use_container_width=True
)

st.divider()

# =====================================
# CHURN PREDICTION
# =====================================

st.header("🚨 Top Churn Risk Customers")

top_churn = (
    churn.sort_values(
        "ChurnRisk",
        ascending=False
    )
    .head(20)
)

st.dataframe(
    top_churn,
    use_container_width=True
)

st.divider()

# =====================================
# FOOTER
# =====================================

st.success("RetailPulse Dashboard Running Successfully ✅")

st.caption(
    "RetailPulse | AI-Powered Customer Analytics & Demand Forecasting Platform"
)