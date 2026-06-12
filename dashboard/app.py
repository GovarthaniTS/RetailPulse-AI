import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="RetailPulse AI",
    layout="wide"
)

# ==========================
# LOAD DATA
# ==========================

rfm = pd.read_csv("../models/rfm.csv")
forecast = pd.read_csv("../models/forecast_results.csv")
churn = pd.read_csv("../models/churn_results.csv")
health = pd.read_csv("../models/health_results.csv")
clv = pd.read_csv("../models/clv_results.csv")

# ==========================
# KPI CALCULATIONS
# ==========================

total_customers = len(rfm)

avg_health = round(
    health["HealthScore"].mean(),
    2
)

avg_clv = round(
    clv["CLV"].mean(),
    2
)

revenue_at_risk = round(
    churn[churn["ChurnRisk"] > 0.8]["Monetary"].sum(),
    2
)

# ==========================
# TITLE
# ==========================

st.title("🛒 RetailPulse AI")

st.markdown(
"""
Customer Analytics & Revenue Optimization Platform
"""
)

# ==========================
# KPI CARDS
# ==========================

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Customers",
    total_customers
)

col2.metric(
    "Avg CLV",
    f"₹{avg_clv:,.0f}"
)

col3.metric(
    "Revenue At Risk",
    f"₹{revenue_at_risk:,.0f}"
)

col4.metric(
    "Health Score",
    avg_health
)

st.divider()

# ==========================
# CUSTOMER SEGMENTS
# ==========================

st.header("Customer Segmentation")

segment_counts = rfm["Cluster"].value_counts()

fig1 = px.pie(
    values=segment_counts.values,
    names=segment_counts.index,
    title="Customer Segments"
)

st.plotly_chart(
    fig1,
    use_container_width=True
)

# ==========================
# FORECASTING
# ==========================

st.header("Demand Forecasting")

fig2 = px.line(
    forecast,
    x="ds",
    y="yhat",
    title="Forecasted Sales"
)

st.plotly_chart(
    fig2,
    use_container_width=True
)

# ==========================
# HEALTH SCORE
# ==========================

st.header("Customer Health")

fig3 = px.histogram(
    health,
    x="HealthScore",
    nbins=20
)

st.plotly_chart(
    fig3,
    use_container_width=True
)

# ==========================
# TOP CLV CUSTOMERS
# ==========================

st.header("Top Valuable Customers")

top_clv = clv.sort_values(
    "CLV",
    ascending=False
).head(10)

st.dataframe(top_clv)

# ==========================
# CHURN RISK
# ==========================

st.header("Top Churn Risk Customers")

top_churn = churn.sort_values(
    "ChurnRisk",
    ascending=False
).head(10)

st.dataframe(top_churn)

# ==========================
# AI INSIGHTS
# ==========================

st.header("AI Business Insights")

st.success(
f"""
Revenue At Risk : ₹{revenue_at_risk:,.0f}

Average Customer Health : {avg_health}

Recommendation:

• Improve customer engagement

• Launch retention campaigns

• Increase inventory for future demand
"""
)

# ==========================
# CUSTOMER LOOKUP
# ==========================

st.header("Customer Lookup")

customer_id = st.selectbox(
    "Select Customer",
    rfm["CustomerID"]
)

selected = health[
    health["CustomerID"] == customer_id
]

st.write(selected)

# ==========================
# FOOTER
# ==========================

st.sidebar.title("RetailPulse AI")

st.sidebar.info(
"""
Modules

• Customer Segmentation

• Demand Forecasting

• Churn Prediction

• Customer Health Score

• Customer Lifetime Value

• AI Business Insights
"""
)